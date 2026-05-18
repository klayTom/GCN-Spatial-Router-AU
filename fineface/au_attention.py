from torch import nn
import torch
import torch.nn.functional as F

# modified from https://github.com/ToTheBeginning/PuLID
# https://github.com/tencent-ailab/IP-Adapter

AU_REGION_GROUPS = {
    "brow": [1, 2, 4],
    "eye": [5, 6],
    "nose": [9],
    "mouth": [12, 15, 17, 20, 25, 26],
}
AU_ORDER = [1, 2, 4, 5, 6, 9, 12, 15, 17, 20, 25, 26]
AU_INDEX = {au_id: index for index, au_id in enumerate(AU_ORDER)}


def _infer_spatial_shape(sequence_length: int):
    spatial_size = int(sequence_length ** 0.5)
    if spatial_size * spatial_size != sequence_length:
        return None, None
    return spatial_size, spatial_size


def _build_region_masks(height, width, device, dtype):
    ys = torch.linspace(0.0, 1.0, height, device=device, dtype=dtype)
    xs = torch.linspace(0.0, 1.0, width, device=device, dtype=dtype)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")

    brow = torch.exp(-(((yy - 0.18) ** 2) / 0.015 + ((xx - 0.5) ** 2) / 0.30))
    eye = torch.exp(-(((yy - 0.38) ** 2) / 0.020 + ((xx - 0.5) ** 2) / 0.35))
    nose = torch.exp(-(((yy - 0.52) ** 2) / 0.020 + ((xx - 0.5) ** 2) / 0.08))
    mouth = torch.exp(-(((yy - 0.76) ** 2) / 0.025 + ((xx - 0.5) ** 2) / 0.18))

    return {
        "brow": brow.reshape(-1),
        "eye": eye.reshape(-1),
        "nose": nose.reshape(-1),
        "mouth": mouth.reshape(-1),
    }


class SpatialAUGateMixin:
    def _init_spatial_gate(self, hidden_size):
        self.query_gate = nn.Linear(hidden_size, 1)
        nn.init.zeros_(self.query_gate.weight)
        nn.init.constant_(self.query_gate.bias, 1.0)
        self.prior_scale = nn.Parameter(torch.tensor(2.0))
        self.capture_spatial_maps = False
        self.capture_name = None
        self.capture_records = []

    def set_spatial_capture(self, enabled: bool, name=None):
        self.capture_spatial_maps = enabled
        self.capture_name = name
        self.capture_records = []

    def _conditional_average(self, tensor):
        if tensor is None:
            return None
        if tensor.shape[0] > 1 and tensor.shape[0] % 2 == 0:
            tensor = tensor[tensor.shape[0] // 2 :]
        return tensor.mean(dim=0)

    def _build_anatomy_prior(self, raw_aus, sequence_length, device, dtype):
        if raw_aus is None:
            return None

        height, width = _infer_spatial_shape(sequence_length)
        if height is None:
            return None

        region_masks = _build_region_masks(height, width, device, dtype)
        prior = torch.zeros(raw_aus.shape[0], sequence_length, device=device, dtype=dtype)

        clamped_aus = raw_aus.to(device=device, dtype=dtype).clamp(min=0.0, max=5.0) / 5.0
        for region_name, au_ids in AU_REGION_GROUPS.items():
            region_weight = torch.zeros(raw_aus.shape[0], device=device, dtype=dtype)
            for au_id in au_ids:
                region_weight = region_weight + clamped_aus[:, AU_INDEX[au_id]]
            region_weight = region_weight.clamp(max=1.0)
            prior = prior + region_weight.unsqueeze(-1) * region_masks[region_name].unsqueeze(0)

        prior = prior.clamp(0.0, 1.0)
        return prior.unsqueeze(-1)

    def _apply_au_gate(self, au_hidden_states, query_tokens, raw_aus):
        if raw_aus is None:
            return au_hidden_states

        sequence_length = query_tokens.shape[1]
        anatomy_prior = self._build_anatomy_prior(
            raw_aus=raw_aus,
            sequence_length=sequence_length,
            device=query_tokens.device,
            dtype=query_tokens.dtype,
        )
        if anatomy_prior is None:
            return au_hidden_states

        query_logits = self.query_gate(query_tokens)
        prior_logits = self.prior_scale * (2.0 * anatomy_prior - 1.0)
        gate = torch.sigmoid(query_logits + prior_logits)
        au_active = (raw_aus.abs().sum(dim=1, keepdim=True) > 0).to(query_tokens.dtype).unsqueeze(-1)
        gate = gate * au_active
        return au_hidden_states * gate.to(dtype=au_hidden_states.dtype)

    def _capture_spatial_state(self, raw_au_hidden_states, gated_au_hidden_states, query_tokens, raw_aus):
        if not getattr(self, "capture_spatial_maps", False):
            return

        sequence_length = query_tokens.shape[1]
        height, width = _infer_spatial_shape(sequence_length)
        if height is None:
            return

        with torch.no_grad():
            raw_energy = raw_au_hidden_states.detach().float().pow(2).mean(dim=-1).sqrt()
            gated_energy = gated_au_hidden_states.detach().float().pow(2).mean(dim=-1).sqrt()

            record = {
                "name": self.capture_name,
                "sequence_length": sequence_length,
                "spatial_shape": (height, width),
                "raw_au_update_energy": self._conditional_average(raw_energy).cpu(),
                "gated_au_update_energy": self._conditional_average(gated_energy).cpu(),
            }

            if raw_aus is not None:
                anatomy_prior = self._build_anatomy_prior(
                    raw_aus=raw_aus,
                    sequence_length=sequence_length,
                    device=query_tokens.device,
                    dtype=query_tokens.dtype,
                )
                if anatomy_prior is not None:
                    query_logits = self.query_gate(query_tokens)
                    prior_logits = self.prior_scale * (2.0 * anatomy_prior - 1.0)
                    final_gate = torch.sigmoid(query_logits + prior_logits)
                    au_active = (raw_aus.abs().sum(dim=1, keepdim=True) > 0).to(query_tokens.dtype).unsqueeze(-1)
                    final_gate = final_gate * au_active
                    record["anatomy_prior"] = self._conditional_average(anatomy_prior.squeeze(-1).detach().float()).cpu()
                    record["query_gate"] = self._conditional_average(torch.sigmoid(query_logits).squeeze(-1).detach().float()).cpu()
                    record["final_gate"] = self._conditional_average(final_gate.squeeze(-1).detach().float()).cpu()

            self.capture_records.append(record)

def hack_unet_attn_layers(unet, CustomAttnProcessor):
    au_adapter_attn_procs = {}
    for name, _ in unet.attn_processors.items():
        cross_attention_dim = None if name.endswith("attn1.processor") else unet.config.cross_attention_dim
        if name.startswith("mid_block"):
            hidden_size = unet.config.block_out_channels[-1]
        elif name.startswith("up_blocks"):
            block_id = int(name[len("up_blocks.")])
            hidden_size = list(reversed(unet.config.block_out_channels))[block_id]
        elif name.startswith("down_blocks"):
            block_id = int(name[len("down_blocks.")])
            hidden_size = unet.config.block_out_channels[block_id]
        if cross_attention_dim is not None:
            au_adapter_attn_procs[name] = CustomAttnProcessor(
                hidden_size=hidden_size,
                cross_attention_dim=cross_attention_dim,
            ).to(unet.device)
        else:
            au_adapter_attn_procs[name] = AttnProcessor()
    unet.set_attn_processor(au_adapter_attn_procs)


class AttnProcessor(nn.Module):
    def __init__(self):
        super().__init__()

    def __call__(
        self,
        attn,
        hidden_states,
        encoder_hidden_states=None,
        attention_mask=None,
        temb=None,
        au_embedding=None,
        au_scale=1.0,
        raw_aus=None,
        image_embedding=None,
        ip_scale=1.0,
    ):
        residual = hidden_states

        if attn.spatial_norm is not None:
            hidden_states = attn.spatial_norm(hidden_states, temb)

        input_ndim = hidden_states.ndim

        if input_ndim == 4:
            batch_size, channel, height, width = hidden_states.shape
            hidden_states = hidden_states.view(batch_size, channel, height * width).transpose(1, 2)

        batch_size, sequence_length, _ = (
            hidden_states.shape if encoder_hidden_states is None else encoder_hidden_states.shape
        )
        attention_mask = attn.prepare_attention_mask(attention_mask, sequence_length, batch_size)

        if attn.group_norm is not None:
            hidden_states = attn.group_norm(hidden_states.transpose(1, 2)).transpose(1, 2)

        query = attn.to_q(hidden_states)

        if encoder_hidden_states is None:
            encoder_hidden_states = hidden_states
        elif attn.norm_cross:
            encoder_hidden_states = attn.norm_encoder_hidden_states(encoder_hidden_states)

        key = attn.to_k(encoder_hidden_states)
        value = attn.to_v(encoder_hidden_states)

        query = attn.head_to_batch_dim(query)
        key = attn.head_to_batch_dim(key)
        value = attn.head_to_batch_dim(value)

        attention_probs = attn.get_attention_scores(query, key, attention_mask)
        hidden_states = torch.bmm(attention_probs, value)
        hidden_states = attn.batch_to_head_dim(hidden_states)

        # linear proj
        hidden_states = attn.to_out[0](hidden_states)
        # dropout
        hidden_states = attn.to_out[1](hidden_states)

        if input_ndim == 4:
            hidden_states = hidden_states.transpose(-1, -2).reshape(batch_size, channel, height, width)

        if attn.residual_connection:
            hidden_states = hidden_states + residual

        hidden_states = hidden_states / attn.rescale_output_factor

        return hidden_states

class AUAttnProcessor(nn.Module, SpatialAUGateMixin):
    def __init__(self, hidden_size, cross_attention_dim=None):
        super().__init__()
        self.au_to_k = nn.Linear(cross_attention_dim or hidden_size, hidden_size, bias=False)
        self.au_to_v = nn.Linear(cross_attention_dim or hidden_size, hidden_size, bias=False)
        self._init_spatial_gate(hidden_size)

    def __call__(
        self,
        attn,
        hidden_states,
        encoder_hidden_states=None,
        attention_mask=None,
        temb=None,
        au_embedding=None,
        au_scale=1.0,
        raw_aus=None,
    ):
        residual = hidden_states

        if attn.spatial_norm is not None:
            hidden_states = attn.spatial_norm(hidden_states, temb)

        input_ndim = hidden_states.ndim

        if input_ndim == 4:
            batch_size, channel, height, width = hidden_states.shape
            hidden_states = hidden_states.view(batch_size, channel, height * width).transpose(1, 2)

        batch_size, sequence_length, _ = (
            hidden_states.shape if encoder_hidden_states is None else encoder_hidden_states.shape
        )
        attention_mask = attn.prepare_attention_mask(attention_mask, sequence_length, batch_size)

        if attn.group_norm is not None:
            hidden_states = attn.group_norm(hidden_states.transpose(1, 2)).transpose(1, 2)

        query = attn.to_q(hidden_states)
        query_tokens = query

        if encoder_hidden_states is None:
            encoder_hidden_states = hidden_states
        elif attn.norm_cross:
            encoder_hidden_states = attn.norm_encoder_hidden_states(encoder_hidden_states)

        key = attn.to_k(encoder_hidden_states)
        value = attn.to_v(encoder_hidden_states)

        query = attn.head_to_batch_dim(query)
        key = attn.head_to_batch_dim(key)
        value = attn.head_to_batch_dim(value)

        attention_probs = attn.get_attention_scores(query, key, attention_mask)
        hidden_states = torch.bmm(attention_probs, value)
        hidden_states = attn.batch_to_head_dim(hidden_states)

        # for au-adapter
        au_key = self.au_to_k(au_embedding)
        au_value = self.au_to_v(au_embedding)

        au_key = attn.head_to_batch_dim(au_key).to(query.dtype)
        au_value = attn.head_to_batch_dim(au_value).to(query.dtype)

        au_attention_probs = attn.get_attention_scores(query, au_key, None)
        au_hidden_states = torch.bmm(au_attention_probs, au_value)
        au_hidden_states = attn.batch_to_head_dim(au_hidden_states)
        raw_au_hidden_states = au_hidden_states
        au_hidden_states = self._apply_au_gate(au_hidden_states, query_tokens, raw_aus)
        self._capture_spatial_state(raw_au_hidden_states, au_hidden_states, query_tokens, raw_aus)

        hidden_states = hidden_states + au_scale * au_hidden_states

        # linear proj
        hidden_states = attn.to_out[0](hidden_states)
        # dropout
        hidden_states = attn.to_out[1](hidden_states)

        if input_ndim == 4:
            hidden_states = hidden_states.transpose(-1, -2).reshape(batch_size, channel, height, width)

        if attn.residual_connection:
            hidden_states = hidden_states + residual

        hidden_states = hidden_states / attn.rescale_output_factor

        return hidden_states


class AUIPAttnProcessor2_0(torch.nn.Module, SpatialAUGateMixin):
    def __init__(self, hidden_size, cross_attention_dim=None):
        super().__init__()

        if not hasattr(F, "scaled_dot_product_attention"):
            raise ImportError("AttnProcessor2_0 requires PyTorch 2.0, to use it, please upgrade PyTorch to 2.0.")

        self.hidden_size = hidden_size
        self.cross_attention_dim = cross_attention_dim

        self.to_k_ip = nn.Linear(cross_attention_dim or hidden_size, hidden_size, bias=False)
        self.to_v_ip = nn.Linear(cross_attention_dim or hidden_size, hidden_size, bias=False)

        self.au_to_k = nn.Linear(cross_attention_dim or hidden_size, hidden_size, bias=False)
        self.au_to_v = nn.Linear(cross_attention_dim or hidden_size, hidden_size, bias=False)
        self._init_spatial_gate(hidden_size)

    def __call__(
        self,
        attn,
        hidden_states,
        encoder_hidden_states=None,
        attention_mask=None,
        temb=None,
        au_embedding=None,
        au_scale=1.0,
        raw_aus=None,
        image_embedding=None,
        ip_scale=1.0,
        *args,
        **kwargs,
    ):
        residual = hidden_states

        if attn.spatial_norm is not None:
            hidden_states = attn.spatial_norm(hidden_states, temb)

        input_ndim = hidden_states.ndim

        if input_ndim == 4:
            batch_size, channel, height, width = hidden_states.shape
            hidden_states = hidden_states.view(batch_size, channel, height * width).transpose(1, 2)

        batch_size, sequence_length, _ = (
            hidden_states.shape if encoder_hidden_states is None else encoder_hidden_states.shape
        )

        if attention_mask is not None:
            attention_mask = attn.prepare_attention_mask(attention_mask, sequence_length, batch_size)
            # scaled_dot_product_attention expects attention_mask shape to be
            # (batch, heads, source_length, target_length)
            attention_mask = attention_mask.view(batch_size, attn.heads, -1, attention_mask.shape[-1])

        if attn.group_norm is not None:
            hidden_states = attn.group_norm(hidden_states.transpose(1, 2)).transpose(1, 2)

        query = attn.to_q(hidden_states)
        query_tokens = query

        if encoder_hidden_states is None:
            encoder_hidden_states = hidden_states
        elif attn.norm_cross:
            encoder_hidden_states = attn.norm_encoder_hidden_states(encoder_hidden_states)

        key = attn.to_k(encoder_hidden_states)
        value = attn.to_v(encoder_hidden_states)

        inner_dim = key.shape[-1]
        head_dim = inner_dim // attn.heads

        query = query.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)

        key = key.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        value = value.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)

        # the output of sdp = (batch, num_heads, seq_len, head_dim)
        # TODO: add support for attn.scale when we move to Torch 2.1
        hidden_states = F.scaled_dot_product_attention(
            query, key, value, attn_mask=attention_mask, dropout_p=0.0, is_causal=False
        )

        hidden_states = hidden_states.transpose(1, 2).reshape(batch_size, -1, attn.heads * head_dim)
        hidden_states = hidden_states.to(query.dtype)

        # for ip-adapter
        ip_key = self.to_k_ip(image_embedding)
        ip_value = self.to_v_ip(image_embedding)

        ip_key = ip_key.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        ip_value = ip_value.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)

        # the output of sdp = (batch, num_heads, seq_len, head_dim)
        # TODO: add support for attn.scale when we move to Torch 2.1
        ip_hidden_states = F.scaled_dot_product_attention(
            query, ip_key, ip_value, attn_mask=None, dropout_p=0.0, is_causal=False
        )

        ip_hidden_states = ip_hidden_states.transpose(1, 2).reshape(batch_size, -1, attn.heads * head_dim)
        ip_hidden_states = ip_hidden_states.to(query.dtype)

        # for au adapter
        au_key = self.au_to_k(au_embedding)
        au_value = self.au_to_v(au_embedding)

        au_key = au_key.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        au_value = au_value.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)

        au_hidden_states = F.scaled_dot_product_attention(
            query, au_key, au_value, attn_mask=None, dropout_p=0.0, is_causal=False
        )
        au_hidden_states = au_hidden_states.transpose(1, 2).reshape(batch_size, -1, attn.heads * head_dim)
        au_hidden_states = au_hidden_states.to(query.dtype)
        raw_au_hidden_states = au_hidden_states
        au_hidden_states = self._apply_au_gate(au_hidden_states, query_tokens, raw_aus)
        self._capture_spatial_state(raw_au_hidden_states, au_hidden_states, query_tokens, raw_aus)

        hidden_states = hidden_states + ip_scale * ip_hidden_states + au_scale * au_hidden_states

        # linear proj
        hidden_states = attn.to_out[0](hidden_states)
        # dropout
        hidden_states = attn.to_out[1](hidden_states)

        if input_ndim == 4:
            hidden_states = hidden_states.transpose(-1, -2).reshape(batch_size, channel, height, width)

        if attn.residual_connection:
            hidden_states = hidden_states + residual

        hidden_states = hidden_states / attn.rescale_output_factor

        return hidden_states
