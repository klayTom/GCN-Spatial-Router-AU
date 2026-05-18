from typing import Union, Dict, List, Optional
import torch
from torch import nn
import torch.nn.functional as F
from diffusers import UNet2DConditionModel, StableDiffusionPipeline
from huggingface_hub import hf_hub_download
from fineface.au_attention import hack_unet_attn_layers, AUAttnProcessor

AU_IDS = [1, 2, 4, 5, 6, 9, 12, 15, 17, 20, 25, 26]
AU_REGION_GROUPS = {
    "brow": [1, 2, 4],
    "eye": [5, 6],
    "nose": [9],
    "mouth": [12, 15, 17, 20, 25, 26],
}
AU_CROSS_REGION_EDGES = [
    (6, 12),
    (6, 25),
    (9, 17),
    (12, 17),
    (12, 25),
    (15, 17),
    (17, 20),
    (17, 25),
    (17, 26),
    (20, 25),
    (25, 26),
]


def _build_graph_prior(number_of_aus: int, device=None, dtype=None):
    adjacency = torch.zeros(number_of_aus, number_of_aus, device=device, dtype=dtype)
    index = {au_id: idx for idx, au_id in enumerate(AU_IDS[:number_of_aus])}

    for au_ids in AU_REGION_GROUPS.values():
        valid = [index[au_id] for au_id in au_ids if au_id in index]
        for source in valid:
            for target in valid:
                if source != target:
                    adjacency[source, target] = 1.0

    for source_au, target_au in AU_CROSS_REGION_EDGES:
        if source_au in index and target_au in index:
            source = index[source_au]
            target = index[target_au]
            adjacency[source, target] = 1.0
            adjacency[target, source] = 1.0

    return adjacency


class GraphAULayer(nn.Module):
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.self_proj = nn.Linear(hidden_dim, hidden_dim)
        self.neighbor_proj = nn.Linear(hidden_dim, hidden_dim)
        self.mix_norm = nn.LayerNorm(hidden_dim)
        self.ff = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.ff_norm = nn.LayerNorm(hidden_dim)

    def forward(self, hidden_states: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
        aggregated = torch.einsum("ij,bjd->bid", adjacency, hidden_states)
        hidden_states = self.mix_norm(hidden_states + self.self_proj(hidden_states) + self.neighbor_proj(aggregated))
        hidden_states = self.ff_norm(hidden_states + self.ff(hidden_states))
        return hidden_states


class AUEncoder(torch.nn.Module):
    def __init__(
        self,
        number_of_aus: int = 12,
        hidden_dim: int = 64,
        clip_dim: int = 1024,
        pad_zeros: bool = True,
        encoder_type: str = "graph",
        num_graph_layers: int = 2,
    ):
        super().__init__()
        self.n_aus = number_of_aus
        self.hidden_dim = hidden_dim
        self.clip_dim = clip_dim
        self.pad_zeros = pad_zeros
        self.encoder_type = encoder_type
        self.num_graph_layers = num_graph_layers

        if encoder_type == "legacy":
            self.au_encoder = nn.Linear(number_of_aus, hidden_dim)
        elif encoder_type == "graph":
            self.node_embed = nn.Parameter(torch.randn(number_of_aus, hidden_dim) * 0.02)
            self.intensity_proj = nn.Sequential(
                nn.Linear(1, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
            self.raw_residual_proj = nn.Sequential(
                nn.Linear(2, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
            self.graph_layers = nn.ModuleList([GraphAULayer(hidden_dim) for _ in range(num_graph_layers)])
            self.output_proj = nn.Sequential(
                nn.LayerNorm(hidden_dim),
                nn.Linear(hidden_dim, clip_dim),
            )
            self.output_norm = nn.LayerNorm(clip_dim)
            self.graph_strength = nn.Parameter(torch.tensor(1.0))
            self.register_buffer("graph_prior", _build_graph_prior(number_of_aus), persistent=False)
        else:
            raise ValueError(f"Unsupported AU encoder type: {encoder_type}")

    @staticmethod
    def is_legacy_state_dict(state_dict: Dict[str, torch.Tensor]) -> bool:
        return "au_encoder.weight" in state_dict

    @classmethod
    def from_state_dict(
        cls,
        state_dict: Dict[str, torch.Tensor],
        *,
        number_of_aus: int = 12,
        clip_dim: int = 1024,
        pad_zeros: bool = True,
    ) -> "AUEncoder":
        if cls.is_legacy_state_dict(state_dict):
            hidden_dim = state_dict["au_encoder.weight"].shape[0]
            pad_zeros = clip_dim > number_of_aus + hidden_dim
            encoder = cls(
                number_of_aus=number_of_aus,
                hidden_dim=hidden_dim,
                clip_dim=clip_dim,
                pad_zeros=pad_zeros,
                encoder_type="legacy",
            )
        else:
            hidden_dim = state_dict["node_embed"].shape[-1]
            graph_layer_indices = {
                int(key.split(".")[1])
                for key in state_dict.keys()
                if key.startswith("graph_layers.")
            }
            num_graph_layers = max(graph_layer_indices) + 1 if graph_layer_indices else 0
            encoder = cls(
                number_of_aus=number_of_aus,
                hidden_dim=hidden_dim,
                clip_dim=clip_dim,
                encoder_type="graph",
                num_graph_layers=num_graph_layers,
            )
        encoder.load_state_dict(state_dict)
        return encoder

    def _legacy_forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.clone()
        x = torch.cat([x, self.au_encoder(x)], dim=1)
        if self.pad_zeros:
            x = torch.cat(
                [
                    x,
                    torch.zeros(
                        x.shape[0],
                        self.clip_dim - self.n_aus - self.hidden_dim,
                        dtype=x.dtype,
                        device=x.device,
                    ),
                ],
                dim=1,
            )
        return x.reshape(-1, 1, self.clip_dim)

    def _normalized_adjacency(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        prior = self.graph_prior.to(device=device, dtype=dtype)
        adjacency = torch.eye(self.n_aus, device=device, dtype=dtype) + F.softplus(self.graph_strength) * prior
        degree = adjacency.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        return adjacency / degree

    def _graph_forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.clone()
        normalized = (x / 5.0).unsqueeze(-1)
        active = (x > 0).to(dtype=x.dtype).unsqueeze(-1)
        raw_features = torch.cat([normalized, active], dim=-1)

        node_tokens = self.node_embed.unsqueeze(0).to(device=x.device, dtype=x.dtype)
        node_tokens = node_tokens + self.intensity_proj(normalized)
        raw_residual = self.raw_residual_proj(raw_features)

        hidden_states = node_tokens + raw_residual
        adjacency = self._normalized_adjacency(device=x.device, dtype=x.dtype)
        for layer in self.graph_layers:
            hidden_states = layer(hidden_states, adjacency)

        hidden_states = hidden_states + raw_residual
        hidden_states = self.output_proj(hidden_states)
        hidden_states = self.output_norm(hidden_states)
        return hidden_states

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.encoder_type == "legacy":
            return self._legacy_forward(x)
        return self._graph_forward(x)


class FineFacePipeline:
    def __init__(self, cache_dir: str = None):
        self.cache_dir = cache_dir
        self.device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        sd_repo_id = "stabilityai/stable-diffusion-2-1-base"
        fineface_repo_id = "Tvaranka/fineface"
        self.AU_DICT = {f"AU{au}": 0 for au in AU_IDS}

        unet = UNet2DConditionModel.from_pretrained(sd_repo_id, subfolder="unet", cache_dir=cache_dir)
        unet.set_default_attn_processor()
        hack_unet_attn_layers(unet, AUAttnProcessor)
        attn_state = torch.load(hf_hub_download(fineface_repo_id, "attn_processors.ckpt"), map_location=self.device)
        self.use_spatial_gate = any("query_gate" in key for key in attn_state.keys())
        unet.load_state_dict(attn_state, strict=False)
        unet.load_attn_procs(
            fineface_repo_id, weight_name="pytorch_lora_weights.safetensors", adapter_name="unet"
        )
        self.pipe = StableDiffusionPipeline.from_pretrained(sd_repo_id, unet=unet, cache_dir=cache_dir).to(self.device)

        encoder_state = torch.load(hf_hub_download(fineface_repo_id, "au_encoder.ckpt"), map_location="cpu")
        self.au_encoder = AUEncoder.from_state_dict(
            encoder_state,
            number_of_aus=len(AU_IDS),
            clip_dim=self.pipe.unet.config.cross_attention_dim,
        ).to(self.device)

    def prepare_aus(self, aus: Union[Dict, List[Dict]] = None):
        if aus is None:
            aus = [{}]
        if isinstance(aus, Dict):
            aus = [aus]
        # Create empty dict with all AUs
        new_aus_dict = [self.AU_DICT.copy() for _ in aus]
        # Update created dicts with AU prompts
        [new_aus_dict[i].update(aus[i]) for i in range(len(aus))]
        new_aus = [list(au_dict.values()) for au_dict in new_aus_dict]
        new_aus = torch.tensor(new_aus).float().to(self.device)
        # Encode AUs
        au_embeds = self.au_encoder(new_aus)
        uncond_aus = torch.zeros_like(new_aus)
        negative_au_embeds = self.au_encoder(uncond_aus)
        return torch.cat([negative_au_embeds, au_embeds], dim=0), torch.cat([uncond_aus, new_aus], dim=0)

    def encode_aus(self, aus: Union[Dict, List[Dict]] = None):
        au_embeds, _ = self.prepare_aus(aus)
        return au_embeds

    @torch.no_grad()
    def __call__(
        self,
        prompt: Union[str, List[str]] = None,
        aus: Union[Dict, List[Dict]] = None,
        au_scale: float = 1.0,
        height: Optional[int] = None,
        width: Optional[int] = None,
        num_inference_steps: int = 50,
        guidance_scale: float = 7.5,
        negative_prompt: Optional[Union[str, List[str]]] = None,
        **kwargs,
    ):

        au_embeds, raw_aus = self.prepare_aus(aus)
        au_embeds = au_embeds.to(self.device)
        raw_aus = raw_aus.to(self.device)
        cross_attention_kwargs = {"au_embedding": au_embeds, "au_scale": au_scale}
        if self.use_spatial_gate:
            cross_attention_kwargs["raw_aus"] = raw_aus

        output = self.pipe(
            prompt=prompt,
            height=height,
            width=width,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            negative_prompt=negative_prompt,
            cross_attention_kwargs=cross_attention_kwargs,
        )
        return output
        

        
