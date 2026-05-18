import argparse
import csv
import gc
import json
import re
from contextlib import nullcontext
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from diffusers import DPMSolverMultistepScheduler, StableDiffusionPipeline, UNet2DConditionModel
from PIL import Image, ImageDraw, ImageFont

from fineface.au_attention import (
    AU_INDEX,
    AU_ORDER,
    AU_REGION_GROUPS,
    AUAttnProcessor,
    _build_region_masks,
    hack_unet_attn_layers,
)
from fineface.fineface_pipeline import AUEncoder

PIL_RESAMPLING = getattr(Image, "Resampling", Image)

DEFAULT_PROMPT = (
    "a centered, front-facing studio headshot of a young East Asian woman with shoulder-length black hair, "
    "wearing a plain white shirt, looking directly at the camera"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Visualize FineFace baseline AU update maps and Stage1/Stage2 spatial routing gates."
    )
    parser.add_argument("--pretrained_model_name_or_path", type=str, required=True)
    parser.add_argument("--baseline_checkpoint_dir", type=str, required=True)
    parser.add_argument("--stage1_checkpoint_dir", type=str, required=True)
    parser.add_argument("--stage2_checkpoint_dir", type=str, default=None)
    parser.add_argument("--prompt", type=str, default=DEFAULT_PROMPT)
    parser.add_argument(
        "--aus",
        type=str,
        nargs="+",
        required=True,
        help='AU condition, for example: --aus AU12=5 or --aus "AU12=5,AU25=3".',
    )
    parser.add_argument("--output_dir", type=str, default="spatial_routing_visuals")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--num_inference_steps", type=int, default=50)
    parser.add_argument("--guidance_scale", type=float, default=7.5)
    parser.add_argument("--au_scale", type=float, default=1.0)
    parser.add_argument("--negative_prompt", type=str, default=None)
    parser.add_argument("--dtype", choices=["auto", "float32", "fp16", "bf16"], default="auto")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--map_size", type=int, default=64)
    parser.add_argument("--overlay_alpha", type=float, default=0.55)
    return parser.parse_args()


def resolve_device(device_arg: str) -> torch.device:
    if device_arg != "auto":
        return torch.device(device_arg)
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def resolve_dtype(dtype_arg: str, device: torch.device) -> torch.dtype:
    if dtype_arg == "float32" or device.type == "cpu":
        return torch.float32
    if dtype_arg == "bf16":
        return torch.bfloat16
    if dtype_arg == "fp16":
        return torch.float16
    return torch.float16 if device.type == "cuda" else torch.float32


def parse_aus(values: Sequence[str]) -> Dict[str, float]:
    merged = ",".join(values)
    pairs = [item.strip() for item in re.split(r"[,;\s]+", merged) if item.strip()]
    aus: Dict[str, float] = {}
    for pair in pairs:
        match = re.fullmatch(r"(?:AU)?(\d+)\s*=\s*([0-9]+(?:\.[0-9]+)?)", pair, flags=re.IGNORECASE)
        if not match:
            raise ValueError(f"Invalid AU item: {pair}. Expected AU12=5.")
        au_id = int(match.group(1))
        if au_id not in AU_ORDER:
            raise ValueError(f"Unsupported AU{au_id}. Supported AUs: {AU_ORDER}.")
        aus[f"AU{au_id}"] = float(match.group(2))
    return aus


def condition_slug(aus: Dict[str, float]) -> str:
    parts = []
    for key in sorted(aus, key=lambda item: int(item.replace("AU", ""))):
        value = aus[key]
        parts.append(f"{key}_{str(value).replace('.', '_')}")
    return "_".join(parts)


class LocalFineFacePipeline:
    def __init__(
        self,
        base_model: str,
        checkpoint_dir: Path,
        device: torch.device,
        torch_dtype: torch.dtype,
    ) -> None:
        self.device = device
        self.torch_dtype = torch_dtype
        self.checkpoint_dir = checkpoint_dir
        self.au_dict = {f"AU{au}": 0.0 for au in AU_ORDER}

        attn_path = checkpoint_dir / "attn_processors.ckpt"
        encoder_path = checkpoint_dir / "au_encoder.ckpt"
        lora_path = checkpoint_dir / "pytorch_lora_weights.safetensors"
        if not attn_path.exists():
            raise FileNotFoundError(f"Missing AU adapter checkpoint: {attn_path}")
        if not encoder_path.exists():
            raise FileNotFoundError(f"Missing AU encoder checkpoint: {encoder_path}")
        if not lora_path.exists():
            raise FileNotFoundError(f"Missing LoRA weights: {lora_path}")

        unet = UNet2DConditionModel.from_pretrained(base_model, subfolder="unet", torch_dtype=torch_dtype)
        unet.set_default_attn_processor()
        hack_unet_attn_layers(unet, AUAttnProcessor)

        attn_state = torch.load(attn_path, map_location="cpu")
        self.use_spatial_gate = any("query_gate" in key for key in attn_state.keys())
        unet.load_state_dict(attn_state, strict=False)
        unet.load_attn_procs(str(checkpoint_dir), weight_name=lora_path.name, adapter_name="unet")

        self.pipe = StableDiffusionPipeline.from_pretrained(
            base_model,
            unet=unet,
            torch_dtype=torch_dtype,
            safety_checker=None,
            requires_safety_checker=False,
        )
        self.pipe.scheduler = DPMSolverMultistepScheduler.from_config(self.pipe.scheduler.config)
        self.pipe = self.pipe.to(device)
        self.pipe.set_progress_bar_config(disable=True)

        encoder_state = torch.load(encoder_path, map_location="cpu")
        self.au_encoder = AUEncoder.from_state_dict(
            encoder_state,
            number_of_aus=len(AU_ORDER),
            clip_dim=self.pipe.unet.config.cross_attention_dim,
        ).to(device=device, dtype=torch.float32)
        self.au_encoder.eval()

    def encode_aus(self, aus: Optional[Dict[str, float]]) -> Tuple[torch.Tensor, torch.Tensor]:
        merged = self.au_dict.copy()
        if aus:
            merged.update(aus)
        values = torch.tensor([list(merged.values())], dtype=torch.float32, device=self.device)
        with torch.no_grad():
            cond = self.au_encoder(values)
            uncond = self.au_encoder(torch.zeros_like(values))
        return torch.cat([uncond, cond], dim=0).to(dtype=self.torch_dtype), torch.cat(
            [torch.zeros_like(values), values], dim=0
        )

    def _set_spatial_capture(self, enabled: bool) -> None:
        for name, processor in self.pipe.unet.attn_processors.items():
            if hasattr(processor, "capture_spatial_maps"):
                processor.capture_spatial_maps = enabled
                if enabled:
                    processor.capture_name = name
                    processor.capture_records = []

    def _collect_spatial_records(self) -> List[Dict[str, object]]:
        records: List[Dict[str, object]] = []
        for processor in self.pipe.unet.attn_processors.values():
            if hasattr(processor, "capture_records"):
                records.extend(processor.capture_records)
        return records

    @torch.no_grad()
    def generate_with_capture(
        self,
        prompt: str,
        aus: Dict[str, float],
        seed: int,
        num_inference_steps: int,
        guidance_scale: float,
        au_scale: float,
        height: int,
        width: int,
        negative_prompt: Optional[str],
    ) -> Tuple[Image.Image, List[Dict[str, object]]]:
        generator = torch.Generator(device=self.device).manual_seed(seed)
        au_embedding, raw_aus = self.encode_aus(aus)
        cross_attention_kwargs = {"au_embedding": au_embedding, "au_scale": au_scale}
        if self.use_spatial_gate:
            cross_attention_kwargs["raw_aus"] = raw_aus

        autocast_context = (
            torch.autocast(device_type=self.device.type, dtype=self.torch_dtype)
            if self.device.type == "cuda" and self.torch_dtype != torch.float32
            else nullcontext()
        )

        self._set_spatial_capture(True)
        with autocast_context:
            result = self.pipe(
                prompt=prompt,
                negative_prompt=negative_prompt,
                height=height,
                width=width,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                generator=generator,
                cross_attention_kwargs=cross_attention_kwargs,
            )
        records = self._collect_spatial_records()
        self._set_spatial_capture(False)
        return result.images[0], records


def aggregate_records(records: List[Dict[str, object]], key: str, map_size: int) -> Optional[np.ndarray]:
    resized_maps = []
    for record in records:
        if key not in record:
            continue
        height, width = record["spatial_shape"]
        tensor = record[key].reshape(1, 1, height, width).float().clamp_min(0.0)
        if not torch.isfinite(tensor).all():
            continue
        total = tensor.sum()
        if total <= 1e-8:
            continue
        tensor = tensor / total
        tensor = F.interpolate(tensor, size=(map_size, map_size), mode="bilinear", align_corners=False)
        resized_maps.append(tensor[0, 0])
    if not resized_maps:
        return None
    merged = torch.stack(resized_maps, dim=0).mean(dim=0)
    merged = merged / merged.sum().clamp_min(1e-8)
    return merged.cpu().numpy()


def normalized_for_display(heat: np.ndarray) -> np.ndarray:
    heat = np.maximum(heat.astype(np.float32), 0.0)
    upper = np.percentile(heat, 99.0)
    if upper <= 1e-8:
        upper = float(heat.max()) if heat.max() > 1e-8 else 1.0
    return np.clip(heat / upper, 0.0, 1.0)


def colorize_heatmap(heat: np.ndarray, output_size: Tuple[int, int]) -> Image.Image:
    norm = normalized_for_display(heat)
    red = norm
    green = np.clip(1.5 - np.abs(norm * 2.0 - 1.0) * 1.5, 0.0, 1.0)
    blue = (1.0 - norm) * 0.35
    rgb = np.stack([red, green, blue], axis=-1)
    image = Image.fromarray((rgb * 255).astype(np.uint8), mode="RGB")
    return image.resize(output_size, resample=PIL_RESAMPLING.BILINEAR)


def overlay_heatmap(image: Image.Image, heat: np.ndarray, alpha: float) -> Image.Image:
    base = image.convert("RGBA")
    heat_rgb = colorize_heatmap(heat, base.size).convert("RGBA")
    alpha_mask = normalized_for_display(heat)
    alpha_mask = Image.fromarray((alpha_mask * 255 * alpha).astype(np.uint8), mode="L")
    alpha_mask = alpha_mask.resize(base.size, resample=PIL_RESAMPLING.BILINEAR)
    heat_rgb.putalpha(alpha_mask)
    return Image.alpha_composite(base, heat_rgb).convert("RGB")


def measure_text_width(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont) -> float:
    if hasattr(draw, "textlength"):
        return float(draw.textlength(text, font=font))
    return float(draw.textsize(text, font=font)[0])


def blank_panel(size: Tuple[int, int], label: str) -> Image.Image:
    image = Image.new("RGB", size, color=(238, 238, 238))
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()
    text_width = measure_text_width(draw, label, font)
    draw.text(((size[0] - text_width) / 2, size[1] / 2 - 8), label, fill=(90, 90, 90), font=font)
    return image


def save_map_triplet(
    output_dir: Path,
    model_name: str,
    source_image: Image.Image,
    maps: Dict[str, Optional[np.ndarray]],
    overlay_alpha: float,
) -> Dict[str, Image.Image]:
    rendered: Dict[str, Image.Image] = {}
    source_image.save(output_dir / f"{model_name}_image.png")

    for map_name, heat in maps.items():
        if heat is None:
            continue
        heatmap = colorize_heatmap(heat, source_image.size)
        overlay = overlay_heatmap(source_image, heat, overlay_alpha)
        heatmap.save(output_dir / f"{model_name}_{map_name}.png")
        overlay.save(output_dir / f"{model_name}_{map_name}_overlay.png")
        rendered[map_name] = heatmap
        rendered[f"{map_name}_overlay"] = overlay
    return rendered


def active_regions(aus: Dict[str, float]) -> List[str]:
    regions = []
    active_ids = {
        int(key.replace("AU", ""))
        for key, value in aus.items()
        if value > 0 and int(key.replace("AU", "")) in AU_INDEX
    }
    for region_name, au_ids in AU_REGION_GROUPS.items():
        if active_ids.intersection(au_ids):
            regions.append(region_name)
    return regions


def heat_region_ratio(heat: np.ndarray, mask: torch.Tensor) -> float:
    heat_tensor = torch.tensor(heat, dtype=torch.float32)
    mask = mask.reshape_as(heat_tensor).clamp(0.0, 1.0)
    return float((heat_tensor * mask).sum().item() / max(float(heat_tensor.sum().item()), 1e-8))


def compute_region_metrics(model_name: str, use_spatial_gate: bool, heat: np.ndarray, aus: Dict[str, float]) -> Dict[str, object]:
    height, width = heat.shape
    masks = _build_region_masks(height, width, torch.device("cpu"), torch.float32)
    brow = masks["brow"].reshape(height, width)
    eye = masks["eye"].reshape(height, width)
    nose = masks["nose"].reshape(height, width)
    mouth = masks["mouth"].reshape(height, width)
    upper = torch.clamp(brow + eye, 0.0, 1.0)
    lower = torch.clamp(nose + mouth, 0.0, 1.0)

    regions = active_regions(aus)
    if regions:
        target_mask = torch.stack([masks[region].reshape(height, width) for region in regions], dim=0).max(dim=0).values
    else:
        target_mask = torch.ones(height, width)

    if set(regions).issubset({"mouth", "nose"}):
        leakage_mask = upper
    elif set(regions).issubset({"brow", "eye"}):
        leakage_mask = lower
    else:
        leakage_mask = torch.clamp(1.0 - target_mask, 0.0, 1.0)

    return {
        "model": model_name,
        "use_spatial_gate": use_spatial_gate,
        "active_regions": "+".join(regions) if regions else "none",
        "target_response_ratio": heat_region_ratio(heat, target_mask),
        "leakage_ratio": heat_region_ratio(heat, leakage_mask),
        "upper_face_ratio": heat_region_ratio(heat, upper),
        "lower_face_ratio": heat_region_ratio(heat, lower),
        "brow_ratio": heat_region_ratio(heat, brow),
        "eye_ratio": heat_region_ratio(heat, eye),
        "nose_ratio": heat_region_ratio(heat, nose),
        "mouth_ratio": heat_region_ratio(heat, mouth),
    }


def write_metrics_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def add_title(panel: Image.Image, title: str, title_height: int = 28) -> Image.Image:
    titled = Image.new("RGB", (panel.width, panel.height + title_height), color=(255, 255, 255))
    titled.paste(panel, (0, title_height))
    draw = ImageDraw.Draw(titled)
    font = ImageFont.load_default()
    draw.text((8, 8), title, fill=(20, 20, 20), font=font)
    return titled


def make_comparison_grid(rows: List[Dict[str, object]], output_path: Path) -> None:
    if not rows:
        return
    cell_size = (256, 256)
    title_height = 28
    column_titles = ["Generated image", "AU update energy", "Energy overlay", "Spatial gate"]
    header = Image.new("RGB", (cell_size[0] * len(column_titles), title_height), color=(255, 255, 255))
    draw = ImageDraw.Draw(header)
    font = ImageFont.load_default()
    for index, title in enumerate(column_titles):
        draw.text((index * cell_size[0] + 8, 8), title, fill=(20, 20, 20), font=font)

    rendered_rows = [header]
    for row in rows:
        model_name = row["model_name"]
        source = row["image"].resize(cell_size, resample=PIL_RESAMPLING.LANCZOS)
        energy = row.get("energy_heatmap")
        energy_panel = (
            energy.resize(cell_size, resample=PIL_RESAMPLING.LANCZOS)
            if energy is not None
            else blank_panel(cell_size, "no energy map")
        )
        overlay = row.get("energy_overlay")
        overlay_panel = (
            overlay.resize(cell_size, resample=PIL_RESAMPLING.LANCZOS)
            if overlay is not None
            else blank_panel(cell_size, "no overlay")
        )
        gate = row.get("gate_heatmap")
        gate_panel = (
            gate.resize(cell_size, resample=PIL_RESAMPLING.LANCZOS)
            if gate is not None
            else blank_panel(cell_size, "no spatial gate")
        )
        row_image = Image.new("RGB", (cell_size[0] * 4, cell_size[1]), color=(255, 255, 255))
        for col, panel in enumerate([source, energy_panel, overlay_panel, gate_panel]):
            row_image.paste(panel, (col * cell_size[0], 0))
        rendered_rows.append(add_title(row_image, model_name, title_height=title_height))

    grid = Image.new("RGB", (rendered_rows[0].width, sum(item.height for item in rendered_rows)), color=(255, 255, 255))
    cursor = 0
    for item in rendered_rows:
        grid.paste(item, (0, cursor))
        cursor += item.height
    grid.save(output_path)


def run_one_model(
    model_name: str,
    checkpoint_dir: Path,
    args: argparse.Namespace,
    device: torch.device,
    torch_dtype: torch.dtype,
    aus: Dict[str, float],
    case_dir: Path,
) -> Dict[str, object]:
    print(f"[{model_name}] loading checkpoint: {checkpoint_dir}")
    pipeline = LocalFineFacePipeline(
        base_model=args.pretrained_model_name_or_path,
        checkpoint_dir=checkpoint_dir,
        device=device,
        torch_dtype=torch_dtype,
    )
    print(f"[{model_name}] use_spatial_gate={pipeline.use_spatial_gate}")
    image, records = pipeline.generate_with_capture(
        prompt=args.prompt,
        aus=aus,
        seed=args.seed,
        num_inference_steps=args.num_inference_steps,
        guidance_scale=args.guidance_scale,
        au_scale=args.au_scale,
        height=args.height,
        width=args.width,
        negative_prompt=args.negative_prompt,
    )

    maps = {
        "raw_au_update_energy": aggregate_records(records, "raw_au_update_energy", args.map_size),
        "au_update_energy": aggregate_records(records, "gated_au_update_energy", args.map_size),
        "final_gate": aggregate_records(records, "final_gate", args.map_size),
        "anatomy_prior": aggregate_records(records, "anatomy_prior", args.map_size),
        "query_gate": aggregate_records(records, "query_gate", args.map_size),
    }
    rendered = save_map_triplet(case_dir, model_name, image, maps, args.overlay_alpha)

    metric_rows = []
    energy_map = maps["au_update_energy"]
    if energy_map is not None:
        metric_rows.append(compute_region_metrics(model_name, pipeline.use_spatial_gate, energy_map, aus))

    result = {
        "model_name": model_name,
        "checkpoint_dir": str(checkpoint_dir),
        "use_spatial_gate": pipeline.use_spatial_gate,
        "num_records": len(records),
        "image": image,
        "energy_heatmap": rendered.get("au_update_energy"),
        "energy_overlay": rendered.get("au_update_energy_overlay"),
        "gate_heatmap": rendered.get("final_gate"),
        "metrics": metric_rows,
    }

    del pipeline
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    torch_dtype = resolve_dtype(args.dtype, device)
    aus = parse_aus(args.aus)

    output_dir = Path(args.output_dir).expanduser().resolve()
    case_dir = output_dir / condition_slug(aus)
    case_dir.mkdir(parents=True, exist_ok=True)

    model_specs = [
        ("baseline", Path(args.baseline_checkpoint_dir).expanduser().resolve()),
        ("stage1", Path(args.stage1_checkpoint_dir).expanduser().resolve()),
    ]
    if args.stage2_checkpoint_dir:
        model_specs.append(("stage2", Path(args.stage2_checkpoint_dir).expanduser().resolve()))

    results = []
    metric_rows = []
    for model_name, checkpoint_dir in model_specs:
        result = run_one_model(model_name, checkpoint_dir, args, device, torch_dtype, aus, case_dir)
        results.append(result)
        metric_rows.extend(result["metrics"])

    make_comparison_grid(results, case_dir / "comparison_grid.png")
    write_metrics_csv(case_dir / "localization_metrics.csv", metric_rows)

    metadata = {
        "prompt": args.prompt,
        "aus": aus,
        "seed": args.seed,
        "height": args.height,
        "width": args.width,
        "num_inference_steps": args.num_inference_steps,
        "guidance_scale": args.guidance_scale,
        "au_scale": args.au_scale,
        "negative_prompt": args.negative_prompt,
        "dtype": str(torch_dtype),
        "device": str(device),
        "models": [
            {
                "name": result["model_name"],
                "checkpoint_dir": result["checkpoint_dir"],
                "use_spatial_gate": result["use_spatial_gate"],
                "num_spatial_records": result["num_records"],
            }
            for result in results
        ],
    }
    with (case_dir / "metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, ensure_ascii=False, indent=2)

    print(f"Saved spatial routing visualization to: {case_dir}")
    if metric_rows:
        print("Localization metrics:")
        for row in metric_rows:
            print(
                f"  {row['model']}: target={row['target_response_ratio']:.4f}, "
                f"leakage={row['leakage_ratio']:.4f}, mouth={row['mouth_ratio']:.4f}, "
                f"upper={row['upper_face_ratio']:.4f}"
            )


if __name__ == "__main__":
    main()
