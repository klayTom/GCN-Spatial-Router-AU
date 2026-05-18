import argparse
import csv
import gc
import json
import random
import re
from contextlib import nullcontext
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from diffusers import DPMSolverMultistepScheduler, StableDiffusionPipeline, UNet2DConditionModel
from PIL import Image, ImageChops, ImageDraw, ImageFont, ImageStat

from fineface.au_attention import AUAttnProcessor, hack_unet_attn_layers
from fineface.fineface_pipeline import AUEncoder


AU_IDS = [1, 2, 4, 5, 6, 9, 12, 15, 17, 20, 25, 26]
DEFAULT_BASE_MODEL = "Manojb/stable-diffusion-2-1-base"
PIL_RESAMPLING = getattr(Image, "Resampling", Image)

COMBINATION_CASES = [
    ("00_AU12_AU25", [12, 25]),
    ("01_AU15_AU17_AU4", [15, 17, 4]),
    ("02_AU1_AU2_AU5_AU25_AU26", [1, 2, 5, 25, 26]),
    ("03_AU1_AU2_AU4_AU9", [1, 2, 4, 9]),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate baseline-vs-stage2 qualitative grids for selected combination AU conditions."
    )
    parser.add_argument("--pretrained_model_name_or_path", type=str, default=DEFAULT_BASE_MODEL)
    parser.add_argument("--baseline_checkpoint_dir", type=str, required=True)
    parser.add_argument("--stage2_checkpoint_dir", type=str, required=True)
    parser.add_argument("--prompt_file", type=str, required=True)
    parser.add_argument("--prompt_index", type=int, default=2)
    parser.add_argument("--output_dir", type=str, default="combination_au_visuals_stage2_baseline")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--num_inference_steps", type=int, default=50)
    parser.add_argument("--guidance_scale", type=float, default=7.5)
    parser.add_argument("--au_scale", type=float, default=1.0)
    parser.add_argument("--negative_prompt", type=str, default=None)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--dtype", choices=["auto", "fp16", "bf16", "fp32", "float32"], default="auto")
    parser.add_argument("--grid_cell_size", type=int, default=256)
    parser.add_argument("--local_files_only", action="store_true")
    return parser.parse_args()


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    requested = torch.device(device_arg)
    if requested.type == "cuda" and not torch.cuda.is_available():
        print("CUDA was requested but is not available. Falling back to CPU.")
        return torch.device("cpu")
    return requested


def resolve_dtype(dtype_name: str, device: torch.device) -> torch.dtype:
    if device.type == "cpu":
        return torch.float32
    if dtype_name == "auto":
        return torch.float16
    if dtype_name == "fp16":
        return torch.float16
    if dtype_name == "bf16":
        return torch.bfloat16
    return torch.float32


def slugify(value: str, max_length: int = 80) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", value).strip("_")
    return (slug or "item")[:max_length]


def load_prompt(prompt_file: Path, prompt_index: int) -> str:
    prompts = [
        line.strip()
        for line in prompt_file.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    if not prompts:
        raise ValueError(f"No prompts found in {prompt_file}")
    if prompt_index < 0 or prompt_index >= len(prompts):
        raise IndexError(f"prompt_index={prompt_index} is out of range for {len(prompts)} prompts.")
    return prompts[prompt_index]


def check_checkpoint_dir(checkpoint_dir: Path) -> None:
    required_files = [
        "attn_processors.ckpt",
        "au_encoder.ckpt",
        "pytorch_lora_weights.safetensors",
    ]
    missing = [name for name in required_files if not (checkpoint_dir / name).exists()]
    if missing:
        raise FileNotFoundError(f"{checkpoint_dir} is missing checkpoint files: {missing}")


def summarize_attention_processors(unet: UNet2DConditionModel) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for processor in unet.attn_processors.values():
        class_name = processor.__class__.__name__
        counts[class_name] = counts.get(class_name, 0) + 1
    return counts


class LocalFineFacePipeline:
    def __init__(
        self,
        base_model: str,
        checkpoint_dir: Path,
        device: torch.device,
        torch_dtype: torch.dtype,
        local_files_only: bool = False,
    ) -> None:
        check_checkpoint_dir(checkpoint_dir)

        self.device = device
        self.torch_dtype = torch_dtype
        self.checkpoint_dir = checkpoint_dir
        self.au_dict = {f"AU{au}": 0.0 for au in AU_IDS}

        attn_path = checkpoint_dir / "attn_processors.ckpt"
        encoder_path = checkpoint_dir / "au_encoder.ckpt"
        lora_path = checkpoint_dir / "pytorch_lora_weights.safetensors"

        unet = UNet2DConditionModel.from_pretrained(
            base_model,
            subfolder="unet",
            torch_dtype=torch_dtype,
            local_files_only=local_files_only,
        )
        unet.set_default_attn_processor()
        hack_unet_attn_layers(unet, AUAttnProcessor)

        attn_state = torch.load(attn_path, map_location="cpu")
        self.use_spatial_gate = any("query_gate" in key for key in attn_state.keys())
        load_result = unet.load_state_dict(attn_state, strict=False)
        unet.load_attn_procs(str(checkpoint_dir), weight_name=lora_path.name, adapter_name="unet")
        print(
            "  AU adapter load diagnostics: "
            f"use_spatial_gate={self.use_spatial_gate}, "
            f"missing_keys={len(load_result.missing_keys)}, "
            f"unexpected_keys={len(load_result.unexpected_keys)}, "
            f"attn_processors={summarize_attention_processors(unet)}"
        )

        self.pipe = StableDiffusionPipeline.from_pretrained(
            base_model,
            unet=unet,
            torch_dtype=torch_dtype,
            safety_checker=None,
            requires_safety_checker=False,
            local_files_only=local_files_only,
        )
        self.pipe.scheduler = DPMSolverMultistepScheduler.from_config(self.pipe.scheduler.config)
        self.pipe = self.pipe.to(device)
        self.pipe.set_progress_bar_config(disable=True)

        encoder_state = torch.load(encoder_path, map_location="cpu")
        self.au_encoder = AUEncoder.from_state_dict(
            encoder_state,
            number_of_aus=len(AU_IDS),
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

    @torch.no_grad()
    def generate(
        self,
        prompt: str,
        aus: Optional[Dict[str, float]],
        seed: int,
        num_inference_steps: int,
        guidance_scale: float,
        au_scale: float,
        height: int,
        width: int,
        negative_prompt: Optional[str],
    ) -> Image.Image:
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
        return result.images[0]


def build_case_conditions(seed: int) -> List[Dict[str, object]]:
    rng = random.Random(seed)
    rows: List[Dict[str, object]] = []
    for case_index, (case_id, au_ids) in enumerate(COMBINATION_CASES):
        aus = {f"AU{au}": float(rng.choice([3, 4])) for au in au_ids}
        label = "+".join(f"AU{au}" for au in au_ids)
        label_with_values = "+".join(f"AU{au}={int(aus[f'AU{au}'])}" for au in au_ids)
        rows.append(
            {
                "case_index": case_index,
                "case_id": case_id,
                "label": label,
                "label_with_values": label_with_values,
                "aus": aus,
            }
        )
    return rows


def load_font(size: int) -> ImageFont.ImageFont:
    for font_name in ("DejaVuSans.ttf", "arial.ttf", "Arial.ttf"):
        try:
            return ImageFont.truetype(font_name, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def draw_centered_text(
    draw: ImageDraw.ImageDraw,
    box: Tuple[int, int, int, int],
    text: str,
    font: ImageFont.ImageFont,
    fill: Tuple[int, int, int] = (20, 20, 20),
) -> None:
    bbox = draw.textbbox((0, 0), text, font=font)
    text_width = bbox[2] - bbox[0]
    text_height = bbox[3] - bbox[1]
    x0, y0, x1, y1 = box
    x = x0 + max(0, (x1 - x0 - text_width) // 2)
    y = y0 + max(0, (y1 - y0 - text_height) // 2)
    draw.text((x, y), text, font=font, fill=fill)


def write_metadata(output_dir: Path, rows: List[Dict[str, object]]) -> Path:
    metadata_path = output_dir / "metadata.csv"
    fieldnames = [
        "model",
        "case_index",
        "case_id",
        "label",
        "label_with_values",
        "aus",
        "seed",
        "checkpoint_dir",
        "image_path",
    ]
    with metadata_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return metadata_path


def write_difference_report(output_dir: Path, rows: List[Dict[str, object]]) -> Path:
    neutral_by_model = {
        row["model"]: Image.open(row["image_path"]).convert("RGB")
        for row in rows
        if row["case_id"] == "neutral"
    }
    report_rows: List[Dict[str, object]] = []
    for row in rows:
        if row["case_id"] == "neutral":
            continue
        neutral = neutral_by_model[row["model"]]
        image = Image.open(row["image_path"]).convert("RGB")
        diff = ImageChops.difference(neutral, image)
        stat = ImageStat.Stat(diff)
        extrema = diff.getextrema()
        mean_abs_diff = sum(stat.mean) / len(stat.mean)
        max_abs_diff = max(channel_max for _, channel_max in extrema)
        report_rows.append(
            {
                "model": row["model"],
                "case_id": row["case_id"],
                "label": row["label"],
                "label_with_values": row["label_with_values"],
                "mean_abs_pixel_diff_vs_neutral": f"{mean_abs_diff:.6f}",
                "max_abs_pixel_diff_vs_neutral": max_abs_diff,
                "image_path": row["image_path"],
            }
        )

    report_path = output_dir / "difference_report.csv"
    with report_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(report_rows[0].keys()))
        writer.writeheader()
        writer.writerows(report_rows)
    return report_path


def create_grid(
    output_dir: Path,
    rows: List[Dict[str, object]],
    cases: List[Dict[str, object]],
    model_names: Sequence[str],
    cell_size: int,
) -> Path:
    label_width = 250
    header_height = 52
    row_height = cell_size + 38
    grid_width = label_width + len(model_names) * cell_size
    grid_height = header_height + (len(cases) + 1) * row_height
    grid = Image.new("RGB", (grid_width, grid_height), "white")
    draw = ImageDraw.Draw(grid)
    header_font = load_font(20)
    label_font = load_font(17)
    small_font = load_font(13)

    for col, model_name in enumerate(model_names):
        x0 = label_width + col * cell_size
        draw_centered_text(draw, (x0, 0, x0 + cell_size, header_height), model_name, header_font)

    row_specs = [
        {
            "case_id": "neutral",
            "label": "Neutral",
            "label_with_values": "No AU condition",
        }
    ] + cases

    row_lookup = {(row["case_id"], row["model"]): row for row in rows}
    for row_index, case in enumerate(row_specs):
        y0 = header_height + row_index * row_height
        draw_centered_text(draw, (0, y0, label_width, y0 + cell_size // 2), str(case["label"]), label_font)
        draw_centered_text(
            draw,
            (0, y0 + cell_size // 2, label_width, y0 + cell_size),
            str(case["label_with_values"]),
            small_font,
            fill=(85, 85, 85),
        )
        for col, model_name in enumerate(model_names):
            item = row_lookup[(case["case_id"], model_name)]
            image = Image.open(item["image_path"]).convert("RGB")
            image.thumbnail((cell_size, cell_size), PIL_RESAMPLING.LANCZOS)
            x = label_width + col * cell_size + (cell_size - image.width) // 2
            y = y0 + (cell_size - image.height) // 2
            grid.paste(image, (x, y))

    for col in range(len(model_names) + 1):
        x = label_width + col * cell_size
        draw.line((x, 0, x, grid_height), fill=(220, 220, 220), width=1)
    for row_index in range(len(row_specs) + 1):
        y = header_height + row_index * row_height
        draw.line((0, y, grid_width, y), fill=(220, 220, 220), width=1)

    grid_dir = output_dir / "grids"
    grid_dir.mkdir(parents=True, exist_ok=True)
    grid_path = grid_dir / "combination_au_baseline_stage2_grid.png"
    grid.save(grid_path)
    return grid_path


def generate_for_model(
    model_name: str,
    checkpoint_dir: Path,
    prompt: str,
    cases: List[Dict[str, object]],
    args: argparse.Namespace,
    device: torch.device,
    torch_dtype: torch.dtype,
    output_dir: Path,
) -> List[Dict[str, object]]:
    print(f"[{model_name}] loading checkpoint: {checkpoint_dir}")
    pipeline: Optional[LocalFineFacePipeline] = None
    rows: List[Dict[str, object]] = []
    try:
        pipeline = LocalFineFacePipeline(
            base_model=args.pretrained_model_name_or_path,
            checkpoint_dir=checkpoint_dir,
            device=device,
            torch_dtype=torch_dtype,
            local_files_only=args.local_files_only,
        )
        neutral_dir = output_dir / "neutral"
        neutral_dir.mkdir(parents=True, exist_ok=True)
        neutral_path = neutral_dir / f"{model_name}.png"
        print(f"[{model_name}] generating neutral")
        neutral_image = pipeline.generate(
            prompt=prompt,
            aus={},
            seed=args.seed,
            num_inference_steps=args.num_inference_steps,
            guidance_scale=args.guidance_scale,
            au_scale=args.au_scale,
            height=args.height,
            width=args.width,
            negative_prompt=args.negative_prompt,
        )
        neutral_image.save(neutral_path)
        rows.append(
            {
                "model": model_name,
                "case_index": -1,
                "case_id": "neutral",
                "label": "Neutral",
                "label_with_values": "No AU condition",
                "aus": "{}",
                "seed": args.seed,
                "checkpoint_dir": str(checkpoint_dir),
                "image_path": str(neutral_path),
            }
        )

        for case in cases:
            case_dir = output_dir / "cases" / str(case["case_id"])
            case_dir.mkdir(parents=True, exist_ok=True)
            image_path = case_dir / f"{model_name}.png"
            print(f"[{model_name}] generating {case['label_with_values']}")
            image = pipeline.generate(
                prompt=prompt,
                aus=case["aus"],
                seed=args.seed,
                num_inference_steps=args.num_inference_steps,
                guidance_scale=args.guidance_scale,
                au_scale=args.au_scale,
                height=args.height,
                width=args.width,
                negative_prompt=args.negative_prompt,
            )
            image.save(image_path)
            rows.append(
                {
                    "model": model_name,
                    "case_index": case["case_index"],
                    "case_id": case["case_id"],
                    "label": case["label"],
                    "label_with_values": case["label_with_values"],
                    "aus": json.dumps(case["aus"], sort_keys=True),
                    "seed": args.seed,
                    "checkpoint_dir": str(checkpoint_dir),
                    "image_path": str(image_path),
                }
            )
    finally:
        del pipeline
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return rows


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    torch_dtype = resolve_dtype(args.dtype, device)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    prompt_file = Path(args.prompt_file)
    prompt = load_prompt(prompt_file, args.prompt_index)
    prompt_slug = f"{args.prompt_index:02d}_{slugify(prompt)}"
    cases = build_case_conditions(args.seed)

    (output_dir / "prompt_used.txt").write_text(prompt + "\n", encoding="utf-8")
    (output_dir / "config.json").write_text(
        json.dumps(
            {
                "prompt_file": str(prompt_file),
                "prompt_index": args.prompt_index,
                "prompt_slug": prompt_slug,
                "prompt": prompt,
                "seed": args.seed,
                "height": args.height,
                "width": args.width,
                "num_inference_steps": args.num_inference_steps,
                "guidance_scale": args.guidance_scale,
                "au_scale": args.au_scale,
                "cases": [
                    {
                        "case_id": case["case_id"],
                        "label": case["label"],
                        "label_with_values": case["label_with_values"],
                        "aus": case["aus"],
                    }
                    for case in cases
                ],
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print(f"Prompt index: {args.prompt_index}")
    print(f"Prompt: {prompt}")
    print(f"Device: {device}, dtype: {torch_dtype}")
    print(f"Output directory: {output_dir}")

    model_specs = [
        ("baseline", Path(args.baseline_checkpoint_dir)),
        ("stage2", Path(args.stage2_checkpoint_dir)),
    ]

    rows: List[Dict[str, object]] = []
    for model_name, checkpoint_dir in model_specs:
        rows.extend(generate_for_model(model_name, checkpoint_dir, prompt, cases, args, device, torch_dtype, output_dir))

    metadata_path = write_metadata(output_dir, rows)
    report_path = write_difference_report(output_dir, rows)
    grid_path = create_grid(output_dir, rows, cases, [name for name, _ in model_specs], args.grid_cell_size)

    print()
    print("Generation complete.")
    print(f"Prompt: {output_dir / 'prompt_used.txt'}")
    print(f"Metadata: {metadata_path}")
    print(f"Difference report: {report_path}")
    print(f"Grid: {grid_path}")


if __name__ == "__main__":
    main()
