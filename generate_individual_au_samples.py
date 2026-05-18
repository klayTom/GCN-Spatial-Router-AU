import argparse
import csv
import gc
import json
import re
from contextlib import nullcontext
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from diffusers import DPMSolverMultistepScheduler, StableDiffusionPipeline, UNet2DConditionModel
from PIL import Image, ImageChops, ImageDraw, ImageFont, ImageStat

from fineface.au_attention import AUAttnProcessor, hack_unet_attn_layers
from fineface.fineface_pipeline import AUEncoder, AU_IDS


DEFAULT_PROMPT = (
    "A centered front-facing studio passport photo of Donald Trump, looking directly at the camera, "
    "even soft lighting, plain gray background, high resolution face photo"
)
DEFAULT_BASE_MODEL = "Manojb/stable-diffusion-2-1-base"
PIL_RESAMPLING = getattr(Image, "Resampling", Image)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate single-AU qualitative samples for baseline, Stage1, and Stage2 checkpoints."
    )
    parser.add_argument("--pretrained_model_name_or_path", type=str, default=DEFAULT_BASE_MODEL)
    parser.add_argument("--baseline_checkpoint_dir", type=str, required=True)
    parser.add_argument("--stage1_checkpoint_dir", type=str, required=True)
    parser.add_argument("--stage2_checkpoint_dir", type=str, required=True)
    parser.add_argument("--prompt", type=str, default=DEFAULT_PROMPT)
    parser.add_argument("--prompt_file", type=str, default=None)
    parser.add_argument("--num_prompts", type=int, default=0, help="0 means use every prompt from --prompt_file.")
    parser.add_argument("--prompt_offset", type=int, default=0)
    parser.add_argument("--intensity", type=float, default=5.0)
    parser.add_argument("--output_dir", type=str, default="individual_au_trump_samples")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--num_inference_steps", type=int, default=50)
    parser.add_argument("--guidance_scale", type=float, default=7.5)
    parser.add_argument("--au_scale", type=float, default=1.0)
    parser.add_argument("--negative_prompt", type=str, default=None)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--dtype", choices=["auto", "fp16", "bf16", "fp32", "float32"], default="auto")
    parser.add_argument("--grid_cell_size", type=int, default=192)
    parser.add_argument("--local_files_only", action="store_true")
    parser.add_argument("--no_attention_slicing", action="store_true")
    parser.add_argument("--no_vae_slicing", action="store_true")
    parser.add_argument(
        "--sampler",
        choices=["manual", "pipeline"],
        default="pipeline",
        help="manual calls UNet directly with AU cross-attention kwargs; pipeline uses StableDiffusionPipeline.__call__.",
    )
    return parser.parse_args()


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    requested = torch.device(device_arg)
    if requested.type == "cuda" and not torch.cuda.is_available():
        print("CUDA was requested but is not available. Falling back to CPU.")
        return torch.device("cpu")
    return requested


def resolve_dtype(dtype_arg: str, device: torch.device) -> torch.dtype:
    if device.type == "cpu":
        return torch.float32
    if dtype_arg == "auto":
        return torch.float16
    if dtype_arg == "fp16":
        return torch.float16
    if dtype_arg == "bf16":
        return torch.bfloat16
    return torch.float32


def format_number(value: float) -> str:
    if float(value).is_integer():
        return str(int(value))
    return str(value).replace(".", "_")


def slugify(value: str, max_length: int = 70) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", value).strip("_")
    return (slug or "prompt")[:max_length]


def load_prompt_runs(args: argparse.Namespace) -> List[Tuple[int, str, str]]:
    if args.prompt_file is None:
        return [(0, "single_prompt", args.prompt)]

    prompt_path = Path(args.prompt_file)
    prompts = [
        line.strip()
        for line in prompt_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    if not prompts:
        raise ValueError(f"No prompts found in {prompt_path}")

    selected = prompts[args.prompt_offset :]
    if args.num_prompts > 0:
        selected = selected[: args.num_prompts]
    if not selected:
        raise ValueError(
            f"No prompts selected. prompt_offset={args.prompt_offset}, num_prompts={args.num_prompts}, file has {len(prompts)} prompts."
        )

    runs: List[Tuple[int, str, str]] = []
    for local_index, prompt in enumerate(selected):
        prompt_index = args.prompt_offset + local_index
        runs.append((prompt_index, f"{prompt_index:02d}_{slugify(prompt)}", prompt))
    return runs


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
        name = processor.__class__.__name__
        counts[name] = counts.get(name, 0) + 1
    return counts


class LocalFineFacePipeline:
    def __init__(
        self,
        base_model: str,
        checkpoint_dir: Path,
        device: torch.device,
        torch_dtype: torch.dtype,
        local_files_only: bool = False,
        enable_attention_slicing: bool = True,
        enable_vae_slicing: bool = True,
        sampler: str = "manual",
    ) -> None:
        check_checkpoint_dir(checkpoint_dir)

        self.device = device
        self.torch_dtype = torch_dtype
        self.checkpoint_dir = checkpoint_dir
        self.sampler = sampler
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

        if enable_attention_slicing and hasattr(self.pipe, "enable_attention_slicing"):
            self.pipe.enable_attention_slicing()
        if enable_vae_slicing and hasattr(self.pipe, "enable_vae_slicing"):
            self.pipe.enable_vae_slicing()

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

    def build_cross_attention_kwargs(self, aus: Optional[Dict[str, float]], au_scale: float) -> Dict[str, torch.Tensor]:
        au_embedding, raw_aus = self.encode_aus(aus)
        cross_attention_kwargs = {"au_embedding": au_embedding, "au_scale": au_scale}
        if self.use_spatial_gate:
            cross_attention_kwargs["raw_aus"] = raw_aus
        return cross_attention_kwargs

    def encode_prompt(self, prompt: str, negative_prompt: Optional[str]) -> torch.Tensor:
        text_inputs = self.pipe.tokenizer(
            prompt,
            padding="max_length",
            max_length=self.pipe.tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        )
        text_input_ids = text_inputs.input_ids.to(self.device)
        prompt_embeds = self.pipe.text_encoder(text_input_ids)[0]

        uncond_inputs = self.pipe.tokenizer(
            negative_prompt or "",
            padding="max_length",
            max_length=self.pipe.tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        )
        uncond_input_ids = uncond_inputs.input_ids.to(self.device)
        negative_prompt_embeds = self.pipe.text_encoder(uncond_input_ids)[0]
        return torch.cat([negative_prompt_embeds, prompt_embeds], dim=0).to(dtype=self.torch_dtype)

    @torch.no_grad()
    def generate_with_manual_sampler(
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
        autocast_context = (
            torch.autocast(device_type=self.device.type, dtype=self.torch_dtype)
            if self.device.type == "cuda" and self.torch_dtype != torch.float32
            else nullcontext()
        )
        with autocast_context:
            prompt_embeds = self.encode_prompt(prompt, negative_prompt)
            cross_attention_kwargs = self.build_cross_attention_kwargs(aus, au_scale)

            vae_scale_factor = getattr(
                self.pipe,
                "vae_scale_factor",
                2 ** (len(self.pipe.vae.config.block_out_channels) - 1),
            )
            latent_shape = (
                1,
                self.pipe.unet.config.in_channels,
                height // vae_scale_factor,
                width // vae_scale_factor,
            )
            latents = torch.randn(latent_shape, generator=generator, device=self.device, dtype=self.torch_dtype)

            try:
                self.pipe.scheduler.set_timesteps(num_inference_steps, device=self.device)
            except TypeError:
                self.pipe.scheduler.set_timesteps(num_inference_steps)
            timesteps = self.pipe.scheduler.timesteps
            latents = latents * self.pipe.scheduler.init_noise_sigma

            for timestep in timesteps:
                latent_model_input = torch.cat([latents] * 2)
                latent_model_input = self.pipe.scheduler.scale_model_input(latent_model_input, timestep)
                noise_pred = self.pipe.unet(
                    latent_model_input,
                    timestep,
                    encoder_hidden_states=prompt_embeds,
                    cross_attention_kwargs=cross_attention_kwargs,
                ).sample
                noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
                noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_text - noise_pred_uncond)
                latents = self.pipe.scheduler.step(noise_pred, timestep, latents).prev_sample

            latents = latents / self.pipe.vae.config.scaling_factor
            image = self.pipe.vae.decode(latents.to(dtype=self.pipe.vae.dtype)).sample
            image = (image / 2 + 0.5).clamp(0, 1)
            image = image.detach().cpu().permute(0, 2, 3, 1).float().numpy()
        return self.pipe.numpy_to_pil(image)[0]

    @torch.no_grad()
    def generate_with_pipeline_sampler(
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
        cross_attention_kwargs = self.build_cross_attention_kwargs(aus, au_scale)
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
        if self.sampler == "pipeline":
            return self.generate_with_pipeline_sampler(
                prompt=prompt,
                aus=aus,
                seed=seed,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                au_scale=au_scale,
                height=height,
                width=width,
                negative_prompt=negative_prompt,
            )
        return self.generate_with_manual_sampler(
            prompt=prompt,
            aus=aus,
            seed=seed,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            au_scale=au_scale,
            height=height,
            width=width,
            negative_prompt=negative_prompt,
        )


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


def create_individual_grid(
    output_dir: Path,
    model_names: List[str],
    intensity: float,
    seed: int,
    cell_size: int,
) -> Path:
    label_width = 120
    header_height = 48
    row_height = cell_size + 28
    grid_width = label_width + len(model_names) * cell_size
    grid_height = header_height + len(AU_IDS) * row_height
    grid = Image.new("RGB", (grid_width, grid_height), "white")
    draw = ImageDraw.Draw(grid)
    header_font = load_font(20)
    label_font = load_font(18)
    small_font = load_font(14)

    for col, model_name in enumerate(model_names):
        x0 = label_width + col * cell_size
        draw_centered_text(draw, (x0, 0, x0 + cell_size, header_height), model_name, header_font)

    intensity_slug = format_number(intensity)
    for row, au in enumerate(AU_IDS):
        y0 = header_height + row * row_height
        draw_centered_text(draw, (0, y0, label_width, y0 + cell_size), f"AU{au}", label_font)
        draw_centered_text(
            draw,
            (0, y0 + cell_size, label_width, y0 + row_height),
            f"intensity {intensity_slug}",
            small_font,
            fill=(90, 90, 90),
        )
        for col, model_name in enumerate(model_names):
            image_path = output_dir / model_name / f"AU{au:02d}_intensity_{intensity_slug}_seed{seed}.png"
            image = Image.open(image_path).convert("RGB")
            image.thumbnail((cell_size, cell_size), PIL_RESAMPLING.LANCZOS)
            x = label_width + col * cell_size + (cell_size - image.width) // 2
            y = y0 + (cell_size - image.height) // 2
            grid.paste(image, (x, y))

    for col in range(len(model_names) + 1):
        x = label_width + col * cell_size
        draw.line((x, 0, x, grid_height), fill=(220, 220, 220), width=1)
    for row in range(len(AU_IDS) + 1):
        y = header_height + row * row_height
        draw.line((0, y, grid_width, y), fill=(220, 220, 220), width=1)

    grid_dir = output_dir / "grids"
    grid_dir.mkdir(parents=True, exist_ok=True)
    grid_path = grid_dir / f"individual_au_intensity_{intensity_slug}.png"
    grid.save(grid_path)
    return grid_path


def create_neutral_grid(output_dir: Path, model_names: List[str], seed: int, cell_size: int) -> Path:
    label_width = 120
    header_height = 48
    row_height = cell_size + 28
    grid_width = label_width + len(model_names) * cell_size
    grid_height = header_height + row_height
    grid = Image.new("RGB", (grid_width, grid_height), "white")
    draw = ImageDraw.Draw(grid)
    header_font = load_font(20)
    label_font = load_font(18)

    for col, model_name in enumerate(model_names):
        x0 = label_width + col * cell_size
        draw_centered_text(draw, (x0, 0, x0 + cell_size, header_height), model_name, header_font)

    draw_centered_text(draw, (0, header_height, label_width, header_height + cell_size), "Neutral", label_font)
    for col, model_name in enumerate(model_names):
        image_path = output_dir / model_name / f"neutral_seed{seed}.png"
        image = Image.open(image_path).convert("RGB")
        image.thumbnail((cell_size, cell_size), PIL_RESAMPLING.LANCZOS)
        x = label_width + col * cell_size + (cell_size - image.width) // 2
        y = header_height + (cell_size - image.height) // 2
        grid.paste(image, (x, y))

    for col in range(len(model_names) + 1):
        x = label_width + col * cell_size
        draw.line((x, 0, x, grid_height), fill=(220, 220, 220), width=1)
    draw.line((0, header_height, grid_width, header_height), fill=(220, 220, 220), width=1)

    grid_dir = output_dir / "grids"
    grid_dir.mkdir(parents=True, exist_ok=True)
    grid_path = grid_dir / "neutral_comparison.png"
    grid.save(grid_path)
    return grid_path


def release_pipeline(pipeline: Optional[LocalFineFacePipeline], device: torch.device) -> None:
    del pipeline
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def write_metadata(output_dir: Path, rows: List[Dict[str, object]], args: argparse.Namespace) -> None:
    csv_path = output_dir / "metadata.csv"
    fieldnames = [
        "prompt_index",
        "prompt_slug",
        "model",
        "condition",
        "au",
        "intensity",
        "seed",
        "prompt",
        "checkpoint_dir",
        "image_path",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "prompt": args.prompt,
        "prompt_file": args.prompt_file,
        "num_prompts": args.num_prompts,
        "prompt_offset": args.prompt_offset,
        "intensity": args.intensity,
        "seed": args.seed,
        "height": args.height,
        "width": args.width,
        "num_inference_steps": args.num_inference_steps,
        "guidance_scale": args.guidance_scale,
        "au_scale": args.au_scale,
        "sampler": args.sampler,
        "models": sorted({str(row["model"]): str(row["checkpoint_dir"]) for row in rows}.items()),
        "num_images": len(rows),
    }
    (output_dir / "metadata.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")


def write_difference_report(output_dir: Path, model_names: List[str], intensity: float, seed: int) -> Path:
    intensity_slug = format_number(intensity)
    report_path = output_dir / "difference_report.csv"
    rows: List[Dict[str, object]] = []

    for model_name in model_names:
        neutral_path = output_dir / model_name / f"neutral_seed{seed}.png"
        neutral = Image.open(neutral_path).convert("RGB")
        for au in AU_IDS:
            image_path = output_dir / model_name / f"AU{au:02d}_intensity_{intensity_slug}_seed{seed}.png"
            image = Image.open(image_path).convert("RGB")
            diff = ImageChops.difference(neutral, image)
            stat = ImageStat.Stat(diff)
            extrema = diff.getextrema()
            max_abs_diff = max(channel_max for _, channel_max in extrema)
            mean_abs_diff = sum(stat.mean) / len(stat.mean)
            rows.append(
                {
                    "model": model_name,
                    "au": f"AU{au}",
                    "intensity": intensity,
                    "seed": seed,
                    "mean_abs_pixel_diff_vs_neutral": f"{mean_abs_diff:.6f}",
                    "max_abs_pixel_diff_vs_neutral": max_abs_diff,
                    "image_path": str(image_path),
                }
            )

    with report_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "model",
                "au",
                "intensity",
                "seed",
                "mean_abs_pixel_diff_vs_neutral",
                "max_abs_pixel_diff_vs_neutral",
                "image_path",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    means = [float(row["mean_abs_pixel_diff_vs_neutral"]) for row in rows]
    if means and max(means) < 0.5:
        print()
        print("Warning: AU images are almost identical to the neutral image.")
        print("Try a less identity-locked prompt, a higher INTENSITY, or a larger AU_SCALE for qualitative figures.")
    return report_path


def summarize_prompt_reports(output_dir: Path, prompt_runs: Sequence[Tuple[int, str, str]]) -> None:
    all_rows: List[Dict[str, object]] = []
    summary_rows: List[Dict[str, object]] = []

    for prompt_index, prompt_slug, prompt in prompt_runs:
        report_path = output_dir / prompt_slug / "difference_report.csv"
        if not report_path.exists():
            continue
        rows = list(csv.DictReader(report_path.open(encoding="utf-8")))
        for row in rows:
            row["prompt_index"] = prompt_index
            row["prompt_slug"] = prompt_slug
            row["prompt"] = prompt
            all_rows.append(row)

        values = [float(row["mean_abs_pixel_diff_vs_neutral"]) for row in rows]
        if values:
            summary_rows.append(
                {
                    "prompt_index": prompt_index,
                    "prompt_slug": prompt_slug,
                    "prompt": prompt,
                    "mean_abs_pixel_diff_vs_neutral": f"{sum(values) / len(values):.6f}",
                    "max_abs_pixel_diff_vs_neutral": f"{max(values):.6f}",
                    "min_abs_pixel_diff_vs_neutral": f"{min(values):.6f}",
                    "num_rows": len(values),
                }
            )

    if all_rows:
        all_path = output_dir / "all_difference_report.csv"
        fieldnames = ["prompt_index", "prompt_slug", "prompt"] + [
            key for key in all_rows[0].keys() if key not in {"prompt_index", "prompt_slug", "prompt"}
        ]
        with all_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(all_rows)

    if summary_rows:
        summary_path = output_dir / "prompt_summary.csv"
        with summary_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0].keys()))
            writer.writeheader()
            writer.writerows(sorted(summary_rows, key=lambda row: float(row["mean_abs_pixel_diff_vs_neutral"]), reverse=True))


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    torch_dtype = resolve_dtype(args.dtype, device)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    prompt_runs = load_prompt_runs(args)

    model_specs = [
        ("baseline", Path(args.baseline_checkpoint_dir)),
        ("stage1", Path(args.stage1_checkpoint_dir)),
        ("stage2", Path(args.stage2_checkpoint_dir)),
    ]

    print(f"Prompt source: {args.prompt_file if args.prompt_file else args.prompt}")
    print(f"Selected prompts: {len(prompt_runs)}")
    print(f"Single-AU intensity: {format_number(args.intensity)}")
    print(f"Device: {device}, dtype: {torch_dtype}")
    print(f"Sampler: {args.sampler}")
    print(f"Output directory: {output_dir}")

    metadata_rows: List[Dict[str, object]] = []
    intensity_slug = format_number(args.intensity)
    (output_dir / "prompts_used.txt").write_text(
        "\n".join(prompt for _, _, prompt in prompt_runs) + "\n",
        encoding="utf-8",
    )

    for model_name, checkpoint_dir in model_specs:
        print()
        print(f"Loading {model_name} from {checkpoint_dir}")
        pipeline: Optional[LocalFineFacePipeline] = None
        try:
            pipeline = LocalFineFacePipeline(
                base_model=args.pretrained_model_name_or_path,
                checkpoint_dir=checkpoint_dir,
                device=device,
                torch_dtype=torch_dtype,
                local_files_only=args.local_files_only,
                enable_attention_slicing=not args.no_attention_slicing,
                enable_vae_slicing=not args.no_vae_slicing,
                sampler=args.sampler,
            )
            for prompt_index, prompt_slug, prompt in prompt_runs:
                prompt_seed = args.seed + prompt_index
                prompt_dir = output_dir / prompt_slug
                model_dir = prompt_dir / model_name
                model_dir.mkdir(parents=True, exist_ok=True)

                neutral_path = model_dir / f"neutral_seed{prompt_seed}.png"
                print(f"Generating {model_name}: prompt {prompt_index:02d} neutral")
                neutral_image = pipeline.generate(
                    prompt=prompt,
                    aus={},
                    seed=prompt_seed,
                    num_inference_steps=args.num_inference_steps,
                    guidance_scale=args.guidance_scale,
                    au_scale=args.au_scale,
                    height=args.height,
                    width=args.width,
                    negative_prompt=args.negative_prompt,
                )
                neutral_image.save(neutral_path)
                metadata_rows.append(
                    {
                        "prompt_index": prompt_index,
                        "prompt_slug": prompt_slug,
                        "model": model_name,
                        "condition": "neutral",
                        "au": "",
                        "intensity": 0,
                        "seed": prompt_seed,
                        "prompt": prompt,
                        "checkpoint_dir": str(checkpoint_dir),
                        "image_path": str(neutral_path),
                    }
                )

                for au in AU_IDS:
                    condition = {f"AU{au}": float(args.intensity)}
                    image_path = model_dir / f"AU{au:02d}_intensity_{intensity_slug}_seed{prompt_seed}.png"
                    print(f"Generating {model_name}: prompt {prompt_index:02d} AU{au}={intensity_slug}")
                    image = pipeline.generate(
                        prompt=prompt,
                        aus=condition,
                        seed=prompt_seed,
                        num_inference_steps=args.num_inference_steps,
                        guidance_scale=args.guidance_scale,
                        au_scale=args.au_scale,
                        height=args.height,
                        width=args.width,
                        negative_prompt=args.negative_prompt,
                    )
                    image.save(image_path)
                    metadata_rows.append(
                        {
                            "prompt_index": prompt_index,
                            "prompt_slug": prompt_slug,
                            "model": model_name,
                            "condition": f"AU{au}={intensity_slug}",
                            "au": f"AU{au}",
                            "intensity": args.intensity,
                            "seed": prompt_seed,
                            "prompt": prompt,
                            "checkpoint_dir": str(checkpoint_dir),
                            "image_path": str(image_path),
                        }
                    )
        finally:
            release_pipeline(pipeline, device)

    write_metadata(output_dir, metadata_rows, args)
    model_names = [name for name, _ in model_specs]
    for prompt_index, prompt_slug, _ in prompt_runs:
        prompt_seed = args.seed + prompt_index
        prompt_dir = output_dir / prompt_slug
        write_difference_report(
            output_dir=prompt_dir,
            model_names=model_names,
            intensity=args.intensity,
            seed=prompt_seed,
        )
        create_individual_grid(
            output_dir=prompt_dir,
            model_names=model_names,
            intensity=args.intensity,
            seed=prompt_seed,
            cell_size=args.grid_cell_size,
        )
        create_neutral_grid(
            output_dir=prompt_dir,
            model_names=model_names,
            seed=prompt_seed,
            cell_size=args.grid_cell_size,
        )
    summarize_prompt_reports(output_dir, prompt_runs)

    print()
    print("Generation complete.")
    print(f"Images and metadata: {output_dir}")
    print(f"Prompt summary: {output_dir / 'prompt_summary.csv'}")
    print(f"All difference report: {output_dir / 'all_difference_report.csv'}")


if __name__ == "__main__":
    main()
