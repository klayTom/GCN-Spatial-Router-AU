import argparse
import csv
import gc
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from PIL import Image, ImageChops, ImageDraw, ImageFont, ImageStat

from fineface.fineface_pipeline import AU_IDS
from generate_individual_au_samples import (
    DEFAULT_BASE_MODEL,
    LocalFineFacePipeline,
    PIL_RESAMPLING,
    format_number,
    resolve_device,
    resolve_dtype,
    slugify,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate Stage2 single-AU samples using the first prompt from a prompt file."
    )
    parser.add_argument("--pretrained_model_name_or_path", type=str, default=DEFAULT_BASE_MODEL)
    parser.add_argument("--checkpoint_dir", type=str, required=True, help="Stage2 checkpoint-* directory.")
    parser.add_argument("--prompt_file", type=str, required=True)
    parser.add_argument("--prompt_index", type=int, default=0)
    parser.add_argument("--intensity", type=float, default=1.0)
    parser.add_argument("--output_dir", type=str, default="stage2_first_prompt_au1_samples")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--num_inference_steps", type=int, default=50)
    parser.add_argument("--guidance_scale", type=float, default=7.5)
    parser.add_argument("--au_scale", type=float, default=1.0)
    parser.add_argument("--negative_prompt", type=str, default=None)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--dtype", choices=["auto", "fp16", "bf16", "fp32", "float32"], default="auto")
    parser.add_argument("--sampler", choices=["pipeline", "manual"], default="pipeline")
    parser.add_argument("--grid_cell_size", type=int, default=192)
    parser.add_argument("--local_files_only", action="store_true")
    parser.add_argument("--include_all_active", action="store_true")
    return parser.parse_args()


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


def build_conditions(intensity: float, include_all_active: bool) -> List[Tuple[str, str, Dict[str, float]]]:
    intensity_slug = format_number(intensity)
    conditions: List[Tuple[str, str, Dict[str, float]]] = [("neutral", "Neutral", {})]
    for au in AU_IDS:
        conditions.append(
            (
                f"AU{au:02d}_intensity_{intensity_slug}",
                f"AU{au}={intensity_slug}",
                {f"AU{au}": float(intensity)},
            )
        )
    if include_all_active:
        conditions.append(
            (
                f"all_AUs_intensity_{intensity_slug}",
                f"All AUs={intensity_slug}",
                {f"AU{au}": float(intensity) for au in AU_IDS},
            )
        )
    return conditions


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
) -> None:
    bbox = draw.textbbox((0, 0), text, font=font)
    width = bbox[2] - bbox[0]
    height = bbox[3] - bbox[1]
    x0, y0, x1, y1 = box
    draw.text(
        (x0 + max(0, (x1 - x0 - width) // 2), y0 + max(0, (y1 - y0 - height) // 2)),
        text,
        fill=(25, 25, 25),
        font=font,
    )


def write_grid(
    output_dir: Path,
    rows: List[Dict[str, object]],
    seed: int,
    cell_size: int,
    grid_name: str,
) -> Path:
    label_width = 150
    header_height = 46
    columns = 4
    image_rows = [row for row in rows if row["condition_id"] != "neutral"]
    neutral_rows = [row for row in rows if row["condition_id"] == "neutral"]
    ordered_rows = neutral_rows + image_rows
    tile_count = len(ordered_rows)
    grid_rows = (tile_count + columns - 1) // columns

    tile_width = label_width + cell_size
    tile_height = header_height + cell_size
    grid = Image.new("RGB", (columns * tile_width, grid_rows * tile_height), "white")
    draw = ImageDraw.Draw(grid)
    label_font = load_font(18)

    for index, row in enumerate(ordered_rows):
        row_index = index // columns
        col_index = index % columns
        x0 = col_index * tile_width
        y0 = row_index * tile_height
        draw.rectangle((x0, y0, x0 + tile_width, y0 + tile_height), outline=(220, 220, 220))
        draw_centered_text(draw, (x0, y0, x0 + tile_width, y0 + header_height), str(row["label"]), label_font)
        image = Image.open(row["image_path"]).convert("RGB")
        image.thumbnail((cell_size, cell_size), PIL_RESAMPLING.LANCZOS)
        image_x = x0 + label_width + (cell_size - image.width) // 2
        image_y = y0 + header_height + (cell_size - image.height) // 2
        grid.paste(image, (image_x, image_y))

    grid_dir = output_dir / "grids"
    grid_dir.mkdir(parents=True, exist_ok=True)
    grid_path = grid_dir / grid_name
    grid.save(grid_path)
    return grid_path


def write_difference_report(output_dir: Path, rows: List[Dict[str, object]]) -> Path:
    neutral_rows = [row for row in rows if row["condition_id"] == "neutral"]
    if not neutral_rows:
        raise ValueError("Missing neutral image for difference report.")
    neutral = Image.open(neutral_rows[0]["image_path"]).convert("RGB")

    report_rows = []
    for row in rows:
        if row["condition_id"] == "neutral":
            continue
        image = Image.open(row["image_path"]).convert("RGB")
        diff = ImageChops.difference(neutral, image)
        stat = ImageStat.Stat(diff)
        extrema = diff.getextrema()
        mean_abs_diff = sum(stat.mean) / len(stat.mean)
        max_abs_diff = max(channel_max for _, channel_max in extrema)
        report_rows.append(
            {
                "condition_id": row["condition_id"],
                "label": row["label"],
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


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    torch_dtype = resolve_dtype(args.dtype, device)
    prompt_file = Path(args.prompt_file)
    checkpoint_dir = Path(args.checkpoint_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    prompt = load_prompt(prompt_file, args.prompt_index)
    prompt_slug = f"{args.prompt_index:02d}_{slugify(prompt)}"
    prompt_dir = output_dir / prompt_slug
    prompt_dir.mkdir(parents=True, exist_ok=True)
    (prompt_dir / "prompt_used.txt").write_text(prompt + "\n", encoding="utf-8")

    print(f"Stage2 checkpoint: {checkpoint_dir}")
    print(f"Prompt file: {prompt_file}")
    print(f"Prompt index: {args.prompt_index}")
    print(f"Prompt: {prompt}")
    print(f"Intensity: {format_number(args.intensity)}")
    print(f"Sampler: {args.sampler}")
    print(f"Device: {device}, dtype: {torch_dtype}")
    print(f"Output: {prompt_dir}")

    pipeline: Optional[LocalFineFacePipeline] = None
    metadata_rows: List[Dict[str, object]] = []
    try:
        pipeline = LocalFineFacePipeline(
            base_model=args.pretrained_model_name_or_path,
            checkpoint_dir=checkpoint_dir,
            device=device,
            torch_dtype=torch_dtype,
            local_files_only=args.local_files_only,
            enable_attention_slicing=True,
            enable_vae_slicing=True,
            sampler=args.sampler,
        )

        conditions = build_conditions(args.intensity, args.include_all_active)
        for condition_id, label, aus in conditions:
            seed = args.seed
            image_path = prompt_dir / f"{condition_id}_seed{seed}.png"
            print(f"Generating {label}")
            image = pipeline.generate(
                prompt=prompt,
                aus=aus,
                seed=seed,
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
                    "prompt_index": args.prompt_index,
                    "prompt": prompt,
                    "condition_id": condition_id,
                    "label": label,
                    "aus": aus,
                    "seed": seed,
                    "checkpoint_dir": str(checkpoint_dir),
                    "image_path": str(image_path),
                }
            )
    finally:
        del pipeline
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    metadata_path = prompt_dir / "metadata.csv"
    with metadata_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(metadata_rows[0].keys()))
        writer.writeheader()
        writer.writerows(metadata_rows)

    intensity_slug = format_number(args.intensity)
    grid_path = write_grid(
        output_dir=prompt_dir,
        rows=metadata_rows,
        seed=args.seed,
        cell_size=args.grid_cell_size,
        grid_name=f"stage2_first_prompt_au_intensity_{intensity_slug}.png",
    )
    report_path = write_difference_report(prompt_dir, metadata_rows)

    print()
    print("Generation complete.")
    print(f"Images: {prompt_dir}")
    print(f"Metadata: {metadata_path}")
    print(f"Difference report: {report_path}")
    print(f"Grid: {grid_path}")


if __name__ == "__main__":
    main()
