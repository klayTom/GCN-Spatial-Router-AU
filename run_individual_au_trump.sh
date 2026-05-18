#!/bin/bash
set -euo pipefail

BASE_MODEL="${BASE_MODEL:-Manojb/stable-diffusion-2-1-base}"
PROJECT_ROOT="${PROJECT_ROOT:-/root/autodl-tmp/fineface-main}"
OUTPUT_DIR="${OUTPUT_DIR:-$PROJECT_ROOT/individual_au_trump_samples}"

BASELINE_CKPT="${BASELINE_CKPT:-$PROJECT_ROOT/fineface_spatial_id_ours/checkpoint-20000}"
STAGE1_CKPT="${STAGE1_CKPT:-$PROJECT_ROOT/fineface_stage1/checkpoint-20000}"
STAGE2_CKPT="${STAGE2_CKPT:-$PROJECT_ROOT/fineface_stage2_graph_spatial_ours/checkpoint-20000}"

PROMPT="${PROMPT:-A centered front-facing studio passport photo of Donald Trump, looking directly at the camera, even soft lighting, plain gray background, high resolution face photo}"
NEGATIVE_PROMPT="${NEGATIVE_PROMPT:-low angle, looking up, side view, profile, cropped face, extreme shadow, blurry, cartoon, distorted face, deformed mouth, extra eyes}"
INTENSITY="${INTENSITY:-3}"
SEED="${SEED:-42}"
HEIGHT="${HEIGHT:-512}"
WIDTH="${WIDTH:-512}"
NUM_INFERENCE_STEPS="${NUM_INFERENCE_STEPS:-50}"
GUIDANCE_SCALE="${GUIDANCE_SCALE:-7.5}"
AU_SCALE="${AU_SCALE:-1.0}"
GRID_CELL_SIZE="${GRID_CELL_SIZE:-192}"
LOCAL_FILES_ONLY="${LOCAL_FILES_ONLY:-0}"
SAMPLER="${SAMPLER:-manual}"

cd "$PROJECT_ROOT"
mkdir -p "$OUTPUT_DIR"

local_files_args=()
if [ "$LOCAL_FILES_ONLY" = "1" ]; then
  local_files_args+=(--local_files_only)
fi

echo "Generating single-AU Trump samples"
echo "  prompt: $PROMPT"
echo "  negative prompt: $NEGATIVE_PROMPT"
echo "  intensity: $INTENSITY"
echo "  sampler: $SAMPLER"
echo "  output: $OUTPUT_DIR"
echo

python -u generate_individual_au_samples.py \
  --pretrained_model_name_or_path "$BASE_MODEL" \
  --baseline_checkpoint_dir "$BASELINE_CKPT" \
  --stage1_checkpoint_dir "$STAGE1_CKPT" \
  --stage2_checkpoint_dir "$STAGE2_CKPT" \
  --prompt "$PROMPT" \
  --negative_prompt "$NEGATIVE_PROMPT" \
  --intensity "$INTENSITY" \
  --seed "$SEED" \
  --height "$HEIGHT" \
  --width "$WIDTH" \
  --num_inference_steps "$NUM_INFERENCE_STEPS" \
  --guidance_scale "$GUIDANCE_SCALE" \
  --au_scale "$AU_SCALE" \
  --grid_cell_size "$GRID_CELL_SIZE" \
  --sampler "$SAMPLER" \
  --output_dir "$OUTPUT_DIR" \
  "${local_files_args[@]}"

echo
echo "Done. Outputs are under:"
echo "  $OUTPUT_DIR"
echo
echo "Paper-check grids:"
echo "  $OUTPUT_DIR/grids/individual_au_intensity_$INTENSITY.png"
echo "  $OUTPUT_DIR/grids/neutral_comparison.png"
