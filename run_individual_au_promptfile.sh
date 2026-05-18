#!/bin/bash
set -euo pipefail

BASE_MODEL="${BASE_MODEL:-Manojb/stable-diffusion-2-1-base}"
PROJECT_ROOT="${PROJECT_ROOT:-/root/autodl-tmp/fineface-main}"
PROMPT_FILE="${PROMPT_FILE:-$PROJECT_ROOT/prompts_handcrafted_clean_v2.txt}"
OUTPUT_DIR="${OUTPUT_DIR:-$PROJECT_ROOT/individual_au_promptfile_intensity5_samples}"

BASELINE_CKPT="${BASELINE_CKPT:-$PROJECT_ROOT/fineface_spatial_id_ours/checkpoint-20000}"
STAGE1_CKPT="${STAGE1_CKPT:-$PROJECT_ROOT/fineface_stage1/checkpoint-20000}"
STAGE2_CKPT="${STAGE2_CKPT:-$PROJECT_ROOT/fineface_stage2_graph_spatial_ours/checkpoint-20000}"

INTENSITY="${INTENSITY:-5}"
SEED="${SEED:-42}"
HEIGHT="${HEIGHT:-512}"
WIDTH="${WIDTH:-512}"
NUM_INFERENCE_STEPS="${NUM_INFERENCE_STEPS:-50}"
GUIDANCE_SCALE="${GUIDANCE_SCALE:-7.5}"
AU_SCALE="${AU_SCALE:-1.0}"
GRID_CELL_SIZE="${GRID_CELL_SIZE:-192}"
NUM_PROMPTS="${NUM_PROMPTS:-15}"
PROMPT_OFFSET="${PROMPT_OFFSET:-0}"
SAMPLER="${SAMPLER:-pipeline}"
LOCAL_FILES_ONLY="${LOCAL_FILES_ONLY:-0}"

cd "$PROJECT_ROOT"
mkdir -p "$OUTPUT_DIR"

local_files_args=()
if [ "$LOCAL_FILES_ONLY" = "1" ]; then
  local_files_args+=(--local_files_only)
fi

echo "Generating single-AU samples from prompt file"
echo "  prompt file: $PROMPT_FILE"
echo "  num prompts: $NUM_PROMPTS"
echo "  prompt offset: $PROMPT_OFFSET"
echo "  intensity: $INTENSITY"
echo "  sampler: $SAMPLER"
echo "  output: $OUTPUT_DIR"
echo

python -u generate_individual_au_samples.py \
  --pretrained_model_name_or_path "$BASE_MODEL" \
  --baseline_checkpoint_dir "$BASELINE_CKPT" \
  --stage1_checkpoint_dir "$STAGE1_CKPT" \
  --stage2_checkpoint_dir "$STAGE2_CKPT" \
  --prompt_file "$PROMPT_FILE" \
  --num_prompts "$NUM_PROMPTS" \
  --prompt_offset "$PROMPT_OFFSET" \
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
echo "Prompt ranking:"
echo "  $OUTPUT_DIR/prompt_summary.csv"
echo
echo "Per-prompt grids are under:"
echo "  $OUTPUT_DIR/<prompt_slug>/grids/individual_au_intensity_$INTENSITY.png"
