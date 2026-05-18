#!/bin/bash
set -euo pipefail

BASE_MODEL="${BASE_MODEL:-Manojb/stable-diffusion-2-1-base}"
PROJECT_ROOT="${PROJECT_ROOT:-/root/autodl-tmp/fineface-main}"
PROMPT_FILE="${PROMPT_FILE:-$PROJECT_ROOT/prompts_handcrafted_clean_v2.txt}"
OUTPUT_DIR="${OUTPUT_DIR:-$PROJECT_ROOT/combination_au_visuals_stage2_baseline}"

BASELINE_CKPT="${BASELINE_CKPT:-$PROJECT_ROOT/fineface_spatial_id_ours/checkpoint-20000}"
STAGE2_CKPT="${STAGE2_CKPT:-$PROJECT_ROOT/fineface_stage2_graph_spatial_ours/checkpoint-20000}"

PROMPT_INDEX="${PROMPT_INDEX:-2}"
SEED="${SEED:-42}"
HEIGHT="${HEIGHT:-512}"
WIDTH="${WIDTH:-512}"
NUM_INFERENCE_STEPS="${NUM_INFERENCE_STEPS:-50}"
GUIDANCE_SCALE="${GUIDANCE_SCALE:-7.5}"
AU_SCALE="${AU_SCALE:-1.0}"
GRID_CELL_SIZE="${GRID_CELL_SIZE:-256}"
LOCAL_FILES_ONLY="${LOCAL_FILES_ONLY:-0}"

cd "$PROJECT_ROOT"
mkdir -p "$OUTPUT_DIR"

local_files_args=()
if [ "$LOCAL_FILES_ONLY" = "1" ]; then
  local_files_args+=(--local_files_only)
fi

echo "Generating combination AU visualizations"
echo "  baseline: $BASELINE_CKPT"
echo "  stage2: $STAGE2_CKPT"
echo "  prompt file: $PROMPT_FILE"
echo "  prompt index: $PROMPT_INDEX"
echo "  seed: $SEED"
echo "  output: $OUTPUT_DIR"
echo

python -u generate_combination_au_visuals.py \
  --pretrained_model_name_or_path "$BASE_MODEL" \
  --baseline_checkpoint_dir "$BASELINE_CKPT" \
  --stage2_checkpoint_dir "$STAGE2_CKPT" \
  --prompt_file "$PROMPT_FILE" \
  --prompt_index "$PROMPT_INDEX" \
  --seed "$SEED" \
  --height "$HEIGHT" \
  --width "$WIDTH" \
  --num_inference_steps "$NUM_INFERENCE_STEPS" \
  --guidance_scale "$GUIDANCE_SCALE" \
  --au_scale "$AU_SCALE" \
  --grid_cell_size "$GRID_CELL_SIZE" \
  --output_dir "$OUTPUT_DIR" \
  "${local_files_args[@]}"

echo
echo "Done. Outputs are under:"
echo "  $OUTPUT_DIR"
echo
echo "Grid:"
echo "  $OUTPUT_DIR/grids/combination_au_baseline_stage2_grid.png"
