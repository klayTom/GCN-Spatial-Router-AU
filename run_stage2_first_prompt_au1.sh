#!/bin/bash
set -euo pipefail

BASE_MODEL="${BASE_MODEL:-Manojb/stable-diffusion-2-1-base}"
PROJECT_ROOT="${PROJECT_ROOT:-/root/autodl-tmp/fineface-main}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-$PROJECT_ROOT/fineface_stage2_graph_spatial_ours/checkpoint-20000}"
PROMPT_FILE="${PROMPT_FILE:-$PROJECT_ROOT/prompts_handcrafted_clean_v2.txt}"
OUTPUT_DIR="${OUTPUT_DIR:-$PROJECT_ROOT/stage2_first_prompt_au1_samples}"

PROMPT_INDEX="${PROMPT_INDEX:-0}"
INTENSITY="${INTENSITY:-1}"
SEED="${SEED:-42}"
HEIGHT="${HEIGHT:-512}"
WIDTH="${WIDTH:-512}"
NUM_INFERENCE_STEPS="${NUM_INFERENCE_STEPS:-50}"
GUIDANCE_SCALE="${GUIDANCE_SCALE:-7.5}"
AU_SCALE="${AU_SCALE:-1.0}"
SAMPLER="${SAMPLER:-pipeline}"
GRID_CELL_SIZE="${GRID_CELL_SIZE:-192}"
LOCAL_FILES_ONLY="${LOCAL_FILES_ONLY:-0}"
INCLUDE_ALL_ACTIVE="${INCLUDE_ALL_ACTIVE:-0}"

cd "$PROJECT_ROOT"
mkdir -p "$OUTPUT_DIR"

local_files_args=()
if [ "$LOCAL_FILES_ONLY" = "1" ]; then
  local_files_args+=(--local_files_only)
fi

all_active_args=()
if [ "$INCLUDE_ALL_ACTIVE" = "1" ]; then
  all_active_args+=(--include_all_active)
fi

echo "Generating Stage2 first-prompt single-AU samples"
echo "  checkpoint: $CHECKPOINT_DIR"
echo "  prompt file: $PROMPT_FILE"
echo "  prompt index: $PROMPT_INDEX"
echo "  intensity: $INTENSITY"
echo "  output: $OUTPUT_DIR"
echo

python -u generate_stage2_first_prompt_au1.py \
  --pretrained_model_name_or_path "$BASE_MODEL" \
  --checkpoint_dir "$CHECKPOINT_DIR" \
  --prompt_file "$PROMPT_FILE" \
  --prompt_index "$PROMPT_INDEX" \
  --intensity "$INTENSITY" \
  --seed "$SEED" \
  --height "$HEIGHT" \
  --width "$WIDTH" \
  --num_inference_steps "$NUM_INFERENCE_STEPS" \
  --guidance_scale "$GUIDANCE_SCALE" \
  --au_scale "$AU_SCALE" \
  --sampler "$SAMPLER" \
  --grid_cell_size "$GRID_CELL_SIZE" \
  --output_dir "$OUTPUT_DIR" \
  "${local_files_args[@]}" \
  "${all_active_args[@]}"

echo
echo "Done. Outputs are under:"
echo "  $OUTPUT_DIR"
