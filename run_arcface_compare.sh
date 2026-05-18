#!/bin/bash
set -euo pipefail

BASE_MODEL="${BASE_MODEL:-Manojb/stable-diffusion-2-1-base}"
PROJECT_ROOT="${PROJECT_ROOT:-/root/autodl-tmp/fineface-main}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$PROJECT_ROOT/visual}"
PROMPT_FILE="${PROMPT_FILE:-$PROJECT_ROOT/prompts_handcrafted_clean_v2.txt}"
ARCFACE_DEVICE="${ARCFACE_DEVICE:-cuda:0}"
ARCFACE_MODEL_NAME="${ARCFACE_MODEL_NAME:-buffalo_l}"
ARCFACE_MODEL_DIR="${ARCFACE_MODEL_DIR:-}"

AFFECTNET_CSV_PATH="${AFFECTNET_CSV_PATH:-/root/autodl-tmp/dataset/affectnet/metadata.csv}"
DISFA_LABEL_PATH="${DISFA_LABEL_PATH:-/root/autodl-tmp/dataset/disfa/DISFA/ActionUnit_Labels}"
DISFA_CAPTIONS_FILE="${DISFA_CAPTIONS_FILE:-/root/autodl-tmp/dataset/disfa/disfa_captions.csv}"

BASELINE_CKPT="${BASELINE_CKPT:-$PROJECT_ROOT/fineface_spatial_id_ours/checkpoint-20000}"
STAGE1_CKPT="${STAGE1_CKPT:-$PROJECT_ROOT/fineface_stage1/checkpoint-20000}"
STAGE2_CKPT="${STAGE2_CKPT:-$PROJECT_ROOT/fineface_stage2_graph_spatial_ours/checkpoint-20000}"

BASELINE_OUT="$OUTPUT_ROOT/paper_eval_baseline_arcface_cleanv2_ckpt20000"
STAGE1_OUT="$OUTPUT_ROOT/paper_eval_stage1_arcface_cleanv2_ckpt20000"
STAGE2_OUT="$OUTPUT_ROOT/paper_eval_stage2_arcface_cleanv2_ckpt20000"
SUMMARY_OUT="$OUTPUT_ROOT/arcface_compare_cleanv2_ckpt20000"

run_eval() {
  local checkpoint_dir="$1"
  local output_dir="$2"
  local arcface_args=()

  if [ -n "$ARCFACE_MODEL_DIR" ]; then
    arcface_args+=(--arcface_model_dir "$ARCFACE_MODEL_DIR")
  fi

  python test_paper.py \
    --pretrained_model_name_or_path "$BASE_MODEL" \
    --checkpoint_dir "$checkpoint_dir" \
    --output_dir "$output_dir" \
    --prompt_file "$PROMPT_FILE" \
    --num_prompts 15 \
    --eval_modes individual combination \
    --individual_intensities 1 2 3 4 5 \
    --combination_source dataset \
    --num_combination_conditions 50 \
    --affectnet_csv_path "$AFFECTNET_CSV_PATH" \
    --disfa_label_path "$DISFA_LABEL_PATH" \
    --disfa_captions_file "$DISFA_CAPTIONS_FILE" \
    --skip_clip_metric \
    --skip_au_metric \
    --arcface_device "$ARCFACE_DEVICE" \
    --arcface_model_name "$ARCFACE_MODEL_NAME" \
    "${arcface_args[@]}"
}

cd "$PROJECT_ROOT"

run_eval "$BASELINE_CKPT" "$BASELINE_OUT"
run_eval "$STAGE1_CKPT" "$STAGE1_OUT"
run_eval "$STAGE2_CKPT" "$STAGE2_OUT"

python summarize_arcface_results.py \
  --baseline_dir "$BASELINE_OUT" \
  --stage1_dir "$STAGE1_OUT" \
  --stage2_dir "$STAGE2_OUT" \
  --output_dir "$SUMMARY_OUT"

echo
echo "ArcFace comparison written to:"
echo "  $SUMMARY_OUT/arcface_comparison.csv"
echo "  $SUMMARY_OUT/arcface_comparison.md"
