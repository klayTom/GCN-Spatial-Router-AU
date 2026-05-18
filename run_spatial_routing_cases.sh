#!/bin/bash
set -euo pipefail

BASE_MODEL="${BASE_MODEL:-Manojb/stable-diffusion-2-1-base}"
PROJECT_ROOT="${PROJECT_ROOT:-/root/autodl-tmp/fineface-main}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$PROJECT_ROOT/spatial_routing_visuals_paper_cases}"

BASELINE_CKPT="${BASELINE_CKPT:-$PROJECT_ROOT/fineface_spatial_id_ours/checkpoint-20000}"
STAGE1_CKPT="${STAGE1_CKPT:-$PROJECT_ROOT/fineface_stage1/checkpoint-20000}"
STAGE2_CKPT="${STAGE2_CKPT:-$PROJECT_ROOT/fineface_stage2_graph_spatial_ours/checkpoint-20000}"

PROMPT="${PROMPT:-a centered, front-facing studio headshot of a young East Asian woman with shoulder-length black hair, wearing a plain white shirt, looking directly at the camera}"
SEED="${SEED:-42}"
HEIGHT="${HEIGHT:-512}"
WIDTH="${WIDTH:-512}"
NUM_INFERENCE_STEPS="${NUM_INFERENCE_STEPS:-50}"
GUIDANCE_SCALE="${GUIDANCE_SCALE:-7.5}"
AU_SCALE="${AU_SCALE:-1.0}"
RUN_STAGE2="${RUN_STAGE2:-0}"

CASES=(
  "AU12=4"
  "AU1=4"
  "AU25=4"
  "AU1=4 AU12=4"
  "AU4=4 AU15=4 AU17=4"
)

cd "$PROJECT_ROOT"
mkdir -p "$OUTPUT_ROOT"

stage2_args=()
if [ "$RUN_STAGE2" = "1" ]; then
  stage2_args+=(--stage2_checkpoint_dir "$STAGE2_CKPT")
fi

for case in "${CASES[@]}"; do
  read -r -a au_args <<< "$case"
  echo
  echo "========================================"
  echo "Running spatial routing case: $case"
  echo "========================================"

  python visualize_spatial_routing.py \
    --pretrained_model_name_or_path "$BASE_MODEL" \
    --baseline_checkpoint_dir "$BASELINE_CKPT" \
    --stage1_checkpoint_dir "$STAGE1_CKPT" \
    "${stage2_args[@]}" \
    --prompt "$PROMPT" \
    --aus "${au_args[@]}" \
    --seed "$SEED" \
    --height "$HEIGHT" \
    --width "$WIDTH" \
    --num_inference_steps "$NUM_INFERENCE_STEPS" \
    --guidance_scale "$GUIDANCE_SCALE" \
    --au_scale "$AU_SCALE" \
    --output_dir "$OUTPUT_ROOT"
done

python summarize_spatial_routing_results.py \
  --input_dir "$OUTPUT_ROOT"

echo
echo "Spatial routing visualizations written to:"
echo "  $OUTPUT_ROOT"
echo
echo "Summary files:"
echo "  $OUTPUT_ROOT/spatial_routing_summary.csv"
echo "  $OUTPUT_ROOT/spatial_routing_summary.md"
