#!/usr/bin/env bash
# Section 4.3: late-stage old-answer extraction analysis.
set -euo pipefail
cd "$(dirname "$0")/.."

PYTHON=${PYTHON:-python}
ROLLBACK_CASES_ROOT=${ROLLBACK_CASES_ROOT:-xxx}  # Directory containing filtered_rows.json for rollback cases.
RESULT_ROOT=${RESULT_ROOT:-./complete_results/rsr_edit/mechanistic_analysis}
read -r -a DATATYPE_ARGS <<< "${DATATYPES:-rep_attack}"

exec "$PYTHON" rsr_edit/exp3_late_answer_extract.py \
  --rsr_code rsr_edit/rsr_edit.py \
  --model "${MODEL:-llama3-8b-it}" \
  --editor "${EDITOR:-memit}" \
  --dataset "${DATASET:-counterfact}" \
  --datatypes "${DATATYPE_ARGS[@]}" \
  --rollback_cases_root "$ROLLBACK_CASES_ROOT" \
  --result_root "$RESULT_ROOT" \
  --max_samples "${MAX_SAMPLES:-50}" \
  --seed "${SEED:-42}" \
  --topk "${TOPK_LATE:-40}" \
  --pool_layer_frac "${POOL_LAYER_FRAC:-0.3333333333333333}" \
  --late_probe_batch_size "${LATE_PROBE_BATCH_SIZE:-8}" \
  --late_min_score "${LATE_MIN_SCORE:-0.7}" \
  --direction_beta "${DIRECTION_BETA:-1.0}" \
  --late_margin "${LATE_MARGIN:-0.025}" \
  --intervention_controls "${INTERVENTION_CONTROLS:-selected,random,opposite}" \
  --intervention_max_cases "${MAX_INTERVENTION_CASES:-20}" \
  "$@"
