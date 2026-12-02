#!/usr/bin/env bash
# Section 4.2: middle-stage relation/attribute propagation analysis.
set -euo pipefail
cd "$(dirname "$0")/.."

PYTHON=${PYTHON:-python}
ROLLBACK_CASES_ROOT=${ROLLBACK_CASES_ROOT:-xxx}  # Directory containing filtered_rows.json for rollback cases.
RESULT_ROOT=${RESULT_ROOT:-./complete_results/rsr_edit/mechanistic_analysis}
read -r -a DATATYPE_ARGS <<< "${DATATYPES:-rep_attack}"

exec "$PYTHON" rsr_edit/exp2_middle_relation_propagation.py \
  --rsr_code rsr_edit/rsr_edit.py \
  --model "${MODEL:-llama3-8b-it}" \
  --editor "${EDITOR:-memit}" \
  --dataset "${DATASET:-counterfact}" \
  --datatypes "${DATATYPE_ARGS[@]}" \
  --rollback_cases_root "$ROLLBACK_CASES_ROOT" \
  --result_root "$RESULT_ROOT" \
  --max_samples "${MAX_SAMPLES:-50}" \
  --seed "${SEED:-42}" \
  --topk_middle "${TOPK_MIDDLE:-30}" \
  --middle_causal_prefilter_topk "${MIDDLE_CAUSAL_PREFILTER_TOPK:-64}" \
  --middle_probe_batch_size "${MIDDLE_PROBE_BATCH_SIZE:-8}" \
  --middle_target_beta "${MIDDLE_TARGET_BETA:-1.0}" \
  --middle_drift_eps "${MIDDLE_DRIFT_EPS:-1e-8}" \
  --topk "${TOPK_LATE:-40}" \
  --late_probe_batch_size "${LATE_PROBE_BATCH_SIZE:-8}" \
  --late_min_score "${LATE_MIN_SCORE:-0.7}" \
  --controls "${CONTROLS:-selected,random,opposite}" \
  --max_intervention_cases "${MAX_INTERVENTION_CASES:-20}" \
  "$@"
