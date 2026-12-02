#!/usr/bin/env bash
# Section 4.4: single-stage, pairwise, joint, and cross-stage interventions.
set -euo pipefail
cd "$(dirname "$0")/.."

PYTHON=${PYTHON:-python}
ROLLBACK_CASES_ROOT=${ROLLBACK_CASES_ROOT:-xxx}  # Directory containing filtered_rows.json for rollback cases.
RESULT_ROOT=${RESULT_ROOT:-./complete_results/rsr_edit/mechanistic_analysis}
read -r -a DATATYPE_ARGS <<< "${DATATYPES:-rep_attack}"

exec "$PYTHON" rsr_edit/stagewise_causal_coupling_experiment.py \
  --rsr_code rsr_edit/rsr_edit.py \
  --model "${MODEL:-llama3-8b-it}" \
  --editor "${EDITOR:-memit}" \
  --dataset "${DATASET:-counterfact}" \
  --datatypes "${DATATYPE_ARGS[@]}" \
  --rollback_cases_root "$ROLLBACK_CASES_ROOT" \
  --result_root "$RESULT_ROOT" \
  --max_samples "${MAX_SAMPLES:-50}" \
  --seed "${SEED:-42}" \
  --early_layer_mode "${EARLY_LAYER_MODE:-post_edit}" \
  --early_num_layers "${EARLY_NUM_LAYERS:-0}" \
  --early_subspace_rank "${EARLY_SUBSPACE_RANK:-4}" \
  --early_path_alphas "${EARLY_PATH_ALPHAS:-1.0,0.75,0.5,0.25,0.0}" \
  --topk_middle "${TOPK_MIDDLE:-30}" \
  --middle_causal_prefilter_topk "${MIDDLE_CAUSAL_PREFILTER_TOPK:-64}" \
  --middle_probe_batch_size "${MIDDLE_PROBE_BATCH_SIZE:-8}" \
  --middle_target_beta "${MIDDLE_TARGET_BETA:-1.0}" \
  --topk "${TOPK_LATE:-40}" \
  --late_probe_batch_size "${LATE_PROBE_BATCH_SIZE:-8}" \
  --late_min_score "${LATE_MIN_SCORE:-0.7}" \
  --direction_margin_gamma "${LATE_MARGIN:-0.025}" \
  --conditions "${CONDITIONS:-induced,early_only,middle_only,late_only,early_middle,early_late,middle_late,early_middle_late}" \
  "$@"
