#!/usr/bin/env bash
# Section 4.1: early-stage subject-position MLP-key drift and repair.
set -euo pipefail
cd "$(dirname "$0")/.."

PYTHON=${PYTHON:-python}
ROLLBACK_CASES_ROOT=${ROLLBACK_CASES_ROOT:-xxx}  # Directory containing filtered_rows.json for rollback cases.
read -r -a DATATYPE_ARGS <<< "${DATATYPES:-rep_attack}"

exec "$PYTHON" rsr_edit/exp1_mlp_drift.py \
  --model "${MODEL:-llama3-8b-it}" \
  --editor "${EDITOR:-memit}" \
  --dataset "${DATASET:-counterfact}" \
  --datatypes "${DATATYPE_ARGS[@]}" \
  --rollback_cases_root "$ROLLBACK_CASES_ROOT" \
  --max_samples "${MAX_SAMPLES:-50}" \
  --seed "${SEED:-42}" \
  --early_num_layers "${EARLY_NUM_LAYERS:-0}" \
  --early_layer_frac "${EARLY_LAYER_FRAC:-0.3333333333333333}" \
  --early_margin "${EARLY_MARGIN:-0.0}" \
  --early_path_alphas "${EARLY_PATH_ALPHAS:-1.0,0.75,0.5,0.25,0.0}" \
  --early_subspace_rank "${EARLY_SUBSPACE_RANK:-4}" \
  --early_basis_eps "${EARLY_BASIS_EPS:-1e-6}" \
  --repair_scale "${REPAIR_SCALE:-1.0}" \
  "$@"
