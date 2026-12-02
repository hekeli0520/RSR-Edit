#!/usr/bin/env bash
# Run RSR-Edit together with the controlled refinement baselines reported in the paper.
# The base-editor row is evaluated and saved automatically for every requested variant.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT_DIR"

PYTHON=${PYTHON:-python}
MODEL=${MODEL:-llama3-8b-it}
EDITOR=${EDITOR:-memit}
DATASETS=${DATASETS:-"counterfact"}
DATATYPES=${DATATYPES:-"wiki_attack rep_attack que_attack"}
SEEDS=${SEEDS:-"42"}
MAX_RECORDS=${MAX_RECORDS:-0}
RESULT_ROOT=${RESULT_ROOT:-./complete_results/rsr_edit/refinement}

# Controlled matrix: Direct-RM, Uniform-HS, Random-Loc, RSR without ordered
# projection, and the complete RSR-Edit method. Objective ablations can be added
# by setting VARIANTS="... wo_early wo_middle wo_late".
VARIANTS=${VARIANTS:-"direct_rm uniform_hs random_localization no_projection full"}

# Shared localization protocol.
REP_PREFIX_REPETITIONS=${REP_PREFIX_REPETITIONS:-10}
EARLY_LAYER_FRAC=${EARLY_LAYER_FRAC:-0.3333333333333333}
MIDDLE_START_FRAC=${MIDDLE_START_FRAC:-0.3333333333333333}
MIDDLE_END_FRAC=${MIDDLE_END_FRAC:-0.6666666666666666}
LATE_POOL_FRAC=${LATE_POOL_FRAC:-0.3333333333333333}
EARLY_LAYER_MODE=${EARLY_LAYER_MODE:-post_edit}
EARLY_NUM_LAYERS=${EARLY_NUM_LAYERS:-0}

# Shared update budget for all refinement variants.
NORMALIZE_LOSSES=${NORMALIZE_LOSSES:-true}
ORDERED_GRADIENT_PROJECTION=${ORDERED_GRADIENT_PROJECTION:-true}
GRADIENT_PRIORITY=${GRADIENT_PRIORITY:-early,middle,late}
GRADIENT_PROJECTION_EPS=${GRADIENT_PROJECTION_EPS:-1e-12}
BASELINE_LOSS_WEIGHT=${BASELINE_LOSS_WEIGHT:-1.0}
DIRECT_RM_MARGIN=${DIRECT_RM_MARGIN:-0.0}
DIRECT_RM_CLEAN_WEIGHT=${DIRECT_RM_CLEAN_WEIGHT:-0.0}
DIRECT_RM_CLEAN_MARGIN=${DIRECT_RM_CLEAN_MARGIN:-0.0}
UNIFORM_HS_DRIFT_EPS=${UNIFORM_HS_DRIFT_EPS:-1e-8}

# Early-stage localization and constraint.
EARLY_SUBSPACE_RANK=${EARLY_SUBSPACE_RANK:-4}
EARLY_PATH_ALPHAS=${EARLY_PATH_ALPHAS:-"1.0,0.75,0.5,0.25,0.0"}
EARLY_BASIS_EPS=${EARLY_BASIS_EPS:-1e-6}
EARLY_DIRECTION_WEIGHTING=${EARLY_DIRECTION_WEIGHTING:-uniform}
EARLY_BASIS_REFRESH_INTERVAL=${EARLY_BASIS_REFRESH_INTERVAL:-0}
EARLY_EPS=${EARLY_EPS:-1e-12}
EARLY_MARGIN=${EARLY_MARGIN:-0.0}

# Middle-stage localization and constraint.
MIDDLE_TARGET_BETA=${MIDDLE_TARGET_BETA:-1.0}
MIDDLE_DRIFT_EPS=${MIDDLE_DRIFT_EPS:-1e-8}
MIDDLE_REQUIRE_POSITIVE=${MIDDLE_REQUIRE_POSITIVE:-true}
MIDDLE_MIN_SCORE=${MIDDLE_MIN_SCORE:-0.0}
MIDDLE_REQUIRE_HEADS=${MIDDLE_REQUIRE_HEADS:-false}
MIDDLE_SCORE_WEIGHTING=${MIDDLE_SCORE_WEIGHTING:-true}
MIDDLE_CAUSAL_PREFILTER_TOPK=${MIDDLE_CAUSAL_PREFILTER_TOPK:-64}
MIDDLE_PROBE_BATCH_SIZE=${MIDDLE_PROBE_BATCH_SIZE:-16}

# Late-stage localization and constraint.
HEAD_SCORE_WEIGHTING=${HEAD_SCORE_WEIGHTING:-true}
REQUIRE_LATE_HEADS=${REQUIRE_LATE_HEADS:-true}
LATE_USE_METRIC_THRESHOLDS=${LATE_USE_METRIC_THRESHOLDS:-true}
LATE_MIN_ABLATION_GAIN=${LATE_MIN_ABLATION_GAIN:-0.0}
LATE_MIN_SCORE=${LATE_MIN_SCORE:-0.7}
LATE_PROBE_BATCH_SIZE=${LATE_PROBE_BATCH_SIZE:-16}

# Runtime controls.
EVAL_BATCH_SIZE=${EVAL_BATCH_SIZE:-16}
CUDA_EMPTY_CACHE_INTERVAL=${CUDA_EMPTY_CACHE_INTERVAL:-0}
OPTIMIZER_FOREACH=${OPTIMIZER_FOREACH:-true}
ENABLE_TF32=${ENABLE_TF32:-true}
REFINE_DISABLE_OUTPUT_ATTENTIONS=${REFINE_DISABLE_OUTPUT_ATTENTIONS:-false}

# Model-specific settings used by all controlled variants.
case "$MODEL" in
  llama3-8b-it)
    REFINEMENT_STEPS=${REFINEMENT_STEPS:-30}
    REFINEMENT_LR=${REFINEMENT_LR:-1e-5}
    REFINEMENT_GRAD_CLIP=${REFINEMENT_GRAD_CLIP:-0.1}
    EARLY_LOSS_WEIGHT=${EARLY_LOSS_WEIGHT:-0.45}
    MIDDLE_LOSS_WEIGHT=${MIDDLE_LOSS_WEIGHT:-0.55}
    LATE_LOSS_WEIGHT=${LATE_LOSS_WEIGHT:-0.25}
    LATE_MARGIN=${LATE_MARGIN:-0.025}
    TOPK_LATE=${TOPK_LATE:-40}
    TOPK_MIDDLE=${TOPK_MIDDLE:-30}
    ;;
  qwen2.5-7b-it)
    REFINEMENT_STEPS=${REFINEMENT_STEPS:-40}
    REFINEMENT_LR=${REFINEMENT_LR:-2.5e-5}
    REFINEMENT_GRAD_CLIP=${REFINEMENT_GRAD_CLIP:-0.18}
    EARLY_LOSS_WEIGHT=${EARLY_LOSS_WEIGHT:-0.45}
    MIDDLE_LOSS_WEIGHT=${MIDDLE_LOSS_WEIGHT:-0.50}
    LATE_LOSS_WEIGHT=${LATE_LOSS_WEIGHT:-0.8}
    LATE_MARGIN=${LATE_MARGIN:-0.04}
    TOPK_LATE=${TOPK_LATE:-50}
    TOPK_MIDDLE=${TOPK_MIDDLE:-30}
    ;;
  qwen2.5-14b-it)
    REFINEMENT_STEPS=${REFINEMENT_STEPS:-30}
    REFINEMENT_LR=${REFINEMENT_LR:-2e-5}
    REFINEMENT_GRAD_CLIP=${REFINEMENT_GRAD_CLIP:-0.13}
    EARLY_LOSS_WEIGHT=${EARLY_LOSS_WEIGHT:-0.40}
    MIDDLE_LOSS_WEIGHT=${MIDDLE_LOSS_WEIGHT:-0.55}
    LATE_LOSS_WEIGHT=${LATE_LOSS_WEIGHT:-1.3}
    LATE_MARGIN=${LATE_MARGIN:-0.04}
    TOPK_LATE=${TOPK_LATE:-60}
    TOPK_MIDDLE=${TOPK_MIDDLE:-30}
    ;;
  *)
    echo "Unsupported MODEL=$MODEL" >&2
    exit 1
    ;;
esac

read -r -a DATASET_ARGS <<< "$DATASETS"
read -r -a DATATYPE_ARGS <<< "$DATATYPES"
read -r -a SEED_ARGS <<< "$SEEDS"
read -r -a VARIANT_ARGS <<< "$VARIANTS"

printf '[RSR-Edit] model=%s editor=%s variants=%s seeds=%s\n' \
  "$MODEL" "$EDITOR" "$VARIANTS" "$SEEDS"
printf '[RSR-Edit] shared budget: steps=%s lr=%s grad_clip=%s\n' \
  "$REFINEMENT_STEPS" "$REFINEMENT_LR" "$REFINEMENT_GRAD_CLIP"

exec "$PYTHON" rsr_edit/rsr_edit.py \
  --model "$MODEL" \
  --editor "$EDITOR" \
  --dataset "${DATASET_ARGS[@]}" \
  --datatype "${DATATYPE_ARGS[@]}" \
  --seeds "${SEED_ARGS[@]}" \
  --max_records "$MAX_RECORDS" \
  --eval_batch_size "$EVAL_BATCH_SIZE" \
  --result_root "$RESULT_ROOT" \
  --refinement_variant "${VARIANT_ARGS[@]}" \
  --gradient_priority "$GRADIENT_PRIORITY" \
  --ordered_gradient_projection "$ORDERED_GRADIENT_PROJECTION" \
  --gradient_projection_eps "$GRADIENT_PROJECTION_EPS" \
  --normalize_losses "$NORMALIZE_LOSSES" \
  --baseline_loss_weight "$BASELINE_LOSS_WEIGHT" \
  --direct_rm_margin "$DIRECT_RM_MARGIN" \
  --direct_rm_clean_weight "$DIRECT_RM_CLEAN_WEIGHT" \
  --direct_rm_clean_margin "$DIRECT_RM_CLEAN_MARGIN" \
  --uniform_hs_drift_eps "$UNIFORM_HS_DRIFT_EPS" \
  --rep_prefix_repetitions "$REP_PREFIX_REPETITIONS" \
  --early_layer_frac "$EARLY_LAYER_FRAC" \
  --middle_start_frac "$MIDDLE_START_FRAC" \
  --middle_end_frac "$MIDDLE_END_FRAC" \
  --pool_layer_frac "$LATE_POOL_FRAC" \
  --early_layer_mode "$EARLY_LAYER_MODE" \
  --early_num_layers "$EARLY_NUM_LAYERS" \
  --refinement_steps "$REFINEMENT_STEPS" \
  --refinement_lr "$REFINEMENT_LR" \
  --refinement_grad_clip "$REFINEMENT_GRAD_CLIP" \
  --early_loss_weight "$EARLY_LOSS_WEIGHT" \
  --early_margin "$EARLY_MARGIN" \
  --early_eps "$EARLY_EPS" \
  --early_subspace_rank "$EARLY_SUBSPACE_RANK" \
  --early_path_alphas "$EARLY_PATH_ALPHAS" \
  --early_basis_eps "$EARLY_BASIS_EPS" \
  --early_direction_weighting "$EARLY_DIRECTION_WEIGHTING" \
  --early_basis_refresh_interval "$EARLY_BASIS_REFRESH_INTERVAL" \
  --middle_loss_weight "$MIDDLE_LOSS_WEIGHT" \
  --middle_target_beta "$MIDDLE_TARGET_BETA" \
  --middle_drift_eps "$MIDDLE_DRIFT_EPS" \
  --middle_require_positive "$MIDDLE_REQUIRE_POSITIVE" \
  --middle_min_score "$MIDDLE_MIN_SCORE" \
  --middle_require_heads "$MIDDLE_REQUIRE_HEADS" \
  --middle_score_weighting "$MIDDLE_SCORE_WEIGHTING" \
  --middle_causal_prefilter_topk "$MIDDLE_CAUSAL_PREFILTER_TOPK" \
  --middle_probe_batch_size "$MIDDLE_PROBE_BATCH_SIZE" \
  --topk_middle "$TOPK_MIDDLE" \
  --late_loss_weight "$LATE_LOSS_WEIGHT" \
  --late_margin "$LATE_MARGIN" \
  --head_score_weighting "$HEAD_SCORE_WEIGHTING" \
  --late_use_metric_thresholds "$LATE_USE_METRIC_THRESHOLDS" \
  --late_min_ablation_gain "$LATE_MIN_ABLATION_GAIN" \
  --late_min_score "$LATE_MIN_SCORE" \
  --late_probe_batch_size "$LATE_PROBE_BATCH_SIZE" \
  --require_late_heads "$REQUIRE_LATE_HEADS" \
  --topk "$TOPK_LATE" \
  --cuda_empty_cache_interval "$CUDA_EMPTY_CACHE_INTERVAL" \
  --optimizer_foreach "$OPTIMIZER_FOREACH" \
  --enable_tf32 "$ENABLE_TF32" \
  --refine_disable_output_attentions "$REFINE_DISABLE_OUTPUT_ATTENTIONS" \
  "$@"
