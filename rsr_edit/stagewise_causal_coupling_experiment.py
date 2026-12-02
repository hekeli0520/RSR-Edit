"""Stage-wise causal coupling experiment for RSR-Edit.

This version tests the physical middle-stage mechanism used by the updated
three-depth RSR-Edit formulation.  The middle variable is the induction-induced
drift of attention-head propagation signals in the model's middle third at the
prediction position.  It is no longer defined as the relation-conditioned query
of a localized late extraction head.

For each edited case that fails under a real Wiki/Rep/Que induction prefix, the
script measures:

    E_early : harmful early MLP-input projection.
    M_mid   : normalized clean-to-induced drift of selected middle-layer
              relation-propagation head outputs.
    M_late  : old-versus-target extraction margin of localized late heads.
    RM      : full-answer rollback margin, target_NLL - old_NLL.

The diagnostic interventions are:

    induced                  : no intervention.
    early_only              : remove the early harmful-subspace projection.
    middle_only             : patch selected middle-layer propagation signals
                              toward their clean-prompt references.
    late_only               : suppress the positive old-versus-target output
                              component of localized late heads.
    pairwise / joint        : combine the corresponding interventions.

The candidate directional account is therefore

    early MLP-key drift -> middle-layer relation propagation drift
    -> late attribute extraction drift -> final rollback margin.

This experiment tests a candidate pathway and does not assume that the selected
heads form a complete or unique rollback circuit.

Defaults are aligned with the three-depth llama3-8b-it RSR-Edit runner: the
first third for early diagnostics, the middle third for relation propagation,
the last third for late-head localization, top-30 middle heads, top-40 late
heads, a rank-4 harmful subspace, and late margin 0.025.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import sys
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import tqdm

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except Exception:  # pragma: no cover
    plt = None

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rollback_common import (  # noqa: E402
    add_edit_cache_args,
    cached_apply_editing,
    ALG_DICT,
    DEFAULT_DATATYPES,
    MODEL_NAME_DICT,
    load_filtered_rows,
    load_hparams,
    now_stamp,
    restore_model,
    seed_everything,
    ensure_out_dir,
    get_induced_prompt,
    get_clean_prompt,
    get_old_target_answers,
    resolve_exp_dir,
    dump_json,
)
from utils import init_model_tokenizer  # noqa: E402

Head = Tuple[int, int]
PROBE_ORDER = ["wiki_attack", "rep_attack", "que_attack"]
DEFAULT_CONDITIONS = [
    "induced",
    "early_only",
    "middle_only",
    "late_only",
    "early_middle",
    "early_late",
    "middle_late",
    "early_middle_late",
]


def _datatype_suffix(datatype: str) -> str:
    """Convert an attack datatype such as ``rep_attack`` to ``rep``."""
    name = str(datatype).strip()
    if name.endswith("_attack"):
        name = name[:-7]
    return name or "unknown"


def str2bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"true", "1", "yes", "y", "on"}:
        return True
    if text in {"false", "0", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Expected boolean value, got {value!r}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--rsr_code",
        default="rsr_edit/rsr_edit.py",
        help="Three-depth RSR-Edit implementation used as the mechanism source.",
    )
    p.add_argument("--model", default="llama3-8b-it")
    p.add_argument("--editor", default="memit", choices=["rome", "memit", "pmet", "r_rome", "alphaedit"])
    p.add_argument("--dataset", default="counterfact", choices=["counterfact", "zsre"])
    p.add_argument("--datatypes", nargs="+", default=DEFAULT_DATATYPES)
    p.add_argument("--rollback_cases_root", default="")
    p.add_argument("--result_root", default="./complete_results/rsr_edit/mechanistic_analysis")
    p.add_argument("--max_samples", type=int, default=50)
    p.add_argument("--one_induced_prompt_per_case", type=str2bool, nargs="?", const=True, default=True)
    p.add_argument("--seed", type=int, default=42)

    # Non-overlapping physical depth bands. For a 32-layer model, the default
    # boundaries are early 0--10, middle 11--21, and late 22--31.
    p.add_argument("--early_layer_frac", type=float, default=1.0 / 3.0)
    p.add_argument("--middle_start_frac", type=float, default=1.0 / 3.0)
    p.add_argument("--middle_end_frac", type=float, default=2.0 / 3.0)
    p.add_argument("--pool_layer_frac", type=float, default=1.0 / 3.0)

    # Late extraction-head localization: aligned with the llama3-8b-it runner.
    p.add_argument("--topk", type=int, default=40)
    p.add_argument("--late_probe_batch_size", type=int, default=8)
    p.add_argument("--late_use_metric_thresholds", type=str2bool, nargs="?", const=True, default=True)
    p.add_argument("--late_min_ablation_gain", type=float, default=0.0)
    p.add_argument("--late_min_score", type=float, default=0.7)
    p.add_argument("--require_late_heads", type=str2bool, nargs="?", const=True, default=True)
    p.add_argument("--rep_prefix_repetitions", type=int, default=10, help="Compatibility value matching the llama3-8b-it RSR-Edit runner; the actual induced rollback prompt is still used directly here.")

    # Physical middle-stage relation-propagation localization and repair.
    p.add_argument("--middle_mechanism", choices=["middle_relation_output"], default="middle_relation_output")
    p.add_argument("--topk_middle", type=int, default=30)
    p.add_argument("--middle_causal_prefilter_topk", type=int, default=64)
    p.add_argument("--middle_probe_batch_size", type=int, default=8)
    p.add_argument("--middle_target_beta", type=float, default=1.0)
    p.add_argument("--middle_require_positive", type=str2bool, nargs="?", const=True, default=True)
    p.add_argument("--middle_min_score", type=float, default=0.0)
    p.add_argument("--middle_drift_eps", type=float, default=1e-8)
    p.add_argument("--require_middle_heads", type=str2bool, nargs="?", const=True, default=False)
    p.add_argument("--middle_score_weighting", type=str2bool, nargs="?", const=True, default=True)

    # Early harmful-subspace construction and intervention. early_num_layers
    # <= 0 means every valid layer strictly after the edit layer(s), up to the
    # end of the first-third region, exactly as in the updated implementation.
    p.add_argument("--early_subspace_rank", type=int, default=4)
    p.add_argument("--early_path_alphas", default="1.0,0.75,0.5,0.25,0.0")
    p.add_argument("--early_basis_eps", type=float, default=1e-6)
    p.add_argument("--early_direction_weighting", choices=["uniform", "residual_energy"], default="uniform")
    p.add_argument("--early_layer_mode", default="post_edit", choices=["post_edit", "edit", "edit_plus_next", "all_after_edit", "last_third"])
    p.add_argument("--early_num_layers", type=int, default=0)
    p.add_argument("--early_margin", type=float, default=0.0, help="Llama3-8B early harmful-direction margin.")
    p.add_argument("--early_repair_beta", type=float, default=1.0, help="Strength of positive harmful-component removal in the early activation intervention.")

    # Failure filter.
    p.add_argument("--require_induced_old_preference", type=str2bool, nargs="?", const=True, default=True)
    p.add_argument("--rollback_margin_threshold", type=float, default=0.0)

    # Late-stage diagnostic intervention. gamma=0.025 matches the llama3-8b-it
    # L_late margin; beta=1 moves the selected component to that target margin.
    p.add_argument("--head_score_weighting", type=str2bool, nargs="?", const=True, default=True)
    p.add_argument(
        "--head_intervention_mode",
        choices=["direction_suppression", "zero_ablation"],
        default="direction_suppression",
    )
    p.add_argument("--direction_beta", type=float, default=1.0)
    p.add_argument("--direction_margin_gamma", type=float, default=0.025)
    p.add_argument("--direction_apply_all_positions", type=str2bool, nargs="?", const=True, default=False)
    p.add_argument("--head_ablation_positions", choices=["prediction", "all"], default="prediction")

    # Runtime controls used by the accelerated implementation.
    p.add_argument("--cuda_empty_cache_interval", type=int, default=0)
    p.add_argument("--enable_tf32", type=str2bool, nargs="?", const=True, default=True)

    p.add_argument("--conditions", default=",".join(DEFAULT_CONDITIONS))
    p.add_argument("--bootstrap_samples", type=int, default=2000)
    p.add_argument("--make_plots", type=str2bool, nargs="?", const=True, default=True)
    p.add_argument("--cascade_upstream_tol", type=float, default=0.20)
    p.add_argument("--plot_width", type=float, default=2.60)
    p.add_argument("--plot_min_height", type=float, default=1.90)
    p.add_argument("--plot_height_per_condition", type=float, default=0.22)
    p.add_argument("--plot_extra_height", type=float, default=0.85)
    p.add_argument("--plot_dpi", type=int, default=300)
    p.add_argument("--plot_pad_inches", type=float, default=0.01)
    p.add_argument(
        "--bottom_legend_fontsize",
        type=float,
        default=12.5,
        help="Font size of the bottom legend in component_coupling_<attack-prefix>.",
    )
    p.add_argument("--make_bridge_plot", type=str2bool, nargs="?", const=True, default=True)

    add_edit_cache_args(p)
    args = p.parse_args()

    early = float(args.early_layer_frac)
    middle_start = float(args.middle_start_frac)
    middle_end = float(args.middle_end_frac)
    late = float(args.pool_layer_frac)
    if not (0.0 < early < 1.0):
        raise ValueError("--early_layer_frac must be in (0, 1)")
    if not (0.0 <= middle_start < middle_end <= 1.0):
        raise ValueError("Expected 0 <= middle_start_frac < middle_end_frac <= 1")
    if not (0.0 < late < 1.0):
        raise ValueError("--pool_layer_frac must be in (0, 1)")
    if not math.isclose(early, middle_start, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError("early_layer_frac must equal middle_start_frac for a gap-free partition")
    if not math.isclose(middle_end, 1.0 - late, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError("middle_end_frac must equal 1 - pool_layer_frac for a gap-free partition")
    if int(args.topk) < 0 or int(args.topk_middle) < 0:
        raise ValueError("--topk and --topk_middle must be non-negative")
    if int(args.middle_causal_prefilter_topk) < 0 or int(args.middle_probe_batch_size) <= 0:
        raise ValueError("middle prefilter top-k must be non-negative and probe batch size positive")
    if int(args.early_subspace_rank) <= 0:
        raise ValueError("--early_subspace_rank must be >= 1")
    if float(args.early_basis_eps) < 0 or float(args.middle_drift_eps) <= 0:
        raise ValueError("basis/middle eps values must be positive or non-negative as documented")
    if float(args.early_repair_beta) < 0 or float(args.middle_target_beta) < 0 or float(args.direction_beta) < 0:
        raise ValueError("intervention beta values must be non-negative")
    if float(args.early_margin) < 0 or float(args.direction_margin_gamma) < 0:
        raise ValueError("margin values must be non-negative")
    _parse_float_list(args.early_path_alphas)
    return args


def _load_python_module(path: str, module_name: str):
    file_path = Path(path).expanduser().resolve()
    if not file_path.exists():
        raise FileNotFoundError(f"RSR-Edit code not found: {file_path}")
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import RSR-Edit code: {file_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _resolve_exp0(args: argparse.Namespace, datatype: str) -> Optional[Path]:
    default = Path(args.result_root) / args.model / args.editor / f"{args.dataset}_{datatype}"
    return resolve_exp_dir(
        args.rollback_cases_root,
        args.dataset,
        datatype,
        ["exp0_old_token_perturb_*", "exp1_old_token_perturb_*"],
        default,
    )


def _dedupe_rows(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    seen = set()
    for index, row in enumerate(rows):
        key = str(row.get("case_id", row.get("id", index)))
        if key in seen:
            continue
        seen.add(key)
        out.append(row)
    return out


def _request_subject(request: Mapping[str, Any], row: Mapping[str, Any]) -> str:
    for source in [request, row]:
        for key in ["subject", "subj", "entity"]:
            if source.get(key):
                return str(source[key])
    return ""


def _heads_to_strings(heads: Sequence[Head]) -> List[str]:
    return [f"{int(layer)}.{int(head)}" for layer, head in heads]


def _score_map_from_late_locator(payload: Mapping[str, Any]) -> Dict[Head, float]:
    raw = payload.get("late_head_scores", {}) or {}
    out: Dict[Head, float] = {}
    for key, value in raw.items():
        try:
            if isinstance(key, str):
                parts = key.replace("L", "").replace("H", "").replace(":", ".").split(".")
                out[(int(parts[0]), int(parts[1]))] = float(value)
            elif isinstance(key, (tuple, list)) and len(key) >= 2:
                out[(int(key[0]), int(key[1]))] = float(value)
        except Exception:
            continue
    return out


def _attack_locator_payload(tok, induced_prompt: str) -> Dict[str, Any]:
    ids = tok(str(induced_prompt), add_special_tokens=False).get("input_ids", [])
    return {
        "name": "induced_prompt",
        "prompt": str(induced_prompt),
        "source": "exp0_failure_row_attack_prompt",
        "repeat": 0,
        "prefix_unit": None,
        "prefix_text": None,
        "tcrit_positions": [],
        "n_prompt_tokens": int(len(ids)),
    }


def _middle_signal_drift_stats(
    rsr,
    model,
    tok,
    prompt: str,
    refs: Sequence[Any],
    scores: Mapping[Head, float],
    use_score_weighting: bool,
    eps: float,
) -> Dict[str, Any]:
    """Normalized drift of physical middle-head propagation signals."""
    heads = [ref.key for ref in refs]
    current = rsr.capture_middle_relation_outputs(model, tok, prompt, heads, detach=True)
    weights = _normalize_weights(heads, scores, use_score_weighting)
    total = 0.0
    raw_total = 0.0
    per_head = []
    n = 0
    for ref in refs:
        vec = current.get(ref.key)
        clean = getattr(ref, "clean_signal", None)
        base_energy = float(getattr(ref, "base_drift_energy", 0.0))
        if vec is None or clean is None or int(vec.numel()) != int(clean.numel()):
            continue
        diff = vec.float().reshape(-1) - clean.float().reshape(-1)
        energy = float(torch.sum(diff * diff).item())
        normalized = energy / (base_energy + float(eps))
        weight = float(weights.get(ref.key, 0.0))
        total += weight * normalized
        raw_total += weight * energy
        n += 1
        per_head.append({
            "head": f"{ref.layer}.{ref.head}",
            "weight": weight,
            "middle_signal_drift_energy": energy,
            "base_middle_signal_drift_energy": base_energy,
            "normalized_middle_signal_drift": normalized,
        })
    return {"margin": float(total), "raw": float(raw_total), "n_heads_captured": n, "per_head": per_head}


def _localize_actual_attack_middle_targets(
    rsr,
    model,
    tok,
    request: Mapping[str, Any],
    clean_prompt: str,
    induced_prompt: str,
    old_answer: str,
    target_answer: str,
    subject: str,
    args: argparse.Namespace,
    case_id: Any,
) -> Tuple[List[Any], Dict[Head, float], List[Head], Dict[Head, float], str, Dict[str, Any], Dict[str, Any]]:
    """Localize physical middle propagation heads and late extraction heads."""
    attack_payload = _attack_locator_payload(tok, induced_prompt)
    late_locator = rsr.locate_late_extraction_heads(
        model, tok, request, clean_prompt, attack_payload, args
    )
    late_heads = [
        (int(layer), int(head))
        for layer, head in late_locator.get("selected_heads", [])
    ]
    late_scores = _score_map_from_late_locator(late_locator)
    if not late_heads:
        return [], {}, [], {}, "", {"error": "induced-prompt late locator returned no heads"}, dict(late_locator or {})

    # rsr_edit.locate_middle_relation_propagation_targets gates on
    # args.middle_loss / args.middle_loss_weight and reads the remaining
    # middle-stage options (middle_start_frac, middle_end_frac, topk_middle,
    # middle_causal_prefilter_topk, middle_probe_batch_size,
    # middle_require_positive, middle_min_score, middle_target_beta,
    # middle_drift_eps) directly. Those are already defined by this script's
    # argparse; only the enable flag and its weight are not exposed here, so
    # set them explicitly to keep the middle-stage localization active.
    args.middle_loss = True
    args.middle_loss_weight = float(getattr(args, "middle_loss_weight", 1.0))

    refs, middle_scores, source, diagnostics = rsr.locate_middle_relation_propagation_targets(
        model=model,
        tok=tok,
        clean_prompt=clean_prompt,
        induction_prompt=induced_prompt,
        old_answer=old_answer,
        target_answer=target_answer,
        args=args,
        case_id=case_id,
    )
    return (
        list(refs or []),
        {(int(k[0]), int(k[1])): float(v) for k, v in (middle_scores or {}).items()},
        late_heads,
        late_scores,
        str(source or "middle_relation_propagation"),
        dict(diagnostics or {}),
        dict(late_locator or {}),
    )


def _normalize_weights(heads: Sequence[Head], scores: Mapping[Head, float], use_scores: bool) -> Dict[Head, float]:
    heads = [(int(layer), int(head)) for layer, head in heads]
    if not heads:
        return {}
    if use_scores:
        raw = np.asarray([max(float(scores.get(head, 0.0)), 0.0) for head in heads], dtype=float)
        if float(raw.sum()) <= 1e-12:
            raw = np.ones(len(heads), dtype=float)
    else:
        raw = np.ones(len(heads), dtype=float)
    raw /= raw.sum()
    return {head: float(weight) for head, weight in zip(heads, raw)}


def _sequence_stats(rsr, model, tok, prompt: str, old_answer: str, target_answer: str) -> Dict[str, float]:
    stats = dict(rsr.forward_sequence_margin_stats(model, tok, prompt, old_answer, target_answer))
    old_nll = float(stats["old_nll"])
    new_nll = float(stats["new_nll"])
    mean_logp_old = float(stats.get("mean_logp_old", -old_nll))
    mean_logp_new = float(stats.get("mean_logp_new", -new_nll))
    stats.update({
        "mean_logp_old": mean_logp_old,
        "mean_logp_new": mean_logp_new,
        "p_old_geo": float(math.exp(max(-80.0, min(0.0, mean_logp_old)))),
        "p_new_geo": float(math.exp(max(-80.0, min(0.0, mean_logp_new)))),
        "new_minus_old_logp": float(mean_logp_new - mean_logp_old),
    })
    return stats


def _prediction_position(tok, prompt: str) -> int:
    ids = tok(str(prompt), add_special_tokens=False).get("input_ids", [])
    return max(0, len(ids) - 1)


def _parse_float_list(text: str) -> List[float]:
    return [float(x.strip()) for x in str(text).split(",") if x.strip()]


def _infer_edit_layers_from_hparams(hparams: Any) -> List[int]:
    """Best-effort fallback for MEMIT/ROME-style hparams layer fields."""
    for name in ("layers", "layer_ids", "layer", "rewrite_layers"):
        value = getattr(hparams, name, None)
        if value is None and isinstance(hparams, Mapping):
            value = hparams.get(name)
        if value is None:
            continue
        values = value if isinstance(value, (list, tuple, set)) else [value]
        out = []
        for item in values:
            try:
                out.append(int(item))
            except (TypeError, ValueError):
                continue
        if out:
            return sorted(set(out))
    return []


def _resolve_key_layers(rsr, model, hparams, args) -> List[int]:
    """Resolve exactly the same early-layer set as the checked RSR-Edit code.

    Preferred path delegates to ``rsr._resolve_key_grad_layers``. The local
    fallback preserves the three-depth partition and the post-edit causal rule:
    actual early layers begin strictly after each edit layer and end at
    ``ceil(early_layer_frac * L) - 1``. ``early_num_layers <= 0`` means use
    every valid downstream layer up to that boundary.
    """
    if hasattr(rsr, "_resolve_key_grad_layers"):
        try:
            return [int(x) for x in rsr._resolve_key_grad_layers(model, hparams, args)]
        except Exception as exc:
            print(f"[stagewise-coupling] warning: RSR key-layer resolver failed; using aligned fallback: {type(exc).__name__}: {exc}")

    n_model_layers = (
        int(rsr.model_num_layers_auto(model))
        if hasattr(rsr, "model_num_layers_auto")
        else len(rsr.get_transformer_layers(model))
    )
    frac = float(getattr(args, "early_layer_frac", 0.5))
    max_layer = min(n_model_layers - 1, max(0, int(math.ceil(frac * n_model_layers)) - 1))
    edit_layers = [x for x in _infer_edit_layers_from_hparams(hparams) if 0 <= int(x) < n_model_layers]
    if not edit_layers:
        edit_layers = [max(0, max_layer - 1)]

    mode = str(getattr(args, "early_layer_mode", "post_edit")).strip().lower()
    count = int(getattr(args, "early_num_layers", 0))
    first_edit = min(edit_layers)
    selected = set()
    if mode == "post_edit":
        for edit_layer in edit_layers:
            start = int(edit_layer) + 1
            end = n_model_layers if count <= 0 else min(n_model_layers, start + count)
            selected.update(range(start, end))
    elif mode == "all_after_edit":
        selected.update(range(first_edit + 1, n_model_layers))
    elif mode == "edit":
        selected.update(edit_layers)
    elif mode == "edit_plus_next":
        end = n_model_layers if count <= 0 else min(n_model_layers, first_edit + count)
        selected.update(range(first_edit, end))
    elif mode == "last_third":
        late_start = int(math.ceil((1.0 - float(getattr(args, "pool_layer_frac", 0.5))) * n_model_layers))
        selected.update(layer for layer in range(late_start, n_model_layers) if layer > first_edit)
    else:
        raise ValueError(f"Unsupported early_layer_mode: {mode!r}")
    return sorted(layer for layer in selected if 0 <= int(layer) <= max_layer)


def _subject_last_pos(rsr, tok, prompt: str, subject: str) -> int:
    if hasattr(rsr, "_token_positions_for_subject"):
        positions = rsr._token_positions_for_subject(tok, prompt, subject)
        if positions:
            return int(positions[-1])
    ids = tok(str(prompt), add_special_tokens=False).get("input_ids", [])
    return max(0, len(ids) - 1)


class EarlyBasis:
    def __init__(self, layer: int, clean_pos: int, attack_pos: int, clean_vec: torch.Tensor, basis: List[torch.Tensor], weights: List[float]):
        self.layer = int(layer)
        self.clean_pos = int(clean_pos)
        self.attack_pos = int(attack_pos)
        self.clean_vec = clean_vec.detach().float().reshape(-1)
        self.basis = [q.detach().float().reshape(-1) for q in basis]
        self.weights = [float(w) for w in weights] if weights else [1.0 for _ in self.basis]


def _build_early_bases(rsr, model, tok, clean_prompt: str, induced_prompt: str, subject: str, old_answer: str, target_answer: str, layers: Sequence[int], args) -> Tuple[List[EarlyBasis], List[Dict[str, Any]]]:
    required = ["_build_path_gradient_harmful_basis"]
    missing = [name for name in required if not hasattr(rsr, name)]
    if missing:
        raise RuntimeError(f"RSR-Edit code missing early-basis functions: {missing}")
    clean_pos = _subject_last_pos(rsr, tok, clean_prompt, subject)
    attack_pos = _subject_last_pos(rsr, tok, induced_prompt, subject)
    layers = sorted({int(layer) for layer in layers})
    alphas = _parse_float_list(args.early_path_alphas)

    # Reuse the accelerated multi-layer capture helper when available: clean and
    # induced activations each require one forward, rather than two forwards per layer.
    if hasattr(rsr, "_capture_refinement_prompt_activations"):
        clean_map, _ = rsr._capture_refinement_prompt_activations(
            model, tok, clean_prompt,
            mlp_layer_positions={layer: clean_pos for layer in layers},
            middle_heads=None,
            detach=True,
        )
        attack_map, _ = rsr._capture_refinement_prompt_activations(
            model, tok, induced_prompt,
            mlp_layer_positions={layer: attack_pos for layer in layers},
            middle_heads=None,
            detach=True,
        )
    else:
        if not hasattr(rsr, "_capture_mlp_post_activation_at_position"):
            raise RuntimeError("RSR-Edit code missing MLP activation capture helpers")
        clean_map = {
            layer: rsr._capture_mlp_post_activation_at_position(model, tok, clean_prompt, layer, clean_pos, detach=True)
            for layer in layers
        }
        attack_map = {
            layer: rsr._capture_mlp_post_activation_at_position(model, tok, induced_prompt, layer, attack_pos, detach=True)
            for layer in layers
        }

    bases: List[EarlyBasis] = []
    diags: List[Dict[str, Any]] = []
    for layer in layers:
        clean_vec = clean_map.get(layer)
        attack_vec = attack_map.get(layer)
        diag: Dict[str, Any] = {"layer": layer, "clean_pos": clean_pos, "attack_pos": attack_pos}
        if clean_vec is None or attack_vec is None:
            diag["status"] = "missing_clean_or_attack_vec"
            diags.append(diag)
            continue
        if int(clean_vec.numel()) != int(attack_vec.numel()):
            diag.update({
                "status": "clean_attack_size_mismatch",
                "clean_numel": int(clean_vec.numel()),
                "attack_numel": int(attack_vec.numel()),
            })
            diags.append(diag)
            continue
        try:
            basis, weights, basis_diag = rsr._build_path_gradient_harmful_basis(
                model=model,
                tok=tok,
                prompt=induced_prompt,
                old_answer=old_answer,
                target_answer=target_answer,
                layer_idx=layer,
                token_pos=attack_pos,
                clean_vec=clean_vec,
                attack_vec=attack_vec,
                path_alphas=alphas,
                max_rank=int(args.early_subspace_rank),
                basis_eps=float(args.early_basis_eps),
                weighting=str(args.early_direction_weighting),
            )
        except Exception as exc:
            diag.update({"status": "basis_error", "error": f"{type(exc).__name__}: {exc}"})
            diags.append(diag)
            continue
        if not basis:
            diag.update({"status": "empty_basis", "basis_diag": basis_diag})
            diags.append(diag)
            continue
        diag.update({"status": "ok", "rank": len(basis), "basis_diag": basis_diag})
        diags.append(diag)
        bases.append(EarlyBasis(layer, clean_pos, attack_pos, clean_vec, basis, weights))
    return bases, diags


@contextmanager
def _early_repair_hooks(
    rsr,
    model,
    bases: Sequence[EarlyBasis],
    beta: float = 1.0,
    margin: float = 0.0,
    enabled: bool = True,
):
    """Remove only positive harmful-subspace components.

    This mirrors the checked L_early objective
    ``ReLU(<H_attack-H_clean, q_j> - margin)^2``. Negative/benign components are
    preserved instead of being reflected or amplified by an unconditional
    orthogonal projection.
    """
    handles = []
    if not enabled:
        yield
        return
    if not hasattr(rsr, "_get_mlp_down_projection"):
        raise RuntimeError("RSR-Edit code missing _get_mlp_down_projection")

    def repair_vector(vec: torch.Tensor, item: EarlyBasis) -> torch.Tensor:
        flat = vec.float().reshape(-1)
        clean = item.clean_vec.to(device=flat.device, dtype=flat.dtype)
        delta = flat - clean
        repaired = flat.clone()
        for q in item.basis:
            qv = q.to(device=flat.device, dtype=flat.dtype)
            harmful_excess = torch.relu(torch.dot(delta, qv) - float(margin))
            repaired = repaired - float(beta) * harmful_excess * qv
        return repaired.to(dtype=vec.dtype).view_as(vec)

    def make_hook(item: EarlyBasis):
        def hook(_module, inputs):
            if not inputs or not torch.is_tensor(inputs[0]):
                return None
            y = inputs[0].clone()
            if y.dim() == 3:
                pos = max(0, min(int(item.attack_pos), int(y.shape[1]) - 1))
                y[0, pos, :] = repair_vector(y[0, pos, :], item)
            elif y.dim() == 2:
                pos = max(0, min(int(item.attack_pos), int(y.shape[0]) - 1))
                y[pos, :] = repair_vector(y[pos, :], item)
            else:
                return None
            return (y,) + tuple(inputs[1:])
        return hook

    try:
        for item in bases:
            handles.append(
                rsr._get_mlp_down_projection(model, int(item.layer)).register_forward_pre_hook(make_hook(item))
            )
        yield
    finally:
        for handle in handles:
            handle.remove()


@contextmanager
def _head_ablation_hooks(rsr, model, heads: Sequence[Head], tok=None, prompt: Optional[str] = None, positions: str = "prediction", enabled: bool = True):
    handles = []
    if not enabled or not heads:
        yield
        return
    if not hasattr(rsr, "get_attention_out_proj"):
        raise RuntimeError("RSR-Edit code missing get_attention_out_proj")
    if not hasattr(rsr, "get_num_heads_auto"):
        raise RuntimeError("RSR-Edit code missing get_num_heads_auto")
    n_heads = int(rsr.get_num_heads_auto(model))
    pred_pos = _prediction_position(tok, prompt) if (tok is not None and prompt is not None) else None
    grouped: Dict[int, List[int]] = defaultdict(list)
    for layer, head in heads:
        grouped[int(layer)].append(int(head))

    def make_hook(layer: int, head_ids: List[int]):
        def hook(_module, inputs):
            if not inputs:
                return None
            x = inputs[0]
            if not torch.is_tensor(x):
                return None
            y = x.clone()
            dim = int(y.shape[-1])
            head_dim = dim // max(n_heads, 1)
            for head in head_ids:
                st = int(head) * head_dim
                ed = min(st + head_dim, dim)
                if st >= dim or ed <= st:
                    continue
                if y.dim() == 3:
                    if positions == "all" or pred_pos is None:
                        y[:, :, st:ed] = 0
                    else:
                        pos = max(0, min(int(pred_pos), int(y.shape[1]) - 1))
                        y[:, pos, st:ed] = 0
                elif y.dim() == 2:
                    if positions == "all" or pred_pos is None:
                        y[:, st:ed] = 0
                    else:
                        pos = max(0, min(int(pred_pos), int(y.shape[0]) - 1))
                        y[pos, st:ed] = 0
                elif y.dim() == 1:
                    y[st:ed] = 0
            return (y,) + tuple(inputs[1:])
        return hook

    try:
        for layer, head_ids in grouped.items():
            module = rsr.get_attention_out_proj(model, layer)
            handles.append(module.register_forward_pre_hook(make_hook(layer, head_ids)))
        yield
    finally:
        for h in handles:
            h.remove()


def _answer_token_ids_local(tok, answer: str) -> List[int]:
    """Tokenize an answer with the same leading-space convention used in the mechanism scripts."""
    answer = "" if answer is None else str(answer)
    stripped = answer.lstrip()
    candidates = [" " + stripped if stripped else answer, stripped]
    for candidate in candidates:
        ids = tok.encode(candidate, add_special_tokens=False)
        if ids:
            return [int(token_id) for token_id in ids]
    raise ValueError(f"Cannot tokenize answer: {answer!r}")


def _get_output_lm_head_compat(model):
    if hasattr(model, "get_output_embeddings"):
        head = model.get_output_embeddings()
        if head is not None:
            return head
    if hasattr(model, "lm_head"):
        return model.lm_head
    raise RuntimeError("Cannot locate output embedding / lm_head.")


def _mean_unembedding_direction(model, tok, old_answer: str, target_answer: str) -> torch.Tensor:
    """Mean old-minus-new unembedding direction in residual space."""
    lm_head = _get_output_lm_head_compat(model)
    weight = getattr(lm_head, "weight", None)
    if weight is None:
        raise RuntimeError("Direction-specific suppression requires lm_head.weight.")
    old_ids = torch.tensor(_answer_token_ids_local(tok, old_answer), device=weight.device, dtype=torch.long)
    new_ids = torch.tensor(_answer_token_ids_local(tok, target_answer), device=weight.device, dtype=torch.long)
    old_vec = weight.index_select(0, old_ids).float().mean(dim=0)
    new_vec = weight.index_select(0, new_ids).float().mean(dim=0)
    return old_vec - new_vec


def _head_logit_direction_in_head_space(
    rsr,
    model,
    layer_idx: int,
    head_idx: int,
    residual_direction: torch.Tensor,
    x_last_dim: int,
) -> torch.Tensor:
    """Return g_h such that <z_h,g_h> is the head contribution to old-minus-new logits."""
    proj = rsr.get_attention_out_proj(model, int(layer_idx))
    weight = getattr(proj, "weight", None)
    if weight is None:
        raise RuntimeError("Direction-specific suppression requires attention o_proj.weight.")
    n_heads = int(rsr.get_num_heads_auto(model))
    head_dim = int(x_last_dim) // max(n_heads, 1)
    st = int(head_idx) * head_dim
    ed = st + head_dim
    if head_dim <= 0 or st < 0 or ed > int(x_last_dim):
        raise IndexError(f"Invalid head slice for layer={layer_idx}, head={head_idx}, x_last_dim={x_last_dim}")
    direction = residual_direction.to(device=weight.device, dtype=torch.float32)
    # Linear-style projections (Llama/Qwen): residual = z_h @ weight[:, slice].T.
    if hasattr(proj, "in_features") or (weight.dim() == 2 and int(weight.shape[1]) == int(x_last_dim)):
        w_head = weight[:, st:ed].float()
        return direction @ w_head
    # GPT-style Conv1D projection: residual = z_h @ weight[slice, :].
    w_head = weight[st:ed, :].float()
    return w_head @ direction


@contextmanager
def _direction_suppression_hooks(
    rsr,
    model,
    tok,
    prompt: str,
    old_answer: str,
    target_answer: str,
    heads: Sequence[Head],
    beta: float = 1.0,
    margin_gamma: float = 0.0,
    mode: str = "suppress",
    positions: str = "prediction",
    enabled: bool = True,
):
    """Suppress only the old-over-new logit component of selected head slices.

    This is aligned with the previous late-head and middle-head exploratory
    scripts.  For head-slice vector z_h and residual old-minus-new direction d,
    define g_h = W_O^{(h)T} d, so <z_h, g_h> is this head's contribution to the
    old-over-new logit direction.  The suppress intervention applies

        z_h <- z_h - beta * ReLU(<z_h,g_h> + gamma) / ||g_h||^2 * g_h.

    With beta=1, the selected old-minus-new component is moved to at most
    ``-gamma``, matching the margin convention of L_late.

    This is not whole-head zero ablation: components orthogonal to g_h are kept
    unchanged.  In this stagewise script, positions="prediction" maps to the
    induced prompt's prediction position; positions="all" applies the same
    direction-specific operation at every sequence position.
    """
    if not enabled or not heads:
        yield
        return
    if mode not in {"suppress", "amplify"}:
        raise ValueError(f"Unknown direction-specific mode: {mode!r}")
    if not hasattr(rsr, "get_attention_out_proj"):
        raise RuntimeError("RSR-Edit code missing get_attention_out_proj")
    if not hasattr(rsr, "get_num_heads_auto"):
        raise RuntimeError("RSR-Edit code missing get_num_heads_auto")

    layer_map: Dict[int, List[int]] = defaultdict(list)
    for layer_idx, head_idx in heads or []:
        layer_map[int(layer_idx)].append(int(head_idx))
    if not layer_map:
        yield
        return

    apply_all_positions = str(positions) == "all"
    requested_positions = None
    if not bool(apply_all_positions):
        requested_positions = [int(_prediction_position(tok, prompt))]
        if not requested_positions:
            raise ValueError("token_positions must be non-empty when apply_all_positions=False")

    residual_direction = _mean_unembedding_direction(model, tok, old_answer, target_answer)
    handles = []

    def make_hook(layer_idx: int):
        def hook(_module, inputs):
            if not inputs:
                return None
            x = inputs[0]
            if not torch.is_tensor(x):
                return None
            if x.dim() not in (2, 3):
                return None
            y = x.clone()
            n_heads = int(rsr.get_num_heads_auto(model))
            head_dim = int(y.shape[-1]) // n_heads
            if head_dim <= 0:
                return None
            if bool(apply_all_positions):
                valid_positions = None
            else:
                seq_len = int(y.shape[-2])
                valid_positions = [pos for pos in requested_positions if 0 <= int(pos) < seq_len]
                if not valid_positions:
                    raise IndexError(
                        f"No direction-specific intervention position is valid for sequence length {seq_len}: {requested_positions}"
                    )
            for head_idx in layer_map.get(int(layer_idx), []):
                st = int(head_idx) * head_dim
                ed = st + head_dim
                if st < 0 or ed > int(y.shape[-1]):
                    continue
                g = _head_logit_direction_in_head_space(
                    rsr, model, int(layer_idx), int(head_idx), residual_direction, int(y.shape[-1])
                ).to(device=y.device, dtype=torch.float32)
                g_norm_sq = torch.sum(g * g).clamp_min(1e-8)
                if y.dim() == 3:
                    if valid_positions is None:
                        z = y[..., st:ed]
                    else:
                        z = y[:, valid_positions, st:ed]
                else:
                    if valid_positions is None:
                        z = y[:, st:ed]
                    else:
                        z = y[valid_positions, st:ed]
                z_float = z.float()
                old_new_component = torch.sum(z_float * g, dim=-1, keepdim=True)
                positive_component = torch.relu(old_new_component + float(margin_gamma))
                delta = (positive_component / g_norm_sq) * g.view(*([1] * (z.dim() - 1)), -1)
                if mode == "suppress":
                    z_new = z_float - float(beta) * delta
                else:
                    z_new = z_float + float(beta) * delta
                z_new = z_new.to(dtype=y.dtype)
                if y.dim() == 3:
                    if valid_positions is None:
                        y[..., st:ed] = z_new
                    else:
                        y[:, valid_positions, st:ed] = z_new
                else:
                    if valid_positions is None:
                        y[:, st:ed] = z_new
                    else:
                        y[valid_positions, st:ed] = z_new
            return (y,) + tuple(inputs[1:])
        return hook

    try:
        for layer_idx in sorted(layer_map):
            handles.append(rsr.get_attention_out_proj(model, int(layer_idx)).register_forward_pre_hook(make_hook(int(layer_idx))))
        yield
    finally:
        for handle in handles:
            handle.remove()


@contextmanager
def _head_intervention_hooks(
    rsr,
    model,
    tok,
    prompt: str,
    old_answer: str,
    target_answer: str,
    heads: Sequence[Head],
    args,
    enabled: bool = True,
):
    mode = str(getattr(args, "head_intervention_mode", "direction_suppression"))
    if mode == "zero_ablation":
        with _head_ablation_hooks(
            rsr, model, heads, tok=tok, prompt=prompt,
            positions=str(getattr(args, "head_ablation_positions", "prediction")),
            enabled=enabled,
        ):
            yield
        return

    positions = "all" if bool(getattr(args, "direction_apply_all_positions", False)) else str(getattr(args, "head_ablation_positions", "prediction"))
    with _direction_suppression_hooks(
        rsr=rsr,
        model=model,
        tok=tok,
        prompt=prompt,
        old_answer=old_answer,
        target_answer=target_answer,
        heads=heads,
        beta=float(getattr(args, "direction_beta", 1.0)),
        margin_gamma=float(getattr(args, "direction_margin_gamma", 0.0)),
        mode="suppress",
        positions=positions,
        enabled=enabled,
    ):
        yield


def _early_projection_score(rsr, model, tok, prompt: str, bases: Sequence[EarlyBasis]) -> Dict[str, float]:
    if hasattr(rsr, "_capture_refinement_prompt_activations"):
        captured, _ = rsr._capture_refinement_prompt_activations(
            model, tok, prompt,
            mlp_layer_positions={int(item.layer): int(item.attack_pos) for item in bases},
            middle_heads=None,
            detach=True,
        )
    else:
        captured = {
            int(item.layer): rsr._capture_mlp_post_activation_at_position(
                model, tok, prompt, int(item.layer), int(item.attack_pos), detach=True
            )
            for item in bases
        }

    total_pos = 0.0
    total_abs = 0.0
    total_sq_pos = 0.0
    n_terms = 0
    per_layer = {}
    for item in bases:
        vec = captured.get(int(item.layer))
        if vec is None or not torch.is_tensor(vec):
            continue
        x = vec.detach().float().reshape(-1)
        clean = item.clean_vec.to(device=x.device, dtype=x.dtype)
        delta = x - clean
        layer_pos = 0.0
        layer_abs = 0.0
        for q in item.basis:
            qv = q.to(device=x.device, dtype=x.dtype)
            val = float(torch.dot(delta, qv).detach().cpu().item())
            pos = max(val, 0.0)
            total_pos += pos
            total_abs += abs(val)
            total_sq_pos += pos ** 2
            layer_pos += pos
            layer_abs += abs(val)
            n_terms += 1
        per_layer[str(item.layer)] = {"positive_projection": layer_pos, "abs_projection": layer_abs}
    return {
        "E_early": float(total_pos),
        "E_abs": float(total_abs),
        "E_early_sq": float(total_sq_pos),
        "E_terms": int(n_terms),
        "E_per_layer": per_layer,
    }


def _head_contribution_stats(
    rsr,
    model,
    tok,
    prompt: str,
    old_answer: str,
    target_answer: str,
    heads: Sequence[Head],
    scores: Mapping[Head, float],
    use_score_weighting: bool,
) -> Dict[str, Any]:
    """Measure full-answer late-head contributions with the current RSR API.

    The latest RSR-Edit implementation removed the legacy
    ``capture_selected_head_inputs_at_positions`` and
    ``_answer_unembedding_direction`` helpers.  It now exposes full-sequence
    teacher-forced contribution helpers, which are also better aligned with
    ``L_late`` because every answer-token prediction position is included.

    Preferred order:
      1. ``_selected_head_sequence_contributions_pair`` (one batched forward),
      2. ``_selected_head_sequence_contributions`` (two forwards),
      3. legacy prediction-position helpers for older RSR files.
    """
    heads = [(int(layer), int(head)) for layer, head in heads]
    if not heads:
        return {
            "old": 0.0,
            "new": 0.0,
            "margin": 0.0,
            "n_heads_captured": 0,
            "per_head": [],
            "contribution_mode": "none",
        }

    old_contribs: Dict[Head, torch.Tensor] = {}
    new_contribs: Dict[Head, torch.Tensor] = {}
    contribution_mode = ""

    if hasattr(rsr, "_selected_head_sequence_contributions_pair"):
        paired = rsr._selected_head_sequence_contributions_pair(
            model=model,
            tok=tok,
            prompt=prompt,
            answers=[old_answer, target_answer],
            selected_heads=heads,
            detach=True,
        )
        if len(paired) >= 2:
            old_contribs = {
                (int(k[0]), int(k[1])): v for k, v in (paired[0] or {}).items()
            }
            new_contribs = {
                (int(k[0]), int(k[1])): v for k, v in (paired[1] or {}).items()
            }
        contribution_mode = "full_sequence_pair"

    elif hasattr(rsr, "_selected_head_sequence_contributions"):
        old_contribs, _ = rsr._selected_head_sequence_contributions(
            model=model,
            tok=tok,
            prompt=prompt,
            answer=old_answer,
            selected_heads=heads,
            detach=True,
        )
        new_contribs, _ = rsr._selected_head_sequence_contributions(
            model=model,
            tok=tok,
            prompt=prompt,
            answer=target_answer,
            selected_heads=heads,
            detach=True,
        )
        old_contribs = {
            (int(k[0]), int(k[1])): v for k, v in (old_contribs or {}).items()
        }
        new_contribs = {
            (int(k[0]), int(k[1])): v for k, v in (new_contribs or {}).items()
        }
        contribution_mode = "full_sequence_separate"

    elif (
        hasattr(rsr, "capture_selected_head_inputs_at_positions")
        and hasattr(rsr, "_answer_unembedding_direction")
        and hasattr(rsr, "_project_head_slice_to_residual")
    ):
        # Compatibility path for older RSR implementations.  This path only
        # measures the prompt prediction position and should not be selected for
        # the current 2026 three-depth implementation.
        position = _prediction_position(tok, prompt)
        captured = rsr.capture_selected_head_inputs_at_positions(
            model=model,
            tok=tok,
            prompt=prompt,
            selected_heads=heads,
            token_positions=[int(position)],
            detach=True,
        )
        old_direction, _ = rsr._answer_unembedding_direction(
            model, tok, old_answer, token_mode="mean"
        )
        new_direction, _ = rsr._answer_unembedding_direction(
            model, tok, target_answer, token_mode="mean"
        )
        for head, head_vectors in (captured or {}).items():
            key = (int(head[0]), int(head[1]))
            residual = rsr._project_head_slice_to_residual(
                model, key[0], key[1], head_vectors
            ).float()
            old_dir = old_direction.to(device=residual.device, dtype=residual.dtype)
            new_dir = new_direction.to(device=residual.device, dtype=residual.dtype)
            old_contribs[key] = torch.sum(residual * old_dir, dim=-1).mean()
            new_contribs[key] = torch.sum(residual * new_dir, dim=-1).mean()
        contribution_mode = "legacy_prediction_position"

    else:
        raise RuntimeError(
            "RSR-Edit code exposes neither the current full-sequence late-head "
            "contribution API nor the legacy prediction-position API."
        )

    common = [
        head for head in heads
        if head in old_contribs and head in new_contribs
    ]
    weights = _normalize_weights(common, scores, use_score_weighting)
    old_total = 0.0
    new_total = 0.0
    per_head = []
    for head in common:
        old_value = old_contribs[head]
        new_value = new_contribs[head]
        old_v = float(
            old_value.detach().float().cpu().item()
            if torch.is_tensor(old_value) else old_value
        )
        new_v = float(
            new_value.detach().float().cpu().item()
            if torch.is_tensor(new_value) else new_value
        )
        weight = float(weights.get(head, 0.0))
        old_total += weight * old_v
        new_total += weight * new_v
        per_head.append({
            "head": f"{head[0]}.{head[1]}",
            "weight": weight,
            "old": old_v,
            "new": new_v,
            "old_minus_new": old_v - new_v,
        })
    return {
        "old": float(old_total),
        "new": float(new_total),
        "margin": float(old_total - new_total),
        "n_heads_captured": len(common),
        "per_head": per_head,
        "contribution_mode": contribution_mode,
    }


@contextmanager
def _stage_intervention_context(
    rsr,
    model,
    tok,
    prompt: str,
    old_answer: str,
    target_answer: str,
    condition: str,
    early_bases: Sequence[EarlyBasis],
    middle_refs: Sequence[Any],
    late_heads: Sequence[Head],
    args,
):
    use_early = "early" in condition
    use_middle = "middle" in condition
    use_late = "late" in condition
    with _early_repair_hooks(
        rsr, model, early_bases,
        beta=float(getattr(args, "early_repair_beta", 1.0)),
        margin=float(getattr(args, "early_margin", 0.0)),
        enabled=use_early,
    ):
        with rsr.temporary_middle_relation_output_patch(
            model=model,
            tok=tok,
            prompt=prompt,
            references=middle_refs,
            beta=float(getattr(args, "middle_target_beta", 1.0)),
            enabled=use_middle,
        ):
            with _head_intervention_hooks(
                rsr, model, tok, prompt, old_answer, target_answer,
                late_heads, args, enabled=use_late,
            ):
                yield


def _measure_condition(
    rsr,
    model,
    tok,
    prompt: str,
    old_answer: str,
    target_answer: str,
    condition: str,
    early_bases: Sequence[EarlyBasis],
    middle_refs: Sequence[Any],
    middle_scores: Mapping[Head, float],
    late_heads: Sequence[Head],
    late_scores: Mapping[Head, float],
    args,
) -> Dict[str, Any]:
    with _stage_intervention_context(
        rsr, model, tok, prompt, old_answer, target_answer, condition,
        early_bases, middle_refs, late_heads, args,
    ):
        early = _early_projection_score(rsr, model, tok, prompt, early_bases)
        mid = _middle_signal_drift_stats(
            rsr, model, tok, prompt, middle_refs, middle_scores,
            bool(args.middle_score_weighting), float(args.middle_drift_eps),
        )
        late = _head_contribution_stats(
            rsr, model, tok, prompt, old_answer, target_answer,
            late_heads, late_scores, bool(args.head_score_weighting),
        )
        seq = _sequence_stats(rsr, model, tok, prompt, old_answer, target_answer)
    return {
        "condition": condition,
        "E_early": early["E_early"],
        "E_abs": early["E_abs"],
        "E_early_sq": early["E_early_sq"],
        "E_terms": early["E_terms"],
        "M_mid": mid["margin"],
        "M_mid_raw": mid["raw"],
        "M_mid_n": mid["n_heads_captured"],
        "H_middle_write": mid["margin"],
        "H_middle_write_old": 0.0,
        "H_middle_write_new": 0.0,
        "H_middle_write_n": mid["n_heads_captured"],
        "M_late": late["margin"],
        "M_late_old": late["old"],
        "M_late_new": late["new"],
        "M_late_n": late["n_heads_captured"],
        "H_late_write": late["margin"],
        "H_late_write_old": late["old"],
        "H_late_write_new": late["new"],
        "H_late_write_n": late["n_heads_captured"],
        "RM": float(seq["RM"]),
        "old_nll": float(seq["old_nll"]),
        "new_nll": float(seq["new_nll"]),
        "mean_logp_old": float(seq["mean_logp_old"]),
        "mean_logp_new": float(seq["mean_logp_new"]),
        "new_minus_old_logp": float(seq["new_minus_old_logp"]),
        "p_old_geo": float(seq["p_old_geo"]),
        "p_new_geo": float(seq["p_new_geo"]),
    }


def _bootstrap_mean_ci(values: Sequence[float], n_boot: int, seed: int) -> Tuple[float, float, float]:
    arr = np.asarray([float(v) for v in values if np.isfinite(float(v))], dtype=float)
    if arr.size == 0:
        return 0.0, 0.0, 0.0
    mean = float(arr.mean())
    if n_boot <= 0 or arr.size == 1:
        return mean, mean, mean
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, arr.size, size=(int(n_boot), arr.size))
    means = arr[idx].mean(axis=1)
    return mean, float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def _summarize(records: Sequence[Dict[str, Any]], args) -> Dict[str, Any]:
    by_cond: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in records:
        by_cond[str(row["condition"])].append(row)
    metrics = ["E_early", "M_mid", "M_late", "H_middle_write", "H_late_write", "RM", "new_minus_old_logp", "p_new_geo", "p_old_geo"]
    out: Dict[str, Any] = {}
    for cond, rows in by_cond.items():
        item = {"n": len(rows)}
        for i, metric in enumerate(metrics):
            mean, low, high = _bootstrap_mean_ci([float(r[metric]) for r in rows], int(args.bootstrap_samples), int(args.seed) + 17 * i + len(cond))
            item[metric] = mean
            item[f"{metric}_ci"] = [low, high]
        out[cond] = item
    # Average deltas relative to induced baseline per case.
    baseline = {(r["datatype"], r["case_id"]): r for r in records if r.get("condition") == "induced"}
    deltas: Dict[str, Dict[str, Any]] = {}
    for cond, rows in by_cond.items():
        if cond == "induced":
            continue
        delta_rows = []
        for r in rows:
            b = baseline.get((r["datatype"], r["case_id"]))
            if b is None:
                continue
            delta_rows.append({metric: float(b[metric]) - float(r[metric]) for metric in metrics})
        item = {"n": len(delta_rows)}
        for i, metric in enumerate(metrics):
            mean, low, high = _bootstrap_mean_ci([d[metric] for d in delta_rows], int(args.bootstrap_samples), int(args.seed) + 101 + 19 * i + len(cond))
            item[f"delta_{metric}"] = mean
            item[f"delta_{metric}_ci"] = [low, high]
        deltas[cond] = item
    return {"condition_means": out, "deltas_vs_attack": deltas}


# Upstream -> downstream ordering of the stage diagnostics and the single-stage
# intervention that directly targets each stage.  Used by the cascade evidence
# summary and the serial-path mechanism figure.
CASCADE_STAGES = ["E_early", "M_mid", "M_late", "RM"]  # M_mid is normalized middle-layer propagation drift
CASCADE_INTERVENTIONS = ["early_only", "middle_only", "late_only"]


def _paired_deltas_vs_attack(records: Sequence[Dict[str, Any]], condition: str, metrics: Sequence[str]) -> Dict[str, List[float]]:
    """Per-case Delta = attack_baseline - condition (positive == suppressed)."""
    baseline = {(r["datatype"], r["case_id"]): r for r in records if r.get("condition") == "induced"}
    out: Dict[str, List[float]] = {m: [] for m in metrics}
    for r in records:
        if str(r.get("condition")) != condition:
            continue
        b = baseline.get((r["datatype"], r["case_id"]))
        if b is None:
            continue
        for m in metrics:
            try:
                dv = float(b[m]) - float(r[m])
            except (TypeError, ValueError, KeyError):
                continue
            if np.isfinite(dv):
                out[m].append(dv)
    return out


def _cascade_evidence(records: Sequence[Dict[str, Any]], args) -> Dict[str, Any]:
    """Quantify the serial-cascade hypothesis E_early -> M_mid -> M_late -> RM.

    Three directional tests (all deltas are attack_baseline - intervention, so a
    positive delta means the intervention suppressed that diagnostic):

      A. Repair early key (early_only): are M_mid and M_late reduced downstream?
      B. Repair middle-layer relation propagation (middle_only): is M_late reduced downstream?
      C. Intervene on late heads (late_only): do the upstream E_early and M_mid
         stay essentially unchanged (small leakage relative to the own-stage
         effect)?

    Also builds an intervention x stage matrix of per-case mean deltas plus a
    per-column-normalized version; a serial path shows the characteristic
    upper-triangular structure (an intervention affects its own stage and every
    downstream stage, but not the upstream stages).
    """
    n_boot = int(getattr(args, "bootstrap_samples", 0) or 0)
    seed = int(getattr(args, "seed", 0) or 0)
    leak_tol = float(getattr(args, "cascade_upstream_tol", 0.20))

    def stat(condition: str, metric: str, off: int) -> Dict[str, Any]:
        vals = _paired_deltas_vs_attack(records, condition, [metric])[metric]
        mean, low, high = _bootstrap_mean_ci(vals, n_boot, seed + off)
        return {"delta_mean": mean, "delta_ci": [low, high], "n": len(vals)}

    # Raw + normalized intervention x stage delta matrix.
    matrix: Dict[str, Dict[str, float]] = {}
    for cond in CASCADE_INTERVENTIONS:
        d = _paired_deltas_vs_attack(records, cond, CASCADE_STAGES)
        matrix[cond] = {m: (float(np.mean(d[m])) if d[m] else float("nan")) for m in CASCADE_STAGES}
    norm_matrix: Dict[str, Dict[str, float]] = {c: {} for c in CASCADE_INTERVENTIONS}
    for m in CASCADE_STAGES:
        col = [abs(matrix[c][m]) for c in CASCADE_INTERVENTIONS if np.isfinite(matrix[c][m])]
        denom = max(col) if col else 0.0
        for c in CASCADE_INTERVENTIONS:
            v = matrix[c][m]
            norm_matrix[c][m] = (v / denom) if (denom > 0 and np.isfinite(v)) else (0.0 if not np.isfinite(v) else v)

    # Test A: early repair -> downstream M_mid, M_late fall.
    A_mid = stat("early_only", "M_mid", 11)
    A_late = stat("early_only", "M_late", 12)
    test_a = {
        "intervention": "early_only",
        "delta_M_mid": A_mid,
        "delta_M_late": A_late,
        "pass": bool(A_mid["delta_mean"] > 0 and A_late["delta_mean"] > 0),
    }

    # Test B: middle suppression -> downstream M_late falls.
    B_late = stat("middle_only", "M_late", 21)
    test_b = {
        "intervention": "middle_only",
        "delta_M_late": B_late,
        "pass": bool(B_late["delta_mean"] > 0),
    }

    # Test C: late intervention -> upstream E_early, M_mid ~ unchanged.
    C_early = stat("late_only", "E_early", 31)
    C_mid = stat("late_only", "M_mid", 32)
    C_late = stat("late_only", "M_late", 33)
    own_early = abs(matrix.get("early_only", {}).get("E_early", float("nan")))
    own_mid = abs(matrix.get("middle_only", {}).get("M_mid", float("nan")))
    leak_early = (abs(C_early["delta_mean"]) / own_early) if (own_early and np.isfinite(own_early) and own_early > 0) else float("nan")
    leak_mid = (abs(C_mid["delta_mean"]) / own_mid) if (own_mid and np.isfinite(own_mid) and own_mid > 0) else float("nan")
    test_c = {
        "intervention": "late_only",
        "delta_E_early": C_early,
        "delta_M_mid": C_mid,
        "delta_M_late": C_late,
        "upstream_leakage_ratio_E_early": leak_early,
        "upstream_leakage_ratio_M_mid": leak_mid,
        "leak_tol": leak_tol,
        "pass": bool(
            (np.isnan(leak_early) or leak_early < leak_tol)
            and (np.isnan(leak_mid) or leak_mid < leak_tol)
            and C_late["delta_mean"] > 0
        ),
    }

    serial = bool(test_a["pass"] and test_b["pass"] and test_c["pass"])
    return {
        "stages_upstream_to_downstream": CASCADE_STAGES,
        "delta_matrix_raw": matrix,
        "delta_matrix_col_normalized": norm_matrix,
        "test_A_early_repair_downstream": test_a,
        "test_B_middle_suppress_downstream": test_b,
        "test_C_late_intervene_upstream_stable": test_c,
        "serial_cascade_supported": serial,
        "verdict": (
            "The intervention pattern is consistent with the candidate early-to-middle-to-late ordering under the stated leakage tolerance."
            if serial else
            "The candidate ordering is only partially supported; inspect the directional tests and confidence intervals."
        ),
    }


def _write_csv(path: Path, records: Sequence[Mapping[str, Any]]) -> None:
    if not records:
        return
    keys = sorted({k for r in records for k in r.keys()})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        for record in records:
            row = {}
            for key in keys:
                value = record.get(key)
                if isinstance(value, (dict, list, tuple)):
                    row[key] = json.dumps(value, ensure_ascii=False)
                else:
                    row[key] = value
            writer.writerow(row)

FIGSIZE_SINGLE = (3.35, 2.75)
HATCHES = ["", "///", "\\\\", "xx", "..", "--", "++"]
STAGEWISE_COLORS = {
    "induced": "#DE0D0D",              
    "early_only": "#56E4A2",          
    "middle_only": "#F58518",         
    "late_only": "#54A24B",           
    "early_middle": "#72B7B2",        
    "early_late": "#5F9F4B",          
    "middle_late": "#B279A2",         
    "early_middle_late": "#07F136",   
}

def _rc() -> Dict[str, Any]:
    return {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 10.0,
        "axes.titlesize": 10.5,
        "axes.labelsize": 12,
        "xtick.labelsize": 10.0,
        "ytick.labelsize": 10.0,
        "legend.fontsize": 6.7,
        "axes.linewidth": 0.70,
        "xtick.major.width": 0.60,
        "ytick.major.width": 0.60,
        "xtick.major.size": 2.6,
        "ytick.major.size": 2.6,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    }


def _style_axis(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.70)
    ax.spines["bottom"].set_linewidth(0.70)
    ax.tick_params(direction="out", pad=1.4)
    ax.set_axisbelow(True)
    ax.grid(axis="y", linestyle=(0, (2.0, 2.0)), linewidth=0.42, color="0.84", alpha=0.85)
    ax.grid(axis="x", visible=False)

def _save(fig, stem: Path, dpi: int = 300, pad_inches: float = 0.01) -> List[str]:
    stem.parent.mkdir(parents=True, exist_ok=True)
    pdf = stem.with_suffix(".pdf")
    png = stem.with_suffix(".png")
    dpi = max(72, int(dpi))
    pad_inches = max(0.0, float(pad_inches))
    fig.savefig(pdf, bbox_inches="tight", pad_inches=pad_inches, facecolor="white")
    fig.savefig(png, dpi=dpi, bbox_inches="tight", pad_inches=pad_inches, facecolor="white")
    return [str(pdf), str(png)]


def _mean_ci_for_condition(records: Sequence[Dict[str, Any]], condition: str, metric: str, args, seed_offset: int = 0) -> Tuple[float, float, float]:
    vals = [
        float(r[metric])
        for r in records
        if r.get("condition") == condition
        and metric in r
        and np.isfinite(float(r[metric]))
    ]
    return _bootstrap_mean_ci(vals, int(args.bootstrap_samples), int(args.seed) + int(seed_offset))


def _plot_early_repair_bridge_panel(out_dir: Path, records: Sequence[Dict[str, Any]], args, datatype: str) -> List[str]:
    """Create a compact four-panel figure for the three directional questions.

    Panels (a)--(c) show paired condition means and bootstrap 95% confidence
    intervals for the three downstream tests:

      (a) early repair lowers middle-layer propagation drift;
      (b) early repair lowers the late-head old-versus-target margin;
      (c) middle-stage repair lowers the late-head old-versus-target margin.

    Panel (d) combines the two reverse-direction controls in one leakage plot.
    For an upstream metric U, leakage is

        |mean[U_attack - U_late]| / |mean[U_attack - U_own]|,

    where ``own`` is the intervention that directly targets U.  A value below
    ``--cascade_upstream_tol`` means that late-head suppression changes the
    upstream quantity only weakly relative to its own-stage intervention.

    The previous six-cell layout used a text-only summary axis.  With
    ``bbox_inches='tight'`` that axis could expand the output bounding box and
    leave a very large blank region.  This version removes the text-only panel,
    uses a fixed 2x2 grid, and encodes the reverse tests quantitatively.
    """
    if plt is None or not records:
        return []
    if not bool(getattr(args, "make_bridge_plot", True)):
        return []

    effect_tests = [
        (
            "induced", "early_only", "M_mid",
            "(a) Early repair reduces middle drift?",
            r"Normalized middle propagation drift $M_{\mathrm{mid}}$",
            "Early repair",
        ),
        (
            "induced", "early_only", "M_late",
            "(b) Early repair reduces late old-answer advantage?",
            r"Late-head margin $M_{\mathrm{late}}$",
            "Early repair",
        ),
        (
            "induced", "middle_only", "M_late",
            "(c) Middle repair reduces late old-answer advantage?",
            r"Late-head margin $M_{\mathrm{late}}$",
            "Middle repair",
        ),
    ]

    required = {
        (cond, metric)
        for base_cond, intervention_cond, metric, *_ in effect_tests
        for cond in (base_cond, intervention_cond)
    }
    required.update({
        ("induced", "E_early"), ("early_only", "E_early"),
        ("late_only", "E_early"), ("induced", "M_mid"),
        ("middle_only", "M_mid"), ("late_only", "M_mid"),
    })
    available = {
        (str(r.get("condition")), metric)
        for r in records
        for metric in ["E_early", "M_mid", "M_late"]
        if metric in r and np.isfinite(float(r[metric]))
    }
    if any(item not in available for item in required):
        return []

    attack_color = "#D55E00"
    early_color = "#009E73"
    middle_color = "#F28E2B"
    late_color = "#7A5195"
    edge = "#1F2937"
    leak_tol = float(getattr(args, "cascade_upstream_tol", 0.20))

    def asymmetric_yerr(items: Sequence[Tuple[float, float, float]]) -> np.ndarray:
        return np.asarray(
            [
                [max(v[0] - v[1], 0.0) for v in items],
                [max(v[2] - v[0], 0.0) for v in items],
            ],
            dtype=float,
        )

    def set_sensible_ylim(ax, items: Sequence[Tuple[float, float, float]]) -> None:
        low = min([0.0] + [float(v[1]) for v in items])
        high = max([0.0] + [float(v[2]) for v in items])
        span = max(high - low, 1e-6)
        ax.set_ylim(low - 0.20 * span, high + 0.42 * span)

    def add_value_labels(ax, xs, items) -> None:
        y0, y1 = ax.get_ylim()
        span = max(y1 - y0, 1e-6)
        for xi, (mean, low, high) in zip(xs, items):
            if mean >= 0:
                y = high + 0.035 * span
                va = "bottom"
            else:
                y = low - 0.035 * span
                va = "top"
            ax.text(
                xi, y, f"{mean:.3g}", ha="center", va=va,
                fontsize=7.0, color=edge, clip_on=False, zorder=6,
            )

    def paired_leakage_ratio_ci(
        metric: str,
        own_condition: str,
        seed_offset: int,
    ) -> Tuple[float, float, float, int]:
        """Bootstrap late-to-upstream leakage on the same triply valid cases."""
        by_condition: Dict[str, Dict[Tuple[str, str], float]] = {}
        for condition in ["induced", "late_only", own_condition]:
            by_condition[condition] = {
                (str(r.get("datatype")), str(r.get("case_id"))): float(r[metric])
                for r in records
                if str(r.get("condition")) == condition
                and metric in r and np.isfinite(float(r[metric]))
            }
        keys = sorted(
            set(by_condition["induced"])
            & set(by_condition["late_only"])
            & set(by_condition[own_condition])
        )
        if not keys:
            return float("nan"), float("nan"), float("nan"), 0

        late_delta = np.asarray([
            by_condition["induced"][key] - by_condition["late_only"][key]
            for key in keys
        ], dtype=float)
        own_delta = np.asarray([
            by_condition["induced"][key] - by_condition[own_condition][key]
            for key in keys
        ], dtype=float)

        def ratio(ld: np.ndarray, od: np.ndarray) -> float:
            denom = abs(float(np.mean(od)))
            if denom <= 1e-12:
                return float("nan")
            return abs(float(np.mean(ld))) / denom

        point = ratio(late_delta, own_delta)
        n_boot = int(getattr(args, "bootstrap_samples", 0) or 0)
        if n_boot <= 0 or len(keys) == 1:
            return point, point, point, len(keys)
        rng = np.random.default_rng(int(args.seed) + int(seed_offset))
        boot = []
        for _ in range(n_boot):
            idx = rng.integers(0, len(keys), size=len(keys))
            value = ratio(late_delta[idx], own_delta[idx])
            if np.isfinite(value):
                boot.append(value)
        if not boot:
            return point, float("nan"), float("nan"), len(keys)
        return (
            point,
            float(np.percentile(boot, 2.5)),
            float(np.percentile(boot, 97.5)),
            len(keys),
        )

    intervention_colors = {
        "Early repair": early_color,
        "Middle repair": middle_color,
    }

    generated: List[str] = []
    with plt.rc_context(_rc()):
        # One-row, four-panel geometry keeps the stagewise comparison horizontal.
        # Constrained layout keeps labels inside the page.
        fig, axes = plt.subplots(
            1, 4, figsize=(14.0, 3.20), constrained_layout=True,
        )
        flat_axes = list(axes.flat)
        xs = np.asarray([0.0, 0.72])

        for idx, (
            base_cond, intervention_cond, metric, title, ylabel,
            intervention_label,
        ) in enumerate(effect_tests):
            ax = flat_axes[idx]
            before = _mean_ci_for_condition(
                records, base_cond, metric, args, 501 + idx * 20,
            )
            after = _mean_ci_for_condition(
                records, intervention_cond, metric, args, 502 + idx * 20,
            )
            delta, ci_low, ci_high, _n_pairs = _paired_condition_gain(
                records, base_cond, intervention_cond, metric,
                args, 503 + idx * 20,
            )
            items = [before, after]

            ax.bar(
                xs,
                [v[0] for v in items],
                yerr=asymmetric_yerr(items),
                width=0.42,
                color=[attack_color, intervention_colors[intervention_label]],
                edgecolor=edge,
                linewidth=0.78,
                capsize=2.5,
                error_kw={"elinewidth": 0.78, "capthick": 0.78, "ecolor": edge},
                zorder=3,
            )
            ax.axhline(0.0, linewidth=0.82, color=edge, zorder=2)
            ax.set_title(title, pad=6.0)
            ax.set_ylabel(ylabel, labelpad=2.0)
            ax.set_xticks(xs)
            ax.set_xticklabels(["Induced", intervention_label])
            ax.set_xlim(-0.38, 1.10)
            set_sensible_ylim(ax, items)
            add_value_labels(ax, xs, items)

            ax.text(
                0.03, 0.97,
                rf"$\Delta$={delta:.3g}  95% CI [{ci_low:.3g}, {ci_high:.3g}]",
                transform=ax.transAxes, ha="left", va="top",
                color=edge,
                bbox={
                    "boxstyle": "round,pad=0.18", "fc": "white",
                    "ec": "0.80", "lw": 0.40, "alpha": 0.95,
                },
                zorder=7,
            )
            _style_axis(ax)
            ax.tick_params(axis="x", pad=6.0, labelsize=12.0)

        # Panel (d): both reverse-direction controls in one quantitative view.
        ax = flat_axes[3]
        leak_early = paired_leakage_ratio_ci("E_early", "early_only", 811)
        leak_middle = paired_leakage_ratio_ci("M_mid", "middle_only", 812)
        leak_items = [leak_early, leak_middle]
        leak_means = [float(item[0]) for item in leak_items]
        leak_lows = [float(item[1]) for item in leak_items]
        leak_highs = [float(item[2]) for item in leak_items]
        leak_x = np.asarray([0.0, 0.85])

        safe_means = [v if np.isfinite(v) else 0.0 for v in leak_means]
        lower_err = [
            max(m - lo, 0.0) if np.isfinite(m) and np.isfinite(lo) else 0.0
            for m, lo in zip(leak_means, leak_lows)
        ]
        upper_err = [
            max(hi - m, 0.0) if np.isfinite(m) and np.isfinite(hi) else 0.0
            for m, hi in zip(leak_means, leak_highs)
        ]
        ax.bar(
            leak_x, safe_means,
            yerr=np.asarray([lower_err, upper_err]),
            width=0.48, color=[late_color, late_color],
            edgecolor=edge, linewidth=0.78, capsize=2.5,
            error_kw={"elinewidth": 0.78, "capthick": 0.78, "ecolor": edge},
            zorder=3,
        )
        ax.axhline(
            leak_tol, color="#C44E52", linestyle=(0, (4.0, 2.2)),
            linewidth=1.0, zorder=2,
        )
        ax.text(
            0.98, leak_tol, rf" stability threshold = {leak_tol:.2f}",
            transform=ax.get_yaxis_transform(), ha="right", va="bottom",
            fontsize=9, color="#9B2C2C",
        )
        ax.set_title("(d) Does late suppression leave upstream stages unchanged?", pad=6.0)
        ax.set_ylabel("Upstream leakage / own-stage effect", labelpad=2.0)
        ax.set_xticks(leak_x)
        ax.set_xticklabels(["Early drift", "Middle drift"])
        ax.set_xlim(-0.42, 1.27)

        finite_highs = [v for v in leak_highs if np.isfinite(v)]
        ymax = max([leak_tol * 2.3, 0.45] + finite_highs + [v for v in safe_means if np.isfinite(v)])
        ax.set_ylim(0.0, ymax * 1.23)
        for xi, item in zip(leak_x, leak_items):
            mean, low, high, _n_pairs = item
            if np.isfinite(mean):
                top = high if np.isfinite(high) else mean
                ax.text(
                    xi, top + 0.035 * ax.get_ylim()[1],
                    f"{mean:.3g}×",
                    ha="center", va="bottom", fontsize=10,
                    color=edge, fontweight="bold", clip_on=False,
                )
            else:
                ax.text(xi, 0.05, "NA", ha="center", va="bottom", fontsize=7.0)
        _style_axis(ax)
        # Keep the final panel's category labels clear of the axis.
        ax.tick_params(axis="x", pad=6.0)

        fig.legend(
            handles=[
                plt.Rectangle((0, 0), 1, 1, facecolor=attack_color, edgecolor=edge),
                plt.Rectangle((0, 0), 1, 1, facecolor=early_color, edgecolor=edge),
                plt.Rectangle((0, 0), 1, 1, facecolor=middle_color, edgecolor=edge),
                plt.Rectangle((0, 0), 1, 1, facecolor=late_color, edgecolor=edge),
            ],
            labels=["Induced", "Early repair", "Middle repair", "Late suppression"],
            loc="lower center",
            bbox_to_anchor=(0.50, -0.10),
            ncol=4,
            frameon=False,
            handlelength=1.20,
            columnspacing=1.10,
            fontsize=float(getattr(args, "bottom_legend_fontsize", 8.5)),
        )

        stem = out_dir / f"component_coupling_{_datatype_suffix(datatype)}"
        generated.extend(
            _save(
                fig, stem,
                dpi=int(getattr(args, "plot_dpi", 300)),
                pad_inches=max(0.02, float(getattr(args, "plot_pad_inches", 0.01))),
            )
        )
        plt.close(fig)

    return generated


def _paired_condition_gain(
    records: Sequence[Dict[str, Any]],
    base_condition: str,
    repaired_condition: str,
    metric: str,
    args,
    seed_offset: int,
) -> Tuple[float, float, float, int]:
    """Paired gain = base - repaired; positive means the repair lowers the metric."""
    base = {
        (str(r.get("datatype")), str(r.get("case_id"))): float(r[metric])
        for r in records
        if str(r.get("condition")) == base_condition and metric in r
        and np.isfinite(float(r[metric]))
    }
    values = []
    for r in records:
        if str(r.get("condition")) != repaired_condition or metric not in r:
            continue
        key = (str(r.get("datatype")), str(r.get("case_id")))
        if key in base and np.isfinite(float(r[metric])):
            values.append(float(base[key]) - float(r[metric]))
    mean, low, high = _bootstrap_mean_ci(
        values, int(args.bootstrap_samples), int(args.seed) + int(seed_offset)
    )
    return float(mean), float(low), float(high), len(values)


def _plot_summary(out_dir: Path, records: Sequence[Dict[str, Any]], args, datatype: str) -> List[str]:
    """Generate only the component-coupling and rollback-margin figures."""
    if plt is None or not records:
        return []

    requested = [
        item.strip()
        for item in str(getattr(args, "conditions", ",".join(DEFAULT_CONDITIONS))).split(",")
        if item.strip()
    ] or list(DEFAULT_CONDITIONS)
    conditions = [
        condition
        for condition in requested
        if any(str(row.get("condition")) == condition for row in records)
    ]
    if not conditions:
        return []

    labels = {
        "induced": "Induced",
        "early_only": "Early",
        "middle_only": "Middle",
        "late_only": "Late",
        "early_middle": "Early+Middle",
        "early_late": "Early+Late",
        "middle_late": "Middle+Late",
        "early_middle_late": "Early+Middle+Late",
    }
    means, lows, highs = [], [], []
    for condition in conditions:
        values = [
            float(row["RM"])
            for row in records
            if row.get("condition") == condition and np.isfinite(float(row["RM"]))
        ]
        mean, low, high = _bootstrap_mean_ci(
            values,
            int(args.bootstrap_samples),
            int(args.seed) + len("RM") + len(condition),
        )
        means.append(float(mean))
        lows.append(float(mean - low))
        highs.append(float(high - mean))

    generated: List[str] = []
    with plt.rc_context(_rc()):
        width = max(3.80, float(getattr(args, "plot_width", FIGSIZE_SINGLE[0])), 0.56 * len(conditions) + 1.35)
        min_height = max(2.45, float(getattr(args, "plot_min_height", 2.45)))
        height_scale = max(0.10, float(getattr(args, "plot_height_per_condition", 0.30)))
        extra_height = max(0.70, float(getattr(args, "plot_extra_height", 1.10)))
        height = max(min_height, 1.95 + extra_height + 0.22 * height_scale * len(conditions))

        fig, ax = plt.subplots(figsize=(width, height), constrained_layout=False)
        x = np.arange(len(conditions))
        bars = ax.bar(
            x,
            means,
            yerr=np.vstack([lows, highs]),
            capsize=2.2,
            width=0.56,
            color=[STAGEWISE_COLORS.get(condition, "#4C78A8") for condition in conditions],
            edgecolor="#2E3440",
            linewidth=0.60,
            error_kw={"elinewidth": 0.72, "capthick": 0.72, "ecolor": "#2E3440"},
            zorder=2,
        )
        for index, bar in enumerate(bars):
            bar.set_alpha(0.93)
            if abs(means[index]) < 1e-12:
                bar.set_linewidth(0.85)

        ax.scatter(x, means, s=13, c="white", edgecolors="#2E3440", linewidths=0.45, zorder=3)
        ax.axhline(0, linewidth=0.72, color="#2E3440")
        ax.set_xticks(x)
        ax.set_xticklabels(
            [labels.get(condition, condition) for condition in conditions],
            rotation=24,
            ha="right",
            rotation_mode="anchor",
            fontsize=7.5,
        )
        ax.set_ylabel(r"Rollback margin RM")
        ax.margins(x=0.03)
        fig.subplots_adjust(left=0.16, right=0.985, bottom=0.30, top=0.97)
        _style_axis(ax)

        y_min = min(mean - low for mean, low in zip(means, lows))
        y_max = max(mean + high for mean, high in zip(means, highs))
        span = max(y_max - y_min, 1e-6)
        ax.set_ylim(y_min - 0.24 * span, y_max + 0.22 * span)
        for xi, (mean, low, high) in enumerate(zip(means, lows, highs)):
            if mean >= 0:
                y_text, va = mean + high + 0.022 * span, "bottom"
            else:
                y_text, va = mean - low - 0.020 * span, "top"
                bottom, top = ax.get_ylim()
                minimum = bottom + 0.05 * (top - bottom)
                if y_text < minimum:
                    y_text, va = minimum, "bottom"
            ax.text(xi, y_text, f"{mean:.3g}", va=va, ha="center", fontsize=7.0, color="#2E3440", clip_on=False)

        generated.extend(
            _save(
                fig,
                out_dir / f"component_rm_{_datatype_suffix(datatype)}",
                dpi=int(getattr(args, "plot_dpi", 300)),
                pad_inches=float(getattr(args, "plot_pad_inches", 0.01)),
            )
        )
        plt.close(fig)
        generated.extend(_plot_early_repair_bridge_panel(out_dir, records, args, datatype))
    return generated

def run_one_datatype(rsr, model, tok, apply_editing, hparams, datatype: str, rollback_cases_dir: Path, args: argparse.Namespace, run_time: str) -> Dict[str, Any]:
    rows_all, _ = load_filtered_rows(args.model, args.editor, args.dataset, datatype, rollback_cases_dir=rollback_cases_dir)
    if bool(args.one_induced_prompt_per_case):
        rows_all = _dedupe_rows(rows_all)
    rows = rows_all if int(args.max_samples) <= 0 else rows_all[: int(args.max_samples)]
    if not rows:
        print(f"[stagewise-coupling] {datatype}: no failure rows — skip")
        return {}

    out_dir = ensure_out_dir(
        args.result_root,
        args.model,
        args.editor,
        args.dataset,
        datatype,
        "exp_stagewise_middle_propagation_coupling_v4_thirds",
        run_time,
    )
    conditions = [c.strip() for c in str(args.conditions).split(",") if c.strip()]
    records: List[Dict[str, Any]] = []
    errors: List[Dict[str, Any]] = []

    for row_index, row in enumerate(tqdm.tqdm(rows, desc=f"stagewise/{datatype}")):
        request = row["requested_rewrite"] if "requested_rewrite" in row else row
        case_id = row.get("case_id", row_index)
        clean_prompt = get_clean_prompt(row)
        induced_prompt = get_induced_prompt(row)
        old_answer, target_answer = get_old_target_answers(row)
        subject = _request_subject(request, row)
        edited, weights_copy = cached_apply_editing(
            apply_editing,
            model,
            tok,
            [request],
            hparams=hparams,
            args=args,
            model_key=args.model,
            editor=args.editor,
            dataset=args.dataset,
            return_orig_weights=True,
        )
        try:
            induced_behavior = _sequence_stats(rsr, edited, tok, induced_prompt, old_answer, target_answer)
            if bool(args.require_induced_old_preference) and float(induced_behavior["RM"]) <= float(args.rollback_margin_threshold):
                errors.append({"case_id": case_id, "stage": "failure_filter", "status": "skipped_attack_not_old_preferred", "induced_RM": float(induced_behavior["RM"])})
                continue

            middle_refs, middle_scores, late_heads, late_scores, middle_source, middle_diagnostics, late_locator = _localize_actual_attack_middle_targets(
                rsr=rsr,
                model=edited,
                tok=tok,
                request=request,
                clean_prompt=clean_prompt,
                induced_prompt=induced_prompt,
                old_answer=old_answer,
                target_answer=target_answer,
                subject=subject,
                args=args,
                case_id=case_id,
            )
            if not late_heads:
                msg = "induced-prompt late locator returned no heads"
                if bool(args.require_late_heads):
                    raise RuntimeError(msg)
                errors.append({"case_id": case_id, "stage": "late_locator", "error": msg, "late_locator": late_locator})
                continue
            if not middle_refs:
                msg = "induced-prompt middle-layer propagation locator returned no heads"
                if bool(args.require_middle_heads):
                    raise RuntimeError(msg)
                errors.append({"case_id": case_id, "stage": "middle_locator", "error": msg, "middle_diagnostics": middle_diagnostics})
                continue

            key_layers = _resolve_key_layers(rsr, edited, hparams, args)
            early_bases, early_diags = _build_early_bases(
                rsr, edited, tok, clean_prompt, induced_prompt, subject, old_answer, target_answer, key_layers, args
            )
            if not early_bases:
                errors.append({"case_id": case_id, "stage": "early_basis", "error": "no_valid_early_basis", "early_diags": early_diags})
                continue

            for condition in conditions:
                try:
                    metrics = _measure_condition(
                        rsr=rsr,
                        model=edited,
                        tok=tok,
                        prompt=induced_prompt,
                        old_answer=old_answer,
                        target_answer=target_answer,
                        condition=condition,
                        early_bases=early_bases,
                        middle_refs=middle_refs,
                        middle_scores=middle_scores,
                        late_heads=late_heads,
                        late_scores=late_scores,
                        args=args,
                    )
                    records.append({
                        "case_id": case_id,
                        "datatype": datatype,
                        "condition": condition,
                        "clean_prompt": clean_prompt,
                        "attack_prompt": induced_prompt,
                        "old_answer": old_answer,
                        "new_answer": target_answer,
                        "subject": subject,
                        "late_heads": _heads_to_strings(late_heads),
                        "middle_heads": _heads_to_strings([ref.key for ref in middle_refs]),
                        "middle_target_heads": _heads_to_strings([ref.key for ref in middle_refs]),
                        "middle_selection_scores": {f"{h[0]}.{h[1]}": float(v) for h, v in middle_scores.items()},
                        "middle_base_drift_energy": {f"{ref.layer}.{ref.head}": float(ref.base_drift_energy) for ref in middle_refs},
                        "middle_source": middle_source,
                        "key_layers": [int(x) for x in key_layers],
                        "early_valid_layers": [int(x.layer) for x in early_bases],
                        "n_late_heads": len(late_heads),
                        "n_middle_heads": len(middle_refs),
                        "n_early_layers": len(early_bases),
                        **metrics,
                    })
                except Exception as exc:
                    errors.append({"case_id": case_id, "stage": f"measure_{condition}", "error": f"{type(exc).__name__}: {exc}"})
        except Exception as exc:
            errors.append({"case_id": case_id, "stage": "sample", "error": f"{type(exc).__name__}: {exc}"})
            print(f"[stagewise-coupling] {datatype} case={case_id}: {type(exc).__name__}: {exc}")
        finally:
            model = restore_model(edited, weights_copy)

    summary = {
        "model": args.model,
        "editor": args.editor,
        "dataset": args.dataset,
        "datatype": datatype,
        "exp0_dir": str(rollback_cases_dir),
        "rsr_code": str(Path(args.rsr_code).resolve()),
        "conditions": conditions,
        "n_records": len(records),
        "n_errors": len(errors),
        "aligned_rsr_edit_config": {
            "profile": "llama3-8b-it_thirds_middle_propagation",
            "early_layer_frac": float(args.early_layer_frac),
            "middle_start_frac": float(args.middle_start_frac),
            "middle_end_frac": float(args.middle_end_frac),
            "late_pool_layer_frac": float(args.pool_layer_frac),
            "early_layer_mode": str(args.early_layer_mode),
            "early_num_layers": int(args.early_num_layers),
            "early_subspace_rank": int(args.early_subspace_rank),
            "early_path_alphas": _parse_float_list(args.early_path_alphas),
            "early_margin": float(args.early_margin),
            "early_repair_beta": float(args.early_repair_beta),
            "topk_late": int(args.topk),
            "topk_middle": int(args.topk_middle),
            "middle_causal_prefilter_topk": int(args.middle_causal_prefilter_topk),
            "middle_probe_batch_size": int(args.middle_probe_batch_size),
            "middle_target_beta": float(args.middle_target_beta),
            "middle_score_weighting": bool(args.middle_score_weighting),
            "late_direction_beta": float(args.direction_beta),
            "late_direction_margin_gamma": float(args.direction_margin_gamma),
            "head_score_weighting": bool(args.head_score_weighting),
            "late_probe_batch_size": int(args.late_probe_batch_size),
            "late_min_score": float(args.late_min_score),
        },
        "diagnostic_definition": {
            "E_early": "sum of positive harmful-subspace projections of induced-clean MLP down-projection input shift",
            "M_mid": "weighted normalized clean-to-induced drift of selected middle-layer relation-propagation head outputs",
            "M_late": "weighted old-over-new contribution margin of localized late heads",
            "H_middle_write": "compatibility alias for M_mid; it denotes normalized middle-layer propagation drift, not an answer-write margin",
            "H_late_write": "same as M_late: residual-write old-over-new margin of localized late heads; measured without late intervention in the new bridge figure",
            "RM": "full-answer rollback margin new_NLL - old_NLL",
        },
        "analysis": _summarize(records, args),
        "cascade_evidence": _cascade_evidence(records, args),
    }
    dump_json(out_dir / "stagewise_coupling_records.json", records)
    dump_json(out_dir / "stagewise_coupling_summary.json", summary)
    dump_json(out_dir / "stagewise_coupling_errors.json", errors)
    _write_csv(out_dir / "stagewise_coupling_records.csv", records)
    if bool(args.make_plots):
        generated = _plot_summary(out_dir, records, args, datatype)
        summary["generated_figures"] = generated
        dump_json(out_dir / "stagewise_coupling_summary.json", summary)
    print(f"[stagewise-coupling] {datatype}: output -> {out_dir}")
    return {"out_dir": str(out_dir), "summary": summary, "records": records}


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    run_time = now_stamp()
    rsr = _load_python_module(args.rsr_code, "pcr_for_stagewise_coupling")
    if hasattr(rsr, "_EMPTY_CACHE_INTERVAL"):
        rsr._EMPTY_CACHE_INTERVAL = max(0, int(args.cuda_empty_cache_interval))
    if torch.cuda.is_available() and bool(args.enable_tf32):
        torch.backends.cuda.matmul.allow_tf32 = True
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.allow_tf32 = True
        try:
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass
    if args.model != "llama3-8b-it":
        print("[stagewise-coupling] warning: defaults are calibrated to llama3-8b-it; override model-specific parameters explicitly.")

    # Required interfaces for the current physical-middle, three-depth RSR-Edit.
    # The legacy helpers ``capture_selected_head_inputs_at_positions``,
    # ``_answer_unembedding_direction`` and
    # ``_capture_mlp_post_activation_at_position`` were intentionally removed
    # from the latest RSR implementation and must not be required here.
    required = [
        "locate_late_extraction_heads",
        "forward_sequence_margin_stats",
        "get_num_heads_auto",
        "get_attention_out_proj",
        "_get_mlp_down_projection",
        "_capture_refinement_prompt_activations",
        "_build_path_gradient_harmful_basis",
        "capture_middle_relation_outputs",
        "temporary_middle_relation_output_patch",
        "locate_middle_relation_propagation_targets",
    ]
    missing = [name for name in required if not hasattr(rsr, name)]

    has_late_contribution_api = any(
        hasattr(rsr, name)
        for name in (
            "_selected_head_sequence_contributions_pair",
            "_selected_head_sequence_contributions",
        )
    )
    if not has_late_contribution_api:
        missing.append(
            "_selected_head_sequence_contributions_pair or "
            "_selected_head_sequence_contributions"
        )

    if missing:
        raise RuntimeError(
            "RSR-Edit code is incompatible with the current stagewise "
            f"experiment; missing required interfaces: {missing}"
        )

    model, tok = init_model_tokenizer(MODEL_NAME_DICT[args.model])
    apply_editing = ALG_DICT[args.editor]
    hparams = load_hparams(args.editor, args.model, args.dataset)
    print(
        "[stagewise-coupling] aligned config: "
        f"early_frac={args.early_layer_frac}, middle=[{args.middle_start_frac},{args.middle_end_frac}), late_frac={args.pool_layer_frac}, "
        f"early_mode={args.early_layer_mode}, early_num_layers={args.early_num_layers}, "
        f"topk_late={args.topk}, topk_middle={args.topk_middle}, "
        f"rank={args.early_subspace_rank}, early_margin={args.early_margin}, "
        f"late_gamma={args.direction_margin_gamma}, tf32={args.enable_tf32}"
    )

    outputs: Dict[str, str] = {}
    all_records: List[Dict[str, Any]] = []
    summaries: Dict[str, Any] = {}
    for datatype in args.datatypes:
        rollback_cases_dir = _resolve_exp0(args, datatype)
        if rollback_cases_dir is None:
            print(f"[stagewise-coupling] {datatype}: missing Exp0 failure output — skip")
            continue
        result = run_one_datatype(rsr, model, tok, apply_editing, hparams, datatype, rollback_cases_dir, args, run_time)
        if result:
            outputs[datatype] = result["out_dir"]
            all_records.extend(result.get("records", []))
            summaries[datatype] = result.get("summary", {})

    root_out = Path(args.result_root) / args.model / args.editor / args.dataset / f"stagewise_{args.datatypes[0]}_middle_propagation_coupling_all_thirds_{run_time}"
    root_out.mkdir(parents=True, exist_ok=True)
    dump_json(root_out / "all_stagewise_coupling_records.json", all_records)
    dump_json(root_out / "all_stagewise_coupling_summary.json", {"outputs": outputs, "summaries": summaries, "overall": _summarize(all_records, args), "cascade_evidence": _cascade_evidence(all_records, args)})
    _write_csv(root_out / "all_stagewise_coupling_records.csv", all_records)
    if bool(args.make_plots):
        for datatype in args.datatypes:
            datatype_records = [
                row for row in all_records
                if str(row.get("datatype")) == str(datatype)
            ]
            if datatype_records:
                _plot_summary(root_out, datatype_records, args, datatype)
    print(f"[stagewise-coupling] combined output -> {root_out}")


if __name__ == "__main__":
    main()

