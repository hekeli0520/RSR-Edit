"""Experiment 2 — Physical middle-layer relation propagation and downstream rollback.

The experiment uses non-overlapping depth thirds:
  early  : [0, 1/3)
  middle : [1/3, 2/3)
  late   : [2/3, 1)

For each edited rollback case, it:
  1. localizes physical middle-layer propagation heads using drift × causal gain;
  2. constructs layer-matched random middle-head controls;
  3. repairs selected or random middle-head outputs toward clean references;
  4. applies an away-from-clean intervention as an opposite-direction control;
  5. measures downstream late extraction, old-answer probability, and rollback;
  6. writes figures that use empirical downstream effects rather than quantities
     fixed by the normalization or intervention definition.

The induced-normalized middle drift is retained as an intervention-fidelity
diagnostic. It is not used for selected-vs-random specificity or correlation,
because it equals one on the same induced activation used to define each
reference, equals zero on its clean reference, and becomes four under a beta=-1
opposite patch.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import sys
from collections import Counter, defaultdict
from contextlib import nullcontext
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

try:
    from scipy.stats import spearmanr, wilcoxon
except Exception:  # pragma: no cover
    spearmanr = None
    wilcoxon = None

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
CONDITION_ORDER = ["selected", "random", "opposite", "no_update"]


def _probe_name(probe: str) -> str:
    return probe[:-7] if probe.endswith("_attack") else probe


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
    p = argparse.ArgumentParser(
        description="Middle-stage propagation drift and intervention analysis for RSR-Edit."
    )
    p.add_argument("--rsr_code", default="rsr_edit/rsr_edit.py")
    p.add_argument("--model", default="llama3-8b-it")
    p.add_argument("--editor", default="memit", choices=["rome", "memit"])
    p.add_argument("--dataset", default="counterfact", choices=["counterfact", "zsre"])
    p.add_argument("--datatypes", nargs="+", default=DEFAULT_DATATYPES)
    p.add_argument("--rollback_cases_root", default="")
    p.add_argument("--result_root", default="./complete_results/rsr_edit/mechanistic_analysis")
    p.add_argument("--max_samples", type=int, default=50)
    p.add_argument("--one_induced_prompt_per_case", type=str2bool, nargs="?", const=True, default=True)
    p.add_argument("--seed", type=int, default=42)

    p.add_argument("--early_layer_frac", type=float, default=1.0 / 3.0)
    p.add_argument("--middle_start_frac", type=float, default=1.0 / 3.0)
    p.add_argument("--middle_end_frac", type=float, default=2.0 / 3.0)
    p.add_argument("--pool_layer_frac", type=float, default=1.0 / 3.0)

    p.add_argument("--topk_middle", type=int, default=30)
    p.add_argument("--middle_score_mode", choices=["drift_x_causal"], default="drift_x_causal")
    p.add_argument("--middle_target_beta", type=float, default=1.0)
    p.add_argument("--middle_drift_eps", type=float, default=1e-8)
    p.add_argument("--middle_require_positive", type=str2bool, nargs="?", const=True, default=True)
    p.add_argument("--middle_min_score", type=float, default=0.0)
    p.add_argument("--require_middle_heads", type=str2bool, nargs="?", const=True, default=True)
    p.add_argument("--middle_score_weighting", type=str2bool, nargs="?", const=True, default=True)
    p.add_argument("--middle_causal_prefilter_topk", type=int, default=64)
    p.add_argument("--middle_probe_batch_size", type=int, default=8)

    p.add_argument("--topk", type=int, default=40)
    p.add_argument("--late_probe_batch_size", type=int, default=8)
    p.add_argument("--late_use_metric_thresholds", type=str2bool, nargs="?", const=True, default=True)
    p.add_argument("--late_min_ablation_gain", type=float, default=0.0)
    p.add_argument("--late_min_score", type=float, default=0.7)
    p.add_argument("--require_late_heads", type=str2bool, nargs="?", const=True, default=True)
    p.add_argument("--head_score_weighting", type=str2bool, nargs="?", const=True, default=True)

    p.add_argument("--require_induced_old_preference", type=str2bool, nargs="?", const=True, default=True)
    p.add_argument("--rollback_margin_threshold", type=float, default=0.0)
    p.add_argument("--random_repeats", type=int, default=3)
    p.add_argument("--run_intervention", type=str2bool, nargs="?", const=True, default=True)
    p.add_argument("--controls", default="selected,random,opposite,no_update")
    p.add_argument("--max_intervention_cases", type=int, default=20)
    p.add_argument("--bootstrap_samples", type=int, default=3000)
    p.add_argument("--enable_tf32", type=str2bool, nargs="?", const=True, default=True)
    p.add_argument("--cuda_empty_cache_interval", type=int, default=0)

    p.add_argument("--make_plots", type=str2bool, nargs="?", const=True, default=True)
    p.add_argument("--plot_dpi", type=int, default=600)
    p.add_argument("--paper_a_width", type=float, default=3.55)
    p.add_argument("--paper_a_height", type=float, default=2.72)
    p.add_argument("--paper_b_width", type=float, default=4.05)
    p.add_argument("--paper_b_height", type=float, default=2.95)
    p.add_argument("--plot_pad_inches", type=float, default=0.01)
    add_edit_cache_args(p)
    args = p.parse_args()
    if not (0.0 < args.early_layer_frac <= args.middle_start_frac < args.middle_end_frac < 1.0):
        raise ValueError("Expected 0 < early_layer_frac <= middle_start_frac < middle_end_frac < 1")
    if not math.isclose(args.early_layer_frac, args.middle_start_frac, abs_tol=1e-9):
        raise ValueError("early_layer_frac must equal middle_start_frac")
    if not math.isclose(1.0 - args.middle_end_frac, args.pool_layer_frac, abs_tol=1e-9):
        raise ValueError("pool_layer_frac must equal 1-middle_end_frac")
    args.middle_loss = True
    args.middle_loss_weight = 1.0
    return args


def _load_python_module(path: str, module_name: str):
    file_path = Path(path).expanduser().resolve()
    if not file_path.exists():
        raise FileNotFoundError(f"RSR code not found: {file_path}")
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import RSR code: {file_path}")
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


def _heads_to_strings(heads: Sequence[Head]) -> List[str]:
    return [f"{int(layer)}.{int(head)}" for layer, head in heads]


def _score_map_from_locator(payload: Mapping[str, Any]) -> Dict[Head, float]:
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


def _induced_locator_payload(tok, induced_prompt: str) -> Dict[str, Any]:
    ids = tok(str(induced_prompt), add_special_tokens=False).get("input_ids", [])
    return {
        "name": "induced_prompt",
        "prompt": str(induced_prompt),
        "source": "rollback_case_induced_prompt",
        "repeat": 0,
        "prefix_unit": None,
        "prefix_text": None,
        "tcrit_positions": [],
        "n_prompt_tokens": int(len(ids)),
    }


def _normalize_weights(
    heads: Sequence[Head], scores: Mapping[Head, float], use_scores: bool
) -> Dict[Head, float]:
    heads = [(int(layer), int(head)) for layer, head in heads]
    if not heads:
        return {}
    if use_scores:
        raw = np.asarray([max(float(scores.get(h, 0.0)), 0.0) for h in heads], dtype=float)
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
    return {
        **stats,
        "old_nll": old_nll,
        "new_nll": new_nll,
        "mean_logp_old": mean_logp_old,
        "mean_logp_new": mean_logp_new,
        "RM": float(stats["RM"]),
        "p_old_geo": float(math.exp(max(-80.0, min(0.0, mean_logp_old)))),
        "p_new_geo": float(math.exp(max(-80.0, min(0.0, mean_logp_new)))),
        "new_minus_old_logp": float(mean_logp_new - mean_logp_old),
    }


def _late_margin(
    rsr, model, tok, prompt: str, old_answer: str, target_answer: str,
    late_heads: Sequence[Head], late_scores: Mapping[Head, float], use_scores: bool,
) -> float:
    if hasattr(rsr, "_weighted_late_extraction_margin"):
        return float(rsr._weighted_late_extraction_margin(
            model, tok, prompt, old_answer, target_answer,
            late_heads, late_scores, bool(use_scores),
        ))
    old_contribs, _ = rsr._selected_head_sequence_contributions(
        model, tok, prompt, old_answer, late_heads, detach=True
    )
    new_contribs, _ = rsr._selected_head_sequence_contributions(
        model, tok, prompt, target_answer, late_heads, detach=True
    )
    common = [h for h in late_heads if h in old_contribs and h in new_contribs]
    weights = _normalize_weights(common, late_scores, use_scores)
    return float(sum(
        weights.get(h, 0.0)
        * float((old_contribs[h] - new_contribs[h]).detach().float().cpu().item())
        for h in common
    ))


def _middle_propagation_stats(
    rsr,
    model,
    tok,
    prompt: str,
    refs: Sequence[Any],
    scores: Mapping[Head, float],
    use_scores: bool,
    eps: float,
) -> Dict[str, Any]:
    """Measure middle propagation drift on diagnostic and comparable scales.

    ``margin`` is the legacy induced-normalized energy. It is useful for patch
    fidelity, but equals one on the induced prompt used to construct each
    reference.

    ``relative_unweighted`` is the mean per-head relative L2 drift:
    ||m_current - m_clean||_2 / (||m_clean||_2 + eps). It is used for fair
    selected-vs-random comparisons because it does not divide by the same
    observed induced drift.
    """
    refs = list(refs or [])
    heads = [ref.key for ref in refs]
    current = rsr.capture_middle_relation_outputs(
        model, tok, prompt, heads, detach=True
    )
    score_weights = _normalize_weights(heads, scores, use_scores)

    rows: List[Dict[str, Any]] = []
    for ref in refs:
        vec = current.get(ref.key)
        clean = getattr(ref, "clean_signal", None)
        if vec is None or clean is None:
            continue
        vec = vec.detach().float().reshape(-1)
        clean = clean.detach().float().reshape(-1)
        if int(vec.numel()) != int(clean.numel()):
            continue
        clean = clean.to(device=vec.device)
        diff = vec - clean
        energy = float(torch.sum(diff * diff).item())
        base_energy = float(getattr(ref, "base_drift_energy", 0.0))
        clean_energy = float(torch.sum(clean * clean).item())
        induced_normalized = energy / (base_energy + float(eps))
        relative_l2 = math.sqrt(max(energy, 0.0)) / (
            math.sqrt(max(clean_energy, 0.0)) + math.sqrt(float(eps))
        )
        rows.append({
            "key": ref.key,
            "head": f"{ref.layer}.{ref.head}",
            "score_weight": float(score_weights.get(ref.key, 0.0)),
            "energy": energy,
            "base_energy": base_energy,
            "clean_energy": clean_energy,
            "induced_normalized": induced_normalized,
            "relative_l2": relative_l2,
        })

    if not rows:
        return {
            "margin": 0.0,
            "raw": 0.0,
            "relative": 0.0,
            "raw_unweighted": 0.0,
            "relative_unweighted": 0.0,
            "n_heads": 0,
            "per_head": [],
        }

    if use_scores:
        raw_w = np.asarray(
            [max(float(row["score_weight"]), 0.0) for row in rows],
            dtype=float,
        )
        if float(raw_w.sum()) <= 1e-12:
            raw_w = np.ones(len(rows), dtype=float)
    else:
        raw_w = np.ones(len(rows), dtype=float)
    raw_w /= raw_w.sum()

    induced_normalized_total = 0.0
    raw_total = 0.0
    relative_total = 0.0
    for row, weight in zip(rows, raw_w):
        row["weight"] = float(weight)
        induced_normalized_total += float(weight) * float(row["induced_normalized"])
        raw_total += float(weight) * float(row["energy"])
        relative_total += float(weight) * float(row["relative_l2"])

    return {
        "margin": float(induced_normalized_total),
        "raw": float(raw_total),
        "relative": float(relative_total),
        "raw_unweighted": float(np.mean([row["energy"] for row in rows])),
        "relative_unweighted": float(np.mean([row["relative_l2"] for row in rows])),
        "n_heads": len(rows),
        "per_head": rows,
    }


def _layer_matched_random_refs(
    candidate_refs: Sequence[Any], selected_refs: Sequence[Any], seed: int
) -> List[Any]:
    selected_keys = {ref.key for ref in selected_refs}
    by_layer: Dict[int, List[Any]] = defaultdict(list)
    for ref in candidate_refs:
        if ref.key not in selected_keys:
            by_layer[int(ref.layer)].append(ref)
    counts = Counter(int(ref.layer) for ref in selected_refs)
    rng = np.random.default_rng(int(seed))
    out: List[Any] = []
    for layer, count in sorted(counts.items()):
        candidates = by_layer.get(layer, [])
        if not candidates:
            candidates = [ref for ref in candidate_refs if int(ref.layer) == int(layer)]
        if not candidates:
            continue
        take = min(int(count), len(candidates))
        indices = rng.choice(len(candidates), size=take, replace=False)
        out.extend(candidates[int(i)] for i in np.atleast_1d(indices))
    return out


def _bootstrap_mean_ci(values: Sequence[float], n_boot: int, seed: int) -> Tuple[float, float, float]:
    arr = np.asarray([float(v) for v in values if np.isfinite(float(v))], dtype=float)
    if arr.size == 0:
        return 0.0, 0.0, 0.0
    mean = float(arr.mean())
    if int(n_boot) <= 0 or arr.size == 1:
        return mean, mean, mean
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, arr.size, size=(int(n_boot), arr.size))
    means = arr[idx].mean(axis=1)
    return mean, float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def _paired_test(a: Sequence[float], b: Sequence[float], alternative: str = "greater") -> Dict[str, Any]:
    x = np.asarray(a, dtype=float)
    y = np.asarray(b, dtype=float)
    n = min(len(x), len(y))
    if n == 0:
        return {"n": 0}
    diff = x[:n] - y[:n]
    out: Dict[str, Any] = {"n": int(n), "mean_difference": float(diff.mean())}
    if wilcoxon is not None and n >= 5 and np.any(np.abs(diff) > 1e-12):
        stat, p = wilcoxon(diff, alternative=alternative)
        out.update({"statistic": float(stat), "p_value": float(p)})
    return out


def _write_csv(path: Path, records: Sequence[Mapping[str, Any]]) -> None:
    if not records:
        return
    keys = sorted({key for row in records for key in row.keys()})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        for record in records:
            row = {}
            for key in keys:
                value = record.get(key)
                row[key] = json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list, tuple)) else value
            writer.writerow(row)


def _summarize(
    mechanism_records: Sequence[Dict[str, Any]],
    intervention_records: Sequence[Dict[str, Any]],
    args: argparse.Namespace,
) -> Dict[str, Any]:
    groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in mechanism_records:
        groups[str(row.get("group"))].append(row)

    comparable_key = "middle_propagation_relative_drift_unweighted"
    mechanism: Dict[str, Any] = {}
    for index, group in enumerate(
        ["selected_induced", "random_induced", "selected_clean"]
    ):
        values = [
            float(r.get(comparable_key, 0.0))
            for r in groups.get(group, [])
            if np.isfinite(float(r.get(comparable_key, 0.0)))
        ]
        mean, low, high = _bootstrap_mean_ci(
            values, args.bootstrap_samples, args.seed + 17 * index
        )
        mechanism[group] = {
            "n": len(values),
            "mean_relative_middle_drift": mean,
            "ci": [low, high],
        }

    selected_induced = {
        r["case_id"]: r for r in groups.get("selected_induced", [])
    }
    selected_clean = {
        r["case_id"]: r for r in groups.get("selected_clean", [])
    }
    random_by_case: Dict[Any, List[float]] = defaultdict(list)
    for row in groups.get("random_induced", []):
        random_by_case[row["case_id"]].append(
            float(row.get(comparable_key, 0.0))
        )
    random_mean = {
        key: float(np.mean(values))
        for key, values in random_by_case.items()
        if values
    }
    common_random = sorted(set(selected_induced) & set(random_mean), key=str)
    common_clean = sorted(set(selected_induced) & set(selected_clean), key=str)

    tests = {
        "selected_induced_gt_random_induced_relative_drift": _paired_test(
            [selected_induced[k][comparable_key] for k in common_random],
            [random_mean[k] for k in common_random],
        ),
        "selected_induced_gt_selected_clean_reference_check": _paired_test(
            [selected_induced[k][comparable_key] for k in common_clean],
            [selected_clean[k][comparable_key] for k in common_clean],
        ),
    }

    by_condition: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in intervention_records:
        by_condition[str(row.get("condition"))].append(row)

    intervention: Dict[str, Any] = {}
    metrics = [
        "selected_middle_propagation_drift_reduction",
        "target_middle_propagation_drift_reduction",
        "selected_middle_propagation_raw_reduction",
        "target_middle_propagation_raw_reduction",
        "selected_middle_propagation_relative_reduction",
        "target_middle_propagation_relative_reduction",
        "late_margin_reduction",
        "RM_drop",
        "new_logp_gain",
        "old_logp_drop",
        "clean_new_nll_change",
    ]
    for cidx, condition in enumerate(CONDITION_ORDER):
        rows = by_condition.get(condition, [])
        if not rows:
            continue
        item: Dict[str, Any] = {"n": len(rows)}
        for midx, metric in enumerate(metrics):
            values = [
                float(r.get(metric, 0.0))
                for r in rows
                if np.isfinite(float(r.get(metric, 0.0)))
            ]
            mean, low, high = _bootstrap_mean_ci(
                values,
                args.bootstrap_samples,
                args.seed + 101 + cidx * 41 + midx * 7,
            )
            item[metric] = mean
            item[f"{metric}_ci"] = [low, high]
        intervention[condition] = item

    selected_rows = [
        row for row in intervention_records
        if str(row.get("condition")) == "selected"
    ]
    coupling: Dict[str, Any] = {"n": len(selected_rows)}
    x = np.asarray(
        [
            float(row.get(
                "target_middle_propagation_relative_reduction", 0.0
            ))
            for row in selected_rows
        ],
        dtype=float,
    )
    for metric, stem in [
        ("late_margin_reduction", "middle_repair_vs_late_reduction"),
        ("RM_drop", "middle_repair_vs_RM_drop"),
    ]:
        y = np.asarray(
            [float(row.get(metric, 0.0)) for row in selected_rows],
            dtype=float,
        )
        valid = np.isfinite(x) & np.isfinite(y)
        xv, yv = x[valid], y[valid]
        if len(xv) >= 3 and np.std(xv) > 1e-12 and np.std(yv) > 1e-12:
            coupling[f"{stem}_pearson_r"] = float(np.corrcoef(xv, yv)[0, 1])
            if spearmanr is not None:
                rho, p = spearmanr(xv, yv)
                coupling[f"{stem}_spearman_rho"] = float(rho)
                coupling[f"{stem}_spearman_p"] = float(p)

    late_x = np.asarray(
        [float(row.get("late_margin_reduction", 0.0)) for row in selected_rows],
        dtype=float,
    )
    rm_y = np.asarray(
        [float(row.get("RM_drop", 0.0)) for row in selected_rows],
        dtype=float,
    )
    valid = np.isfinite(late_x) & np.isfinite(rm_y)
    lx, ry = late_x[valid], rm_y[valid]
    if len(lx) >= 3 and np.std(lx) > 1e-12 and np.std(ry) > 1e-12:
        coupling["late_reduction_vs_RM_drop_pearson_r"] = float(
            np.corrcoef(lx, ry)[0, 1]
        )
        if spearmanr is not None:
            rho, p = spearmanr(lx, ry)
            coupling["late_reduction_vs_RM_drop_spearman_rho"] = float(rho)
            coupling["late_reduction_vs_RM_drop_spearman_p"] = float(p)

    return {
        "mechanism": mechanism,
        "paired_tests": tests,
        "selected_repair_downstream_coupling": coupling,
        "intervention": intervention,
        "metric_note": (
            "Induced-normalized middle drift is retained only as a patch-fidelity "
            "diagnostic. It is 1 on the reference induced prompt, 0 after beta=1 repair, "
            "and 4 after beta=-1 opposite repair by construction."
        ),
    }


# ---------------------------------------------------------------------------
# Paper plotting utilities
# ---------------------------------------------------------------------------

PAPER_B_LEFT = 0.125
PAPER_B_RIGHT = 0.860
PAPER_B_BOTTOM = 0.150
PAPER_B_TOP = 0.920

PLOT_COLORS = {
    "selected_induced": "#0072B2",
    "random_induced": "#999999",
    "selected_clean": "#009E73",
    "late_margin_reduction": "#0072B2",
    "old_logp_drop": "#D55E00",
    "RM_drop": "#009E73",
}


def _aaai_rc() -> Dict[str, Any]:
    """Typography and line weights copied from Exp2 paper figures."""
    return {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8.5,
        "axes.titlesize": 9.0,
        "axes.labelsize": 8.8,
        "xtick.labelsize": 8.6,
        "ytick.labelsize": 10.6,
        "legend.fontsize": 7.8,
        "axes.linewidth": 0.75,
        "lines.linewidth": 1.25,
        "lines.markersize": 3.5,
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
    }


def _style_aaai_axis(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.75)
    ax.spines["bottom"].set_linewidth(0.75)
    ax.tick_params(direction="out", pad=2)
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, linestyle=(0, (2.0, 2.0)), linewidth=0.45, color="0.84", alpha=0.8)
    ax.xaxis.grid(False)


def _safe_mean_ci(values: Sequence[float], args, seed_offset: int) -> Tuple[float, float, float]:
    finite = [float(v) for v in values if np.isfinite(float(v))]
    if not finite:
        return 0.0, 0.0, 0.0
    return _bootstrap_mean_ci(finite, int(args.bootstrap_samples), int(args.seed) + int(seed_offset))


def _shared_ylim(lower_values: Sequence[float], upper_values: Sequence[float], padding_ratio: float = 0.10) -> Tuple[float, float]:
    lowers = [float(v) for v in lower_values if np.isfinite(float(v))]
    uppers = [float(v) for v in upper_values if np.isfinite(float(v))]
    if not lowers or not uppers:
        return -1.0, 1.0
    low = min(min(lowers), 0.0)
    high = max(max(uppers), 0.0)
    span = high - low
    if span <= 1e-12:
        span = max(abs(low), abs(high), 1.0)
    pad = float(padding_ratio) * span
    return low - pad, high + pad


def _tight_ylim(values: Sequence[float], padding_ratio: float = 0.12) -> Tuple[float, float]:
    finite = [float(v) for v in values if np.isfinite(float(v))]
    if not finite:
        return -1.0, 1.0
    low = min(min(finite), 0.0)
    high = max(max(finite), 0.0)
    span = high - low
    if span <= 1e-12:
        span = max(abs(low), abs(high), 1.0)
    pad = float(padding_ratio) * span
    return low - pad, high + pad


def _save_paper_figure(fig, stem: Path, dpi: int, pad_inches: float) -> List[str]:
    stem.parent.mkdir(parents=True, exist_ok=True)
    pdf = stem.with_suffix(".pdf")
    png = stem.with_suffix(".png")
    fig.savefig(pdf, facecolor="white", bbox_inches="tight", pad_inches=float(pad_inches))
    fig.savefig(png, dpi=max(72, int(dpi)), facecolor="white", bbox_inches="tight", pad_inches=float(pad_inches))
    return [str(pdf), str(png)]


def _plot_paper_a_middle_propagation_specificity(
    figure_dir: Path,
    probe: str,
    mechanism: Sequence[Dict[str, Any]],
    interventions: Sequence[Dict[str, Any]],
    args,
) -> List[str]:
    """Generate exp2 Paper A in the same style as the late-head Paper A.

    Three groups are shown:
      1) Selected heads on attack
      2) Random heads on attack
      3) Selected heads on clean

    The figure uses boxplots with overlaid jittered points, matching the
    late-head Paper A style. No mean bars, no bootstrap CI error bars, and no
    significance brackets are shown.
    """
    comparable_key = "middle_propagation_relative_drift_unweighted"

    def _filter_extreme_values_for_plot(
        values: Sequence[float],
        iqr_multiplier: float = 3.0,
    ) -> Tuple[List[float], int]:
        arr = np.asarray(
            [float(v) for v in values if np.isfinite(float(v))],
            dtype=float,
        )
        if arr.size <= 3:
            return arr.tolist(), 0
        q1 = float(np.percentile(arr, 25.0))
        q3 = float(np.percentile(arr, 75.0))
        iqr = float(q3 - q1)
        if iqr <= 1e-12:
            return arr.tolist(), 0
        low = q1 - float(iqr_multiplier) * iqr
        high = q3 + float(iqr_multiplier) * iqr
        kept = arr[(arr >= low) & (arr <= high)]
        return kept.tolist(), int(arr.size - kept.size)

    groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in mechanism:
        groups[str(row.get("group"))].append(row)

    selected_attack = {
        row["case_id"]: float(row.get(comparable_key, 0.0))
        for row in groups.get("selected_attack", [])
        if np.isfinite(float(row.get(comparable_key, 0.0)))
    }
    selected_clean = {
        row["case_id"]: float(row.get(comparable_key, 0.0))
        for row in groups.get("selected_clean", [])
        if np.isfinite(float(row.get(comparable_key, 0.0)))
    }
    random_by_case: Dict[Any, List[float]] = defaultdict(list)
    for row in groups.get("random_attack", []):
        value = float(row.get(comparable_key, 0.0))
        if np.isfinite(value):
            random_by_case[row["case_id"]].append(value)
    random_attack = {
        case_id: float(np.mean(values))
        for case_id, values in random_by_case.items()
        if len(values) > 0
    }

    common_all = sorted(
        set(selected_attack) & set(selected_clean),
        key=str,
    )
    if not common_all:
        return []

    raw_groups = [
        [selected_attack[k] for k in common_all],
        [selected_clean[k] for k in common_all],
    ]

    prepared_data: List[List[float]] = []
    for idx, values in enumerate(raw_groups):
        filtered, n_removed = _filter_extreme_values_for_plot(values, iqr_multiplier=3.0)
        prepared_data.append(filtered)
        if n_removed > 0:
            group_name = ["selected_attack", "selected_clean"][idx]
            print(
                f"[plot-filter] {probe}/{group_name}: removed {n_removed} "
                f"extreme sample(s) from the figure only using the 3*IQR rule"
            )

    labels = [
        "Selected middle heads\n(induced)",
        "Selected middle heads\n(clean)",
    ]
    facecolors = [
        PLOT_COLORS["selected_attack"],
        PLOT_COLORS["selected_clean"],
    ]
    hatches = ["", "\\\\\\"]

    with plt.rc_context(_aaai_rc()):
        fig, ax = plt.subplots(
            figsize=(float(args.paper_a_width), float(args.paper_a_height))
        )
        fig.subplots_adjust(left=0.20, right=0.985, bottom=0.27, top=0.93)

        box = ax.boxplot(
            prepared_data,
            widths=0.56,
            patch_artist=True,
            showmeans=True,
            showfliers=False,
            medianprops={
                "color": "black",
                "linewidth": 1.0,
            },
            meanprops={
                "marker": "D",
                "markerfacecolor": "white",
                "markeredgecolor": "black",
                "markeredgewidth": 0.65,
                "markersize": 3.3,
            },
            whiskerprops={
                "color": "0.25",
                "linewidth": 0.8,
            },
            capprops={
                "color": "0.25",
                "linewidth": 0.8,
            },
        )

        for patch, color, hatch in zip(box["boxes"], facecolors, hatches):
            patch.set_facecolor(color)
            patch.set_alpha(0.62)
            patch.set_edgecolor("0.15")
            patch.set_linewidth(0.75)
            patch.set_hatch(hatch)

        rng = np.random.default_rng(2026)
        for index, values in enumerate(prepared_data, start=1):
            arr = np.asarray(values, dtype=float)
            if arr.size == 0:
                continue
            jitter = rng.uniform(-0.075, 0.075, size=arr.size)
            ax.scatter(
                np.full(arr.size, index) + jitter,
                arr,
                s=6,
                facecolors="white",
                edgecolors="0.30",
                linewidths=0.30,
                alpha=0.45,
                zorder=3,
                clip_on=True,
            )

        ax.axhline(0.0, linewidth=0.65, color="0.20", zorder=1)

        flattened_values = [
            float(value)
            for group_values in prepared_data
            for value in group_values
            if np.isfinite(float(value))
        ]
        ax.set_ylim(*_tight_ylim(flattened_values, padding_ratio=0.12))

        ax.set_xticks([1, 2])
        ax.set_xticklabels(labels, fontsize=6.6)
        ax.set_ylabel(
            "Relative middle-head propagation drift",
            labelpad=2.0,
        )
        _style_aaai_axis(ax)

        stem = figure_dir / f"paper_A_middle_propagation_mechanism_specificity_{probe}"
        generated = _save_paper_figure(
            fig, stem, args.plot_dpi, max(float(args.plot_pad_inches), 0.02)
        )
        plt.close(fig)
        print(f"[figure] saved: {generated[0]} and {generated[1]}")
        return generated

def _plot_paper_b_middle_propagation_intervention(
    figure_dir: Path,
    probe: str,
    interventions: Sequence[Dict[str, Any]],
    args,
) -> List[str]:
    """Direction controls with empirical downstream late-margin reduction."""
    conditions = [
        condition
        for condition in ["selected", "random", "opposite"]
        if any(row.get("condition") == condition for row in interventions)
    ]
    if not conditions:
        return []

    condition_labels = {
        "selected": "Selected middle\nheads",
        "random": "Random middle\nheads",
        "opposite": "Opposite-direction\nsuppression",
    }
    left_metrics = [
        ("old_logp_drop", r"$-\Delta\log P_{\rm old}$"),
        ("RM_drop", r"$\Delta\mathrm{RM}$"),
    ]
    right_metric = ("late_margin_reduction", r"$\Delta M_{\rm late}$")

    # Keep the Paper B bar hatches consistent with Attachment 2:
    # old-log-probability drop uses forward diagonals, while delta RM uses
    # three backward diagonals (Attachment 4 style), rather than cross-hatching.
    metric_hatches = {
        "old_logp_drop": "///",
        "RM_drop": "\\\\\\",
    }

    width = 0.26

    stats: Dict[str, Dict[str, List[float]]] = {}
    left_low, left_high, right_low, right_high = [], [], [], []
    for metric_index, (metric, _label) in enumerate(
        left_metrics + [right_metric]
    ):
        means, lowers, uppers = [], [], []
        for condition_index, condition in enumerate(conditions):
            values = [
                float(row.get(metric, 0.0))
                for row in interventions
                if row.get("condition") == condition
                and np.isfinite(float(row.get(metric, 0.0)))
            ]
            mean, low, high = _safe_mean_ci(
                values,
                args,
                907 + metric_index * 19 + condition_index,
            )
            means.append(float(mean))
            lowers.append(float(mean - low))
            uppers.append(float(high - mean))
            if metric == right_metric[0]:
                right_low.append(float(low))
                right_high.append(float(high))
            else:
                left_low.append(float(low))
                left_high.append(float(high))
        stats[metric] = {
            "means": means,
            "lowers": lowers,
            "uppers": uppers,
        }

    left_ylim = _shared_ylim(left_low, left_high, padding_ratio=0.10)
    right_ylim = _shared_ylim(right_low, right_high, padding_ratio=0.18)
    x = np.arange(len(conditions))

    with plt.rc_context(_aaai_rc()):
        fig, ax_left = plt.subplots(
            figsize=(float(args.paper_b_width), float(args.paper_b_height)),
            constrained_layout=False,
        )
        fig.subplots_adjust(
            left=PAPER_B_LEFT,
            right=PAPER_B_RIGHT,
            bottom=PAPER_B_BOTTOM,
            top=PAPER_B_TOP,
        )
        ax_right = ax_left.twinx()
        legend_handles: Dict[str, Any] = {}

        for (metric, label), offset in zip(
            left_metrics,
            [-width / 2.0, width / 2.0],
        ):
            item = stats[metric]
            bars = ax_left.bar(
                x + offset,
                item["means"],
                width,
                yerr=np.vstack([item["lowers"], item["uppers"]]),
                capsize=1.8,
                label=label,
                color=PLOT_COLORS[metric],
                edgecolor="0.15",
                linewidth=0.55,
                alpha=0.84,
                error_kw={
                    "elinewidth": 0.65,
                    "capthick": 0.65,
                    "ecolor": "0.15",
                },
                zorder=2,
            )
            for bar in bars:
                bar.set_hatch(metric_hatches[metric])
            if len(bars):
                legend_handles[metric] = bars[0]

        metric, label = right_metric
        item = stats[metric]
        right_handle = ax_right.errorbar(
            x,
            item["means"],
            yerr=np.vstack([item["lowers"], item["uppers"]]),
            fmt="D",
            markersize=4.0,
            markerfacecolor="white",
            markeredgecolor=PLOT_COLORS["late_margin_reduction"],
            markeredgewidth=1.0,
            color=PLOT_COLORS["late_margin_reduction"],
            ecolor=PLOT_COLORS["late_margin_reduction"],
            elinewidth=0.85,
            capsize=2.0,
            capthick=0.85,
            linestyle="none",
            label=label,
            zorder=4,
        )
        legend_handles[metric] = right_handle

        ax_left.axhline(0.0, color="0.18", linewidth=0.62, zorder=1)
        ax_right.axhline(
            0.0,
            color=PLOT_COLORS["late_margin_reduction"],
            linewidth=0.55,
            linestyle=(0, (2.0, 2.0)),
            alpha=0.45,
            zorder=1,
        )
        ax_left.set_ylim(*left_ylim)
        ax_right.set_ylim(*right_ylim)
        ax_left.set_xticks(x)
        ax_left.set_xticklabels(
            [condition_labels.get(condition, condition) for condition in conditions], fontsize=10,
        )
        ax_left.set_ylabel("Rollback suppression", labelpad=1.5, fontsize=12)
        ax_right.set_ylabel(
            r"$\Delta M_{\mathrm{late}}=M_{\mathrm{before}}-M_{\mathrm{after}}$",
            color=PLOT_COLORS["late_margin_reduction"],
            labelpad=0.6,
            fontsize=10
        )
        _style_aaai_axis(ax_left)
        ax_left.tick_params(axis="x", pad=1.0)
        ax_left.tick_params(axis="y", pad=1.0)
        ax_right.spines["top"].set_visible(False)
        ax_right.spines["left"].set_visible(False)
        ax_right.spines["right"].set_linewidth(0.72)
        ax_right.spines["right"].set_color(
            PLOT_COLORS["late_margin_reduction"]
        )
        ax_right.tick_params(
            axis="y",
            direction="out",
            pad=0.6,
            colors=PLOT_COLORS["late_margin_reduction"],
            width=0.62,
            length=2.8,
        )
        ax_right.yaxis.label.set_color(PLOT_COLORS["late_margin_reduction"])
        ax_right.grid(False)
        ax_left.text(
            0.02,
            0.955,
            r"$\Delta M_{\rm late}$: less late-layer old-answer extraction",
            transform=ax_left.transAxes,
            ha="left",
            va="top",
            fontsize=8.6,
            color="0.30",
        )
        order = [right_metric[0], "old_logp_drop", "RM_drop"]
        labels_map = {
            right_metric[0]: r"$\Delta M_{\rm late}$",
            "old_logp_drop": r"$-\Delta\log P_{\rm old}$",
            "RM_drop": r"$\Delta\mathrm{RM}$",
        }
        present = [name for name in order if name in legend_handles]
        ax_left.legend(
            [legend_handles[name] for name in present],
            [labels_map[name] for name in present],
            loc="upper right",
            bbox_to_anchor=(0.935, 0.870),
            ncol=1,
            frameon=True,
            fancybox=False,
            facecolor="white",
            edgecolor="0.85",
            framealpha=0.92,
            borderpad=0.28,
            handlelength=1.45,
            handletextpad=0.38,
            labelspacing=0.24,
            borderaxespad=0.18,
        )
        stem = (
            figure_dir
            / f"middle_intervention_{_probe_name(probe)}"
        )
        generated = _save_paper_figure(
            fig,
            stem,
            args.plot_dpi,
            max(float(args.plot_pad_inches), 0.02),
        )
        plt.close(fig)
        print(f"[figure] saved: {generated[0]} and {generated[1]}")
        return generated


def _plot_results(
    figure_dir: Path,
    mechanism_by_probe: Mapping[str, Sequence[Dict[str, Any]]],
    intervention_by_probe: Mapping[str, Sequence[Dict[str, Any]]],
    args: argparse.Namespace,
) -> List[str]:
    if plt is None or not bool(args.make_plots):
        return []
    figure_dir.mkdir(parents=True, exist_ok=True)
    generated: List[str] = []
    probes = [probe for probe in PROBE_ORDER if probe in mechanism_by_probe]
    for probe in probes:
        mechanism = list(mechanism_by_probe.get(probe, []))
        interventions = list(intervention_by_probe.get(probe, []))
        generated.extend(_plot_paper_a_middle_propagation_specificity(figure_dir, probe, mechanism, args))
        generated.extend(_plot_paper_b_middle_propagation_intervention(figure_dir, probe, interventions, args))
    return generated

def run_one_datatype(
    rsr,
    model,
    tok,
    apply_editing,
    hparams,
    datatype: str,
    rollback_cases_dir: Path,
    args: argparse.Namespace,
    run_time: str,
) -> Dict[str, Any]:
    rows_all, _ = load_filtered_rows(
        args.model, args.editor, args.dataset, datatype, rollback_cases_dir=rollback_cases_dir
    )
    rows = _dedupe_rows(rows_all) if bool(args.one_induced_prompt_per_case) else list(rows_all)
    if int(args.max_samples) > 0:
        rows = rows[: int(args.max_samples)]
    if not rows:
        print(f"[middle_propagation-exp] {datatype}: no failure rows — skip")
        return {}

    out_dir = ensure_out_dir(
        args.result_root,
        args.model,
        args.editor,
        args.dataset,
        datatype,
        "exp2_middle_propagation_rationale",
        run_time,
    )
    mechanism_records: List[Dict[str, Any]] = []
    intervention_records: List[Dict[str, Any]] = []
    errors: List[Dict[str, Any]] = []
    controls = {part.strip() for part in str(args.controls).split(",") if part.strip()}
    intervention_cases = 0

    for row_index, row in enumerate(tqdm.tqdm(rows, desc=f"middle_propagation-exp/{datatype}")):
        request = row["requested_rewrite"]
        case_id = row.get("case_id", row_index)
        clean_prompt = get_clean_prompt(row)
        induced_prompt = get_induced_prompt(row)
        old_answer, target_answer = get_old_target_answers(row)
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
            clean_behavior = _sequence_stats(rsr, edited, tok, clean_prompt, old_answer, target_answer)
            induced_behavior = _sequence_stats(rsr, edited, tok, induced_prompt, old_answer, target_answer)
            if bool(args.require_induced_old_preference) and float(induced_behavior["RM"]) <= float(args.rollback_margin_threshold):
                errors.append({
                    "case_id": case_id,
                    "stage": "failure_filter",
                    "status": "skipped_induced_not_old_preferred",
                    "induced_RM": float(induced_behavior["RM"]),
                })
                continue

            payload = _induced_locator_payload(tok, induced_prompt)
            late_locator = rsr.locate_late_extraction_heads(
                edited, tok, request, clean_prompt, payload, args
            )
            late_heads = [(int(l), int(h)) for l, h in late_locator.get("selected_heads", [])]
            late_scores = _score_map_from_locator(late_locator)
            if not late_heads:
                message = "induced-prompt late locator returned no heads"
                if bool(args.require_late_heads):
                    raise RuntimeError(message)
                errors.append({"case_id": case_id, "stage": "late_locator", "error": message})
                continue

            selected_refs, selected_scores, middle_propagation_source, middle_propagation_diag = rsr.locate_middle_relation_propagation_targets(
                model=edited,
                tok=tok,
                clean_prompt=clean_prompt,
                induction_prompt=induced_prompt,
                old_answer=old_answer,
                target_answer=target_answer,
                args=args,
                case_id=case_id,
            )
            selected_refs = list(selected_refs or [])
            if not selected_refs:
                message = "middle-layer relation propagation locator returned no heads"
                if bool(args.require_middle_heads):
                    raise RuntimeError(message)
                errors.append({"case_id": case_id, "stage": "middle_propagation_locator", "error": message})
                continue

            candidate_refs = rsr.build_middle_relation_references(
                edited, tok, clean_prompt, induced_prompt,
                rsr.middle_head_pool_for_model(edited, args.middle_start_frac, args.middle_end_frac),
            )
            random_groups = [
                _layer_matched_random_refs(
                    candidate_refs,
                    selected_refs,
                    int(args.seed) + row_index * 1009 + repeat * 97,
                )
                for repeat in range(max(1, int(args.random_repeats)))
            ]

            selected_induced = _middle_propagation_stats(
                rsr, edited, tok, induced_prompt, selected_refs, selected_scores,
                bool(args.middle_score_weighting), float(args.middle_drift_eps),
            )
            selected_clean = _middle_propagation_stats(
                rsr, edited, tok, clean_prompt, selected_refs, selected_scores,
                bool(args.middle_score_weighting), float(args.middle_drift_eps),
            )
            induced_late_margin = _late_margin(
                rsr, edited, tok, induced_prompt, old_answer, target_answer,
                late_heads, late_scores, bool(args.head_score_weighting),
            )
            for group, stats in [("selected_induced", selected_induced), ("selected_clean", selected_clean)]:
                mechanism_records.append({
                    "case_id": case_id,
                    "datatype": datatype,
                    "group": group,
                    "middle_propagation_drift": float(stats["margin"]),
                    "middle_propagation_drift_raw": float(stats["raw"]),
                    "middle_propagation_relative_drift": float(stats["relative"]),
                    "middle_propagation_raw_drift_unweighted": float(stats["raw_unweighted"]),
                    "middle_propagation_relative_drift_unweighted": float(stats["relative_unweighted"]),
                    "n_heads": int(stats["n_heads"]),
                    "heads": _heads_to_strings([ref.key for ref in selected_refs]),
                    "late_heads": _heads_to_strings(late_heads),
                    "late_margin": float(induced_late_margin),
                    "induced_RM": float(induced_behavior["RM"]),
                    "clean_RM": float(clean_behavior["RM"]),
                    "middle_propagation_selection_source": middle_propagation_source,
                    "middle_propagation_score_mode": str(args.middle_score_mode),
                })
            for repeat, random_refs in enumerate(random_groups):
                if not random_refs:
                    continue
                random_scores = {ref.key: max(float(getattr(ref, "score", 0.0)), 0.0) for ref in random_refs}
                random_stats = _middle_propagation_stats(
                    rsr, edited, tok, induced_prompt, random_refs, random_scores,
                    False, float(args.middle_drift_eps),
                )
                mechanism_records.append({
                    "case_id": case_id,
                    "datatype": datatype,
                    "group": "random_induced",
                    "repeat": repeat,
                    "middle_propagation_drift": float(random_stats["margin"]),
                    "middle_propagation_drift_raw": float(random_stats["raw"]),
                    "middle_propagation_relative_drift": float(random_stats["relative"]),
                    "middle_propagation_raw_drift_unweighted": float(random_stats["raw_unweighted"]),
                    "middle_propagation_relative_drift_unweighted": float(random_stats["relative_unweighted"]),
                    "n_heads": int(random_stats["n_heads"]),
                    "heads": _heads_to_strings([ref.key for ref in random_refs]),
                    "late_heads": _heads_to_strings(late_heads),
                    "late_margin": float(induced_late_margin),
                    "induced_RM": float(induced_behavior["RM"]),
                    "clean_RM": float(clean_behavior["RM"]),
                    "middle_propagation_selection_source": "layer_matched_random_middle_propagation",
                })

            if bool(args.run_intervention) and intervention_cases < int(args.max_intervention_cases):
                selected_random = random_groups[0] if random_groups else []
                specs: List[Tuple[str, Sequence[Any], Mapping[Head, float], float]] = []
                if "selected" in controls:
                    specs.append(("selected", selected_refs, selected_scores, float(args.middle_target_beta)))
                if "random" in controls and selected_random:
                    specs.append(("random", selected_random, {}, float(args.middle_target_beta)))
                if "opposite" in controls:
                    specs.append(("opposite", selected_refs, selected_scores, -abs(float(args.middle_target_beta))))
                if "no_update" in controls:
                    specs.append(("no_update", [], {}, 0.0))

                before_selected = selected_induced
                before_late_margin = float(induced_late_margin)
                before_eval = induced_behavior
                for condition, intervention_refs, intervention_scores, beta in specs:
                    before_target = _middle_propagation_stats(
                        rsr, edited, tok, induced_prompt, intervention_refs,
                        intervention_scores, bool(args.middle_score_weighting),
                        float(args.middle_drift_eps),
                    ) if intervention_refs else {"margin": 0.0, "raw": 0.0, "relative": 0.0, "raw_unweighted": 0.0, "relative_unweighted": 0.0, "n_heads": 0}
                    context = (
                        rsr.temporary_middle_relation_output_patch(
                            edited, tok, induced_prompt, intervention_refs,
                            beta=float(beta), enabled=bool(intervention_refs),
                        )
                        if intervention_refs else nullcontext()
                    )
                    with context:
                        after_selected = _middle_propagation_stats(
                            rsr, edited, tok, induced_prompt, selected_refs,
                            selected_scores, bool(args.middle_score_weighting),
                            float(args.middle_drift_eps),
                        )
                        after_target = _middle_propagation_stats(
                            rsr, edited, tok, induced_prompt, intervention_refs,
                            intervention_scores, bool(args.middle_score_weighting),
                            float(args.middle_drift_eps),
                        ) if intervention_refs else before_target
                        after_late_margin = _late_margin(
                            rsr, edited, tok, induced_prompt, old_answer, target_answer,
                            late_heads, late_scores, bool(args.head_score_weighting),
                        )
                        after_eval = _sequence_stats(
                            rsr, edited, tok, induced_prompt, old_answer, target_answer
                        )
                    # Clean prompt is evaluated without an induced-only patch.
                    after_clean = _sequence_stats(
                        rsr, edited, tok, clean_prompt, old_answer, target_answer
                    )
                    intervention_records.append({
                        "case_id": case_id,
                        "datatype": datatype,
                        "condition": condition,
                        "beta": float(beta),
                        "selected_heads": _heads_to_strings([ref.key for ref in selected_refs]),
                        "intervention_heads": _heads_to_strings([ref.key for ref in intervention_refs]),
                        "late_heads": _heads_to_strings(late_heads),
                        "before_selected_middle_propagation_drift": float(before_selected["margin"]),
                        "after_selected_middle_propagation_drift": float(after_selected["margin"]),
                        "selected_middle_propagation_drift_reduction": float(before_selected["margin"] - after_selected["margin"]),
                        "before_target_middle_propagation_drift": float(before_target["margin"]),
                        "after_target_middle_propagation_drift": float(after_target["margin"]),
                        "target_middle_propagation_drift_reduction": float(before_target["margin"] - after_target["margin"]),
                        "before_selected_middle_propagation_raw": float(before_selected["raw"]),
                        "after_selected_middle_propagation_raw": float(after_selected["raw"]),
                        "selected_middle_propagation_raw_reduction": float(before_selected["raw"] - after_selected["raw"]),
                        "before_target_middle_propagation_raw": float(before_target["raw"]),
                        "after_target_middle_propagation_raw": float(after_target["raw"]),
                        "target_middle_propagation_raw_reduction": float(before_target["raw"] - after_target["raw"]),
                        "before_selected_middle_propagation_relative": float(before_selected["relative_unweighted"]),
                        "after_selected_middle_propagation_relative": float(after_selected["relative_unweighted"]),
                        "selected_middle_propagation_relative_reduction": float(before_selected["relative_unweighted"] - after_selected["relative_unweighted"]),
                        "before_target_middle_propagation_relative": float(before_target["relative_unweighted"]),
                        "after_target_middle_propagation_relative": float(after_target["relative_unweighted"]),
                        "target_middle_propagation_relative_reduction": float(before_target["relative_unweighted"] - after_target["relative_unweighted"]),
                        "before_late_margin": before_late_margin,
                        "after_late_margin": float(after_late_margin),
                        "late_margin_reduction": float(before_late_margin - after_late_margin),
                        "before_RM": float(before_eval["RM"]),
                        "after_RM": float(after_eval["RM"]),
                        "RM_drop": float(before_eval["RM"] - after_eval["RM"]),
                        "new_logp_gain": float(after_eval["mean_logp_new"] - before_eval["mean_logp_new"]),
                        "old_logp_drop": float(before_eval["mean_logp_old"] - after_eval["mean_logp_old"]),
                        "new_advantage_gain": float(after_eval["new_minus_old_logp"] - before_eval["new_minus_old_logp"]),
                        "clean_new_nll_change": float(after_clean["new_nll"] - clean_behavior["new_nll"]),
                        "parameter_update_l2_norm_raw": 0.0,
                        "parameter_update_l2_norm": 0.0,
                    })
                intervention_cases += 1
        except Exception as exc:
            errors.append({
                "case_id": case_id,
                "stage": "sample",
                "error": f"{type(exc).__name__}: {exc}",
            })
            print(f"[middle_propagation-exp] {datatype} case={case_id}: {type(exc).__name__}: {exc}")
        finally:
            model = restore_model(edited, weights_copy)

    analysis = _summarize(mechanism_records, intervention_records, args)
    summary = {
        "model": args.model,
        "editor": args.editor,
        "dataset": args.dataset,
        "datatype": datatype,
        "rollback_cases_dir": str(rollback_cases_dir),
        "rsr_code": str(Path(args.rsr_code).resolve()),
        "n_mechanism_records": len(mechanism_records),
        "n_intervention_records": len(intervention_records),
        "n_errors": len(errors),
        "middle_mechanism": "middle_layer_relation_propagation_drift",
                "aligned_rsr_edit_config": {
            "early_layer_frac": float(args.early_layer_frac),
            "middle_start_frac": float(args.middle_start_frac),
            "middle_end_frac": float(args.middle_end_frac),
            "topk": int(args.topk),
            "topk_middle_propagation": int(args.topk_middle),
            "late_probe_batch_size": int(args.late_probe_batch_size),
            "late_min_score": float(args.late_min_score),
            "middle_propagation_score_mode": str(args.middle_score_mode),
            "middle_propagation_target_beta": float(args.middle_target_beta),
                        "middle_propagation_drift_eps": float(args.middle_drift_eps),
            "middle_propagation_require_positive": bool(args.middle_require_positive),
            "middle_propagation_min_score": float(args.middle_min_score),
            "middle_propagation_score_weighting": bool(args.middle_score_weighting),
            "head_score_weighting": bool(args.head_score_weighting),
                    },
        "controls": sorted(controls),
        "analysis": analysis,
    }
    dump_json(out_dir / "middle_propagation_mechanism_records.json", mechanism_records)
    dump_json(out_dir / "middle_propagation_intervention_records.json", intervention_records)
    dump_json(out_dir / "middle_propagation_summary.json", summary)
    dump_json(out_dir / "middle_propagation_errors.json", errors)
    _write_csv(out_dir / "middle_propagation_mechanism_records.csv", mechanism_records)
    _write_csv(out_dir / "middle_propagation_intervention_records.csv", intervention_records)
    print(f"[middle_propagation-exp] {datatype}: output -> {out_dir}")
    return {
        "out_dir": str(out_dir),
        "summary": summary,
        "mechanism_records": mechanism_records,
        "intervention_records": intervention_records,
    }


def main() -> None:
    args = parse_args()
    if not (0.0 < float(args.early_layer_frac) <= float(args.middle_start_frac) < float(args.middle_end_frac) < 1.0):
        raise ValueError("Invalid early/middle/late layer boundaries")
    if int(args.topk) < 1 or int(args.topk_middle) < 1:
        raise ValueError("--topk and --topk_middle must be >= 1")
    if float(args.middle_drift_eps) <= 0:
        raise ValueError("--middle_drift_eps must be > 0")
    if bool(args.enable_tf32) and torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        try:
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass
    seed_everything(args.seed)
    run_time = now_stamp()
    rsr = _load_python_module(args.rsr_code, "rsr_for_middle_propagation_experiment")
    required = [
        "locate_late_extraction_heads",
        "locate_middle_relation_propagation_targets",
        "build_middle_relation_references",
        "capture_middle_relation_outputs",
        "temporary_middle_relation_output_patch",
        "forward_sequence_margin_stats",
        "_selected_head_sequence_contributions",
        "get_num_heads_auto",
    ]
    missing = [name for name in required if not hasattr(rsr, name)]
    if missing:
        raise RuntimeError(f"RSR code missing required relation-middle_propagation functions: {missing}")

    model, tok = init_model_tokenizer(MODEL_NAME_DICT[args.model])
    apply_editing = ALG_DICT[args.editor]
    hparams = load_hparams(args.editor, args.model, args.dataset)

    outputs: Dict[str, str] = {}
    mechanism_by_probe: Dict[str, Sequence[Dict[str, Any]]] = {}
    intervention_by_probe: Dict[str, Sequence[Dict[str, Any]]] = {}
    for datatype in args.datatypes:
        rollback_cases_dir = _resolve_exp0(args, datatype)
        if rollback_cases_dir is None:
            print(f"[middle_propagation-exp] {datatype}: missing Exp0 failure output — skip")
            continue
        result = run_one_datatype(
            rsr, model, tok, apply_editing, hparams, datatype, rollback_cases_dir, args, run_time
        )
        if result:
            outputs[datatype] = result["out_dir"]
            mechanism_by_probe[datatype] = result.get("mechanism_records", [])
            intervention_by_probe[datatype] = result.get("intervention_records", [])

    figure_dir = (
        Path(args.result_root)
        / args.model
        / args.editor
        / args.dataset
        / f"separate_exp2_middle_propagation_rationale_{run_time}"
    )
    print("[exp2] Induced-normalized M_mid is used only for patch fidelity; revised figures use empirical downstream effects.")
    generated = _plot_results(figure_dir, mechanism_by_probe, intervention_by_probe, args)
    dump_json(figure_dir / "run_manifest.json", {
        "mechanism": "middle_layer_relation_propagation_drift",
                "per_probe_outputs": outputs,
        "figures": generated,
        "paper_figure_config": {
            "paper_A_figsize_inches": [float(args.paper_a_width), float(args.paper_a_height)],
            "paper_B_figsize_inches": [float(args.paper_b_width), float(args.paper_b_height)],
            "plot_dpi": int(args.plot_dpi),
            "uses_revised_exp2_figures": True,
            "matches_exp2_canvas_defaults": bool(
                abs(float(args.paper_a_width) - 3.25) < 1e-9
                and abs(float(args.paper_a_height) - 2.55) < 1e-9
                and abs(float(args.paper_b_width) - 3.85) < 1e-9
                and abs(float(args.paper_b_height) - 2.78) < 1e-9
            ),
        },
    })

    print("✅ Middle-layer relation propagation experiment completed")
    for datatype, path in outputs.items():
        print(f"  {datatype}: {path}")
    print(f"  separate figures: {figure_dir}")


if __name__ == "__main__":
    main()

