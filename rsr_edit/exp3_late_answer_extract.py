"""Late-head loss rationale experiment for RSR-Edit.

Goal
----
Validate the specific loss used by RSR-Edit:

    L_late = sum_{h in H} w_h * ReLU(C_h(old) - C_h(new) + gamma)

The experiment has two parts:

1. Mechanism specificity (no post-localization head ablation):
   Late heads are localized case-by-case on the *actual failed attack prompt*.
   We compare their weighted old-over-new contribution margin against
   layer-matched random late heads and against the same selected heads under the
   clean prompt.

2. Direction-specific intervention:
   Starting from the same post-edit model, intervene on the selected late heads
   without zeroing them.  The default intervention removes only the positive
   component of each selected head slice along the old-over-new logit direction.
   We compare selected heads, layer-matched random heads, a sign-reversed
   amplification control, and no update.

No late-head ablation is used as a verification outcome after localization.
Ablation appears only inside the existing RSR late-head locator.
The behavioral intervention is direction-specific rather than whole-head zeroing.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import sys
from collections import Counter, defaultdict
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import tqdm

try:
    from scipy.stats import spearmanr, wilcoxon
except Exception:  # pragma: no cover
    spearmanr = None
    wilcoxon = None

sys.path.insert(0, str(Path(__file__).resolve().parent))
from copy_rollback_common import (  # noqa: E402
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
    get_attack_prompt,
    get_clean_prompt,
    get_old_new_answers,
    resolve_exp_dir,
    dump_json,
)

from utils import init_model_tokenizer  # noqa: E402

Head = Tuple[int, int]
CONDITION_ORDER = ["selected", "random", "opposite", "no_update"]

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
    p.add_argument("--rsr_code", "--pcr_code", dest="rsr_code", default="h2_copy_rollback/rsr_edit_fast_half_checked.py")
    p.add_argument("--model", default="llama3-8b-it")
    p.add_argument("--editor", default="memit", choices=["rome", "memit"])
    p.add_argument("--dataset", default="counterfact", choices=["counterfact", "zsre"])
    p.add_argument("--datatypes", nargs="+", default=DEFAULT_DATATYPES)
    p.add_argument("--exp0_root", default="")
    p.add_argument("--result_root", default="./complete_results/single_hop/h2_copy_rollback_new")
    p.add_argument("--max_samples", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)

    p.add_argument("--topk", type=int, default=40)
    p.add_argument("--pool_layer_frac", type=float, default=0.6666666666)
    p.add_argument("--tgcir_probe_batch_size", type=int, default=8)
    p.add_argument("--tgcir_use_metric_thresholds", type=str2bool, nargs="?", const=True, default=True)
    p.add_argument("--tgcir_min_abl", type=float, default=0.0)
    p.add_argument("--tgcir_min_score", type=float, default=0.7)
    p.add_argument("--require_late_heads", type=str2bool, nargs="?", const=True, default=True)
    p.add_argument("--require_attack_old_preference", type=str2bool, nargs="?", const=True, default=True)
    p.add_argument("--attack_failure_margin", type=float, default=0.0)

    p.add_argument("--random_repeats", type=int, default=3)
    p.add_argument("--score_weighting", type=str2bool, nargs="?", const=True, default=True)

    p.add_argument("--run_intervention", type=str2bool, nargs="?", const=True, default=True)
    p.add_argument(
        "--intervention_mode",
        choices=["direction_suppression", "parameter_refinement"],
        default="direction_suppression",
        help=(
            "direction_suppression applies activation-level old-over-new "
            "direction suppression to selected/random heads. parameter_refinement "
            "keeps the earlier late-only optimization experiment."
        ),
    )
    p.add_argument("--direction_beta", type=float, default=1.0, help="Strength for direction-specific head suppression; 1.0 removes the positive old-over-new component.")
    p.add_argument("--direction_apply_all_positions", type=str2bool, nargs="?", const=True, default=False, help="If true, apply direction suppression to all sequence positions. By default, apply only to answer-prediction positions.")
    p.add_argument("--parameter_max_cases", type=int, default=20)
    p.add_argument("--parameter_steps", type=int, default=5)
    p.add_argument("--parameter_lr", type=float, default=1e-5)
    p.add_argument("--parameter_grad_clip", type=float, default=0.1)
    p.add_argument("--parameter_gamma", type=float, default=0.025)
    p.add_argument(
        "--parameter_controls",
        default="selected,random,opposite",
        help="Comma-separated subset of selected,random,opposite.",
    )
    p.add_argument("--clean_guard_weight", type=float, default=0.0)
    p.add_argument("--clean_new_nll_tolerance", type=float, default=0.10)

    p.add_argument("--enable_tf32", type=str2bool, nargs="?", const=True, default=True)
    p.add_argument("--cuda_empty_cache_interval", type=int, default=0)
    p.add_argument("--bootstrap_samples", type=int, default=3000)
    add_edit_cache_args(p)
    return p.parse_args()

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
        args.exp0_root,
        args.dataset,
        datatype,
        ["exp0_old_token_perturb_*", "exp1_old_token_perturb_*"],
        default,
    )

def _heads_to_strings(heads: Sequence[Head]) -> List[str]:
    return [f"{int(layer)}.{int(head)}" for layer, head in heads]

def _score_map_from_locator(payload: Mapping[str, Any]) -> Dict[Head, float]:
    raw = payload.get("tgcir_scores", {}) or {}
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

def _attack_locator_payload(tok, attack_prompt: str) -> Dict[str, Any]:
    ids = tok(str(attack_prompt), add_special_tokens=False).get("input_ids", [])
    return {
        "name": "actual_failed_attack_prompt",
        "prompt": str(attack_prompt),
        "source": "exp0_failure_row_attack_prompt",
        "repeat": 0,
        "prefix_unit": None,
        "prefix_text": None,
        "tcrit_positions": [],
        "n_prompt_tokens": int(len(ids)),
    }

def _layer_matched_random_heads(selected: Sequence[Head], n_heads: int, seed: int) -> List[Head]:
    rng = np.random.default_rng(int(seed))
    counts = Counter(int(layer) for layer, _ in selected)
    selected_set = {(int(layer), int(head)) for layer, head in selected}
    out: List[Head] = []
    for layer, count in sorted(counts.items()):
        candidates = [(layer, head) for head in range(int(n_heads)) if (layer, head) not in selected_set]
        if len(candidates) < count:
            candidates = [(layer, head) for head in range(int(n_heads))]
        if not candidates:
            continue
        idx = rng.choice(len(candidates), size=min(int(count), len(candidates)), replace=False)
        out.extend(candidates[int(i)] for i in np.atleast_1d(idx))
    return sorted(set(out))

def _normalize_weights(
    heads: Sequence[Head],
    scores: Mapping[Head, float],
    use_scores: bool,
) -> Dict[Head, float]:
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

def _sequence_stats(rsr, model, tok, prompt: str, old_answer: str, new_answer: str) -> Dict[str, float]:
    stats = dict(rsr.forward_sequence_margin_stats(model, tok, prompt, old_answer, new_answer))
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

def _head_contribution_stats(
    rsr,
    model,
    tok,
    prompt: str,
    old_answer: str,
    new_answer: str,
    heads: Sequence[Head],
    score_map: Mapping[Head, float],
    use_score_weighting: bool,
    detach: bool,
) -> Dict[str, Any]:
    old_map, _ = rsr._selected_head_sequence_contributions(
        model, tok, prompt, old_answer, heads, detach=detach
    )
    new_map, _ = rsr._selected_head_sequence_contributions(
        model, tok, prompt, new_answer, heads, detach=detach
    )
    common = [head for head in heads if head in old_map and head in new_map]
    weights = _normalize_weights(common, score_map, use_score_weighting)
    device = next(model.parameters()).device
    old_total = torch.zeros((), device=device)
    new_total = torch.zeros((), device=device)
    per_head: List[Dict[str, Any]] = []
    for head in common:
        old_c = old_map[head]
        new_c = new_map[head]
        weight = float(weights.get(head, 0.0))
        old_total = old_total + weight * old_c
        new_total = new_total + weight * new_c
        per_head.append({
            "head": f"{head[0]}.{head[1]}",
            "weight": weight,
            "old_contribution": float(old_c.detach().float().cpu().item()),
            "new_contribution": float(new_c.detach().float().cpu().item()),
            "old_minus_new": float((old_c - new_c).detach().float().cpu().item()),
        })
    margin = old_total - new_total
    return {
        "old_tensor": old_total,
        "new_tensor": new_total,
        "margin_tensor": margin,
        "old": float(old_total.detach().float().cpu().item()),
        "new": float(new_total.detach().float().cpu().item()),
        "margin": float(margin.detach().float().cpu().item()),
        "n_heads_captured": len(common),
        "positive_old_margin_rate": float(np.mean([row["old_minus_new"] > 0 for row in per_head])) if per_head else 0.0,
        "per_head": per_head,
    }

def _editable_parameter_names(model, weights_copy: Any) -> List[str]:
    model_names = {name for name, _ in model.named_parameters()}
    raw_names = [str(name) for name in weights_copy.keys()] if isinstance(weights_copy, Mapping) else []
    resolved: List[str] = []
    for name in raw_names:
        candidates = [name]
        if name.startswith("model."):
            candidates.append(name[len("model."):])
        else:
            candidates.append("model." + name)
        if not name.endswith(".weight"):
            candidates.append(name + ".weight")
        for candidate in candidates:
            if candidate in model_names:
                resolved.append(candidate)
                break
    return sorted(set(resolved))

def _snapshot_parameters(model, names: Sequence[str]) -> Dict[str, torch.Tensor]:
    selected = set(names)
    return {
        name: parameter.detach().clone()
        for name, parameter in model.named_parameters()
        if name in selected
    }

def _restore_parameters(model, snapshot: Mapping[str, torch.Tensor]) -> None:
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name in snapshot:
                parameter.copy_(snapshot[name].to(device=parameter.device, dtype=parameter.dtype))

def _parameter_update_norm(model, snapshot: Mapping[str, torch.Tensor]) -> float:
    total = 0.0
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name not in snapshot:
                continue
            diff = parameter.detach().float() - snapshot[name].to(parameter.device).float()
            total += float(torch.sum(diff * diff).cpu().item())
    return float(math.sqrt(max(total, 0.0)))

@contextmanager
def _only_parameters_trainable(model, names: Sequence[str]):
    selected = set(names)
    old_flags = {name: bool(parameter.requires_grad) for name, parameter in model.named_parameters()}
    try:
        for name, parameter in model.named_parameters():
            parameter.requires_grad_(name in selected)
        yield [parameter for name, parameter in model.named_parameters() if name in selected]
    finally:
        for name, parameter in model.named_parameters():
            parameter.requires_grad_(old_flags[name])

def _exact_late_loss(
    rsr,
    model,
    tok,
    attack_prompt: str,
    old_answer: str,
    new_answer: str,
    heads: Sequence[Head],
    score_map: Mapping[Head, float],
    gamma: float,
    direction: str,
    use_score_weighting: bool,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Exact late-head loss and an active sign-reversed control.

    direction='new' is the algorithm-relevant objective:
        sum_h w_h ReLU(C_h(old) - C_h(new) + gamma)

    Minimizing it directly suppresses the selected late heads' old-over-new
    contribution advantage.  direction='old' is a negative control:
        -sum_h w_h [C_h(old) - C_h(new)]

    Minimizing the negative control explicitly increases the old-over-new
    late-head margin, so it should not improve rollback suppression.
    """
    old_map, _ = rsr._selected_head_sequence_contributions(
        model, tok, attack_prompt, old_answer, heads, detach=False
    )
    new_map, _ = rsr._selected_head_sequence_contributions(
        model, tok, attack_prompt, new_answer, heads, detach=False
    )
    common = [head for head in heads if head in old_map and head in new_map]
    weights = _normalize_weights(common, score_map, use_score_weighting)
    terms: List[torch.Tensor] = []
    margins: List[torch.Tensor] = []
    term_weights: List[float] = []
    for head in common:
        margin = old_map[head] - new_map[head]
        if direction == "new":
            term = torch.relu(margin + float(gamma))
        elif direction == "old":
            term = -margin
        else:
            raise ValueError(f"Unknown late-loss direction: {direction!r}")
        terms.append(term)
        margins.append(margin)
        term_weights.append(float(weights.get(head, 0.0)))
    if not terms:
        zero = torch.zeros((), device=next(model.parameters()).device)
        return zero, {"n_terms": 0, "active_terms": 0, "mean_margin": 0.0}
    term_tensor = torch.stack(terms)
    weight_tensor = torch.tensor(term_weights, device=term_tensor.device, dtype=term_tensor.dtype)
    weight_tensor = weight_tensor / weight_tensor.sum().clamp_min(1e-8)
    margin_tensor = torch.stack(margins)
    loss = torch.sum(weight_tensor * term_tensor)
    if direction == "new":
        active_terms = int((torch.relu(margin_tensor.detach() + float(gamma)) > 0).sum().cpu().item())
    else:
        active_terms = int(len(terms))
    return loss, {
        "n_terms": len(terms),
        "active_terms": active_terms,
        "mean_margin": float(margin_tensor.detach().float().mean().cpu().item()),
        "weighted_loss": float(loss.detach().float().cpu().item()),
    }


def _answer_token_ids_local(tok, answer: str) -> List[int]:
    answer = "" if answer is None else str(answer)
    stripped = answer.lstrip()
    candidates = [" " + stripped if stripped else answer, stripped]
    for candidate in candidates:
        ids = tok.encode(candidate, add_special_tokens=False)
        if ids:
            return [int(token_id) for token_id in ids]
    raise ValueError(f"Cannot tokenize answer: {answer!r}")

def _mean_unembedding_direction(model, tok, old_answer: str, new_answer: str) -> torch.Tensor:
    """Mean old-minus-new unembedding direction in residual space."""
    lm_head = rsr_get_output_lm_head_compat(model)
    weight = getattr(lm_head, "weight", None)
    if weight is None:
        raise RuntimeError("Direction-specific suppression requires lm_head.weight.")
    old_ids = torch.tensor(_answer_token_ids_local(tok, old_answer), device=weight.device, dtype=torch.long)
    new_ids = torch.tensor(_answer_token_ids_local(tok, new_answer), device=weight.device, dtype=torch.long)
    old_vec = weight.index_select(0, old_ids).float().mean(dim=0)
    new_vec = weight.index_select(0, new_ids).float().mean(dim=0)
    return old_vec - new_vec

def rsr_get_output_lm_head_compat(model):
    if hasattr(model, "get_output_embeddings"):
        head = model.get_output_embeddings()
        if head is not None:
            return head
    if hasattr(model, "lm_head"):
        return model.lm_head
    raise RuntimeError("Cannot locate output embedding / lm_head.")

def _head_logit_direction_in_head_space(
    rsr,
    model,
    layer_idx: int,
    head_idx: int,
    residual_direction: torch.Tensor,
    x_last_dim: int,
) -> torch.Tensor:
    """Return g_h such that <z_h, g_h> equals the head contribution to old-new logits."""
    proj = rsr.get_attention_out_proj(model, int(layer_idx))
    weight = getattr(proj, "weight", None)
    if weight is None:
        raise RuntimeError("Direction-specific suppression requires attention o_proj.weight.")
    n_heads = int(rsr.get_num_heads_auto(model))
    head_dim = int(x_last_dim) // n_heads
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
def _temporary_direction_specific_head_suppression(
    rsr,
    model,
    tok,
    old_answer: str,
    new_answer: str,
    heads: Sequence[Head],
    beta: float = 1.0,
    gamma: float = 0.025,
    mode: str = "suppress",
    token_positions: Optional[Sequence[int]] = None,
    apply_all_positions: bool = False,
):
    """Suppress only the old-over-new logit component of selected head slices.

    For head-slice vector z_h and residual old-minus-new direction d, define
    g_h = W_O^{(h)T} d, so <z_h, g_h> is this head's contribution to the
    old-over-new logit direction.  The intervention is

        z_h <- z_h - beta * ReLU(<z_h,g_h> + gamma) / ||g_h||^2 * g_h

    for mode='suppress'.  mode='amplify' uses the opposite sign as a negative
    control.  This is not whole-head zero ablation: components orthogonal to
    g_h are kept unchanged.
    """
    layer_map: Dict[int, List[int]] = defaultdict(list)
    for layer_idx, head_idx in heads or []:
        layer_map[int(layer_idx)].append(int(head_idx))
    if not layer_map:
        yield
        return
    if mode not in {"suppress", "amplify"}:
        raise ValueError(f"Unknown direction-specific mode: {mode!r}")
    requested_positions = None
    if not bool(apply_all_positions):
        if token_positions is None:
            raise ValueError("token_positions must be provided when apply_all_positions=False")
        requested_positions = sorted({int(pos) for pos in token_positions})
        if not requested_positions:
            raise ValueError("token_positions must be non-empty when apply_all_positions=False")
    residual_direction = _mean_unembedding_direction(model, tok, old_answer, new_answer)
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
                positive_component = torch.relu(old_new_component + float(gamma))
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

def _target_sequence_nll_direction_suppressed(
    rsr,
    model,
    tok,
    prompt: str,
    target: str,
    old_answer: str,
    new_answer: str,
    heads: Sequence[Head],
    beta: float,
    gamma: float,
    mode: str,
    apply_all_positions: bool,
) -> torch.Tensor:
    prefix_ids, target_ids = rsr._prompt_and_target_ids(model, tok, prompt, target)
    full_ids = torch.cat([prefix_ids, target_ids], dim=1)
    positions = rsr._target_prediction_positions(int(prefix_ids.shape[1]), int(target_ids.shape[1]))
    with torch.no_grad():
        with _temporary_direction_specific_head_suppression(
            rsr, model, tok, old_answer, new_answer, heads,
            beta=float(beta), gamma=float(gamma), mode=mode, token_positions=positions,
            apply_all_positions=bool(apply_all_positions),
        ):
            try:
                logits = model(input_ids=full_ids, use_cache=False).logits.float()
            except TypeError:
                logits = model(input_ids=full_ids).logits.float()
        token_logits = logits[:, positions, :]
        token_nll = torch.nn.functional.cross_entropy(
            token_logits.reshape(-1, token_logits.shape[-1]),
            target_ids.reshape(-1),
            reduction="none",
        ).view(1, -1)
        return token_nll.mean(dim=1)[0]

def _sequence_stats_direction_suppressed(
    rsr,
    model,
    tok,
    prompt: str,
    old_answer: str,
    new_answer: str,
    heads: Sequence[Head],
    beta: float,
    gamma: float,
    mode: str,
    apply_all_positions: bool,
) -> Dict[str, float]:
    old_nll = _target_sequence_nll_direction_suppressed(
        rsr, model, tok, prompt, old_answer, old_answer, new_answer,
        heads, beta, gamma, mode, apply_all_positions,
    )
    new_nll = _target_sequence_nll_direction_suppressed(
        rsr, model, tok, prompt, new_answer, old_answer, new_answer,
        heads, beta, gamma, mode, apply_all_positions,
    )
    rm = new_nll - old_nll
    old_nll_f = float(old_nll.detach().cpu().item())
    new_nll_f = float(new_nll.detach().cpu().item())
    mean_logp_old = -old_nll_f
    mean_logp_new = -new_nll_f
    return {
        "old_nll": old_nll_f,
        "new_nll": new_nll_f,
        "mean_logp_old": mean_logp_old,
        "mean_logp_new": mean_logp_new,
        "RM": float(rm.detach().cpu().item()),
        "OP": float(rm.detach().cpu().item()),
        "p_old_geo": float(math.exp(max(-80.0, min(0.0, mean_logp_old)))),
        "p_new_geo": float(math.exp(max(-80.0, min(0.0, mean_logp_new)))),
        "new_minus_old_logp": float(mean_logp_new - mean_logp_old),
    }

def _estimate_margin_after_direction_suppression(
    before_stats: Mapping[str, Any],
    beta: float,
    gamma: float,
    mode: str,
) -> Tuple[float, float]:
    """Estimate the head contribution margin after direction-specific intervention.

    This uses the per-head old-minus-new margins already computed by
    _head_contribution_stats.  It is a diagnostic estimate for plotting the
    intended margin movement.  Behavioral metrics are computed by actual
    forward passes with the activation hook above.
    """
    before_margin = float(before_stats.get("margin", 0.0))
    after_margin = 0.0
    for row in before_stats.get("per_head", []) or []:
        weight = float(row.get("weight", 0.0))
        margin = float(row.get("old_minus_new", 0.0))
        positive = max(0.0, margin + float(gamma))
        if mode == "suppress":
            new_margin = margin - float(beta) * positive
        elif mode == "amplify":
            new_margin = margin + float(beta) * positive
        else:
            new_margin = margin
        after_margin += weight * new_margin
    return before_margin - after_margin, after_margin

def _run_direction_suppression_condition(
    rsr,
    model,
    tok,
    editable_names: Sequence[str],
    post_edit_snapshot: Mapping[str, torch.Tensor],
    attack_prompt: str,
    clean_prompt: str,
    old_answer: str,
    new_answer: str,
    intervention_heads: Sequence[Head],
    intervention_scores: Mapping[Head, float],
    selected_heads: Sequence[Head],
    selected_scores: Mapping[Head, float],
    direction: str,
    condition: str,
    args: argparse.Namespace,
) -> Dict[str, Any]:
    _restore_parameters(model, post_edit_snapshot)
    if condition == "no_update":
        result = _no_update_result(
            rsr, model, tok, attack_prompt, clean_prompt, old_answer, new_answer,
            selected_heads, selected_scores, args,
        )
        result["intervention_mode"] = "direction_suppression"
        return result

    before_eval = _sequence_stats(rsr, model, tok, attack_prompt, old_answer, new_answer)
    before_clean = _sequence_stats(rsr, model, tok, clean_prompt, old_answer, new_answer)
    before_selected = _head_contribution_stats(
        rsr, model, tok, attack_prompt, old_answer, new_answer,
        selected_heads, selected_scores, bool(args.score_weighting), True,
    )
    before_target = _head_contribution_stats(
        rsr, model, tok, attack_prompt, old_answer, new_answer,
        intervention_heads, intervention_scores, bool(args.score_weighting), True,
    )

    mode = "suppress" if direction == "new" else "amplify"
    beta = float(args.direction_beta)
    gamma = float(args.parameter_gamma)
    apply_all_positions = bool(args.direction_apply_all_positions)
    after_eval = _sequence_stats_direction_suppressed(
        rsr, model, tok, attack_prompt, old_answer, new_answer,
        intervention_heads, beta, gamma, mode, apply_all_positions,
    )
    after_clean = _sequence_stats_direction_suppressed(
        rsr, model, tok, clean_prompt, old_answer, new_answer,
        intervention_heads, beta, gamma, mode, apply_all_positions,
    )
    target_reduction, after_target_margin = _estimate_margin_after_direction_suppression(
        before_target, beta, gamma, mode,
    )
    if set((int(l), int(h)) for l, h in intervention_heads) == set((int(l), int(h)) for l, h in selected_heads):
        selected_reduction, after_selected_margin = _estimate_margin_after_direction_suppression(
            before_selected, beta, gamma, mode,
        )
    else:
        selected_reduction, after_selected_margin = 0.0, float(before_selected["margin"])

    return {
        "condition": condition,
        "direction": direction,
        "intervention_mode": "direction_suppression",
        "direction_specific_mode": mode,
        "direction_beta": beta,
        "direction_gamma": gamma,
        "direction_apply_all_positions": apply_all_positions,
        "before_selected_margin": before_selected["margin"],
        "after_selected_margin": after_selected_margin,
        "selected_margin_reduction": float(selected_reduction),
        "before_target_margin": before_target["margin"],
        "after_target_margin": float(after_target_margin),
        "target_margin_reduction": float(target_reduction),
        "before_eval": before_eval,
        "after_eval": after_eval,
        "before_clean": before_clean,
        "after_clean": after_clean,
        "new_logp_gain": float(after_eval["mean_logp_new"] - before_eval["mean_logp_new"]),
        "old_logp_drop": float(before_eval["mean_logp_old"] - after_eval["mean_logp_old"]),
        "RM_drop": float(before_eval["RM"] - after_eval["RM"]),
        "new_advantage_gain": float(after_eval["new_minus_old_logp"] - before_eval["new_minus_old_logp"]),
        "new_prob_gain": float(after_eval["p_new_geo"] - before_eval["p_new_geo"]),
        "old_prob_drop": float(before_eval["p_old_geo"] - after_eval["p_old_geo"]),
        "clean_new_nll_change": float(after_clean["new_nll"] - before_clean["new_nll"]),
        "parameter_update_l2_norm": 0.0,
        "trace": [{
            "intervention": "direction_specific_head_suppression",
            "mode": mode,
            "beta": beta,
            "apply_all_positions": apply_all_positions,
            "formula": "z_h <- z_h - beta * ReLU(<z_h,g_h>) / ||g_h||^2 * g_h; g_h = W_O^{h,T}(u_old-u_new)",
        }],
    }

def _run_condition(
    rsr,
    model,
    tok,
    editable_names: Sequence[str],
    post_edit_snapshot: Mapping[str, torch.Tensor],
    attack_prompt: str,
    clean_prompt: str,
    old_answer: str,
    new_answer: str,
    intervention_heads: Sequence[Head],
    intervention_scores: Mapping[Head, float],
    selected_heads: Sequence[Head],
    selected_scores: Mapping[Head, float],
    direction: str,
    condition: str,
    args: argparse.Namespace,
) -> Dict[str, Any]:
    if str(getattr(args, "intervention_mode", "direction_suppression")) == "parameter_refinement":
        return _run_parameter_refinement_condition(
            rsr, model, tok, editable_names, post_edit_snapshot,
            attack_prompt, clean_prompt, old_answer, new_answer,
            intervention_heads, intervention_scores, selected_heads, selected_scores,
            direction, condition, args,
        )
    return _run_direction_suppression_condition(
        rsr, model, tok, editable_names, post_edit_snapshot,
        attack_prompt, clean_prompt, old_answer, new_answer,
        intervention_heads, intervention_scores, selected_heads, selected_scores,
        direction, condition, args,
    )

def _no_update_result(
    rsr,
    model,
    tok,
    attack_prompt: str,
    clean_prompt: str,
    old_answer: str,
    new_answer: str,
    selected_heads: Sequence[Head],
    selected_scores: Mapping[Head, float],
    args: argparse.Namespace,
) -> Dict[str, Any]:
    behavior = _sequence_stats(rsr, model, tok, attack_prompt, old_answer, new_answer)
    clean_behavior = _sequence_stats(rsr, model, tok, clean_prompt, old_answer, new_answer)
    selected = _head_contribution_stats(
        rsr, model, tok, attack_prompt, old_answer, new_answer,
        selected_heads, selected_scores, bool(args.score_weighting), True,
    )
    return {
        "condition": "no_update",
        "direction": "none",
        "before_selected_margin": selected["margin"],
        "after_selected_margin": selected["margin"],
        "selected_margin_reduction": 0.0,
        "before_target_margin": selected["margin"],
        "after_target_margin": selected["margin"],
        "target_margin_reduction": 0.0,
        "before_eval": behavior,
        "after_eval": behavior,
        "before_clean": clean_behavior,
        "after_clean": clean_behavior,
        "new_logp_gain": 0.0,
        "old_logp_drop": 0.0,
        "RM_drop": 0.0,
        "new_advantage_gain": 0.0,
        "new_prob_gain": 0.0,
        "old_prob_drop": 0.0,
        "clean_new_nll_change": 0.0,
        "parameter_update_l2_norm": 0.0,
        "trace": [],
    }

def _run_parameter_refinement_condition(
    rsr,
    model,
    tok,
    editable_names: Sequence[str],
    post_edit_snapshot: Mapping[str, torch.Tensor],
    attack_prompt: str,
    clean_prompt: str,
    old_answer: str,
    new_answer: str,
    intervention_heads: Sequence[Head],
    intervention_scores: Mapping[Head, float],
    selected_heads: Sequence[Head],
    selected_scores: Mapping[Head, float],
    direction: str,
    condition: str,
    args: argparse.Namespace,
) -> Dict[str, Any]:
    _restore_parameters(model, post_edit_snapshot)
    if condition == "no_update":
        return _no_update_result(
            rsr, model, tok, attack_prompt, clean_prompt, old_answer, new_answer,
            selected_heads, selected_scores, args,
        )

    before_eval = _sequence_stats(rsr, model, tok, attack_prompt, old_answer, new_answer)
    before_clean = _sequence_stats(rsr, model, tok, clean_prompt, old_answer, new_answer)
    before_selected = _head_contribution_stats(
        rsr, model, tok, attack_prompt, old_answer, new_answer,
        selected_heads, selected_scores, bool(args.score_weighting), True,
    )
    before_target = _head_contribution_stats(
        rsr, model, tok, attack_prompt, old_answer, new_answer,
        intervention_heads, intervention_scores, bool(args.score_weighting), True,
    )
    clean_new_nll_reference = float(before_clean["new_nll"])
    trace: List[Dict[str, Any]] = []
    try:
        with _only_parameters_trainable(model, editable_names) as parameters:
            if not parameters:
                raise RuntimeError("No editable parameters resolved from base-editor weights_copy")
            optimizer = torch.optim.Adam(parameters, lr=float(args.parameter_lr))
            for step in range(int(args.parameter_steps)):
                optimizer.zero_grad(set_to_none=True)
                late_loss, late_stats = _exact_late_loss(
                    rsr, model, tok, attack_prompt, old_answer, new_answer,
                    intervention_heads, intervention_scores,
                    float(args.parameter_gamma), direction, bool(args.score_weighting),
                )
                total_loss = late_loss
                guard_value = torch.zeros((), device=next(model.parameters()).device)
                if float(args.clean_guard_weight) > 0:
                    clean_bundle = rsr._target_sequence_loss_bundle(
                        model, tok, clean_prompt, new_answer, vocab_margin_gamma=0.0
                    )
                    excess = torch.relu(
                        clean_bundle["nll"]
                        - clean_new_nll_reference
                        - float(args.clean_new_nll_tolerance)
                    )
                    guard_value = excess.pow(2)
                    total_loss = total_loss + float(args.clean_guard_weight) * guard_value
                if not total_loss.requires_grad:
                    raise RuntimeError("Late loss has no gradient path to editable parameters")
                total_loss.backward()
                grad_norm = float(torch.nn.utils.clip_grad_norm_(
                    parameters, float(args.parameter_grad_clip)
                ).item())
                optimizer.step()
                trace.append({
                    "step": int(step),
                    "late_loss": float(late_loss.detach().float().cpu().item()),
                    "clean_guard": float(guard_value.detach().float().cpu().item()),
                    "total_loss": float(total_loss.detach().float().cpu().item()),
                    "grad_norm": grad_norm,
                    **late_stats,
                })

        after_eval = _sequence_stats(rsr, model, tok, attack_prompt, old_answer, new_answer)
        after_clean = _sequence_stats(rsr, model, tok, clean_prompt, old_answer, new_answer)
        after_selected = _head_contribution_stats(
            rsr, model, tok, attack_prompt, old_answer, new_answer,
            selected_heads, selected_scores, bool(args.score_weighting), True,
        )
        after_target = _head_contribution_stats(
            rsr, model, tok, attack_prompt, old_answer, new_answer,
            intervention_heads, intervention_scores, bool(args.score_weighting), True,
        )
        return {
            "condition": condition,
            "direction": direction,
            "before_selected_margin": before_selected["margin"],
            "after_selected_margin": after_selected["margin"],
            "selected_margin_reduction": float(before_selected["margin"] - after_selected["margin"]),
            "before_target_margin": before_target["margin"],
            "after_target_margin": after_target["margin"],
            "target_margin_reduction": float(before_target["margin"] - after_target["margin"]),
            "before_eval": before_eval,
            "after_eval": after_eval,
            "before_clean": before_clean,
            "after_clean": after_clean,
            "new_logp_gain": float(after_eval["mean_logp_new"] - before_eval["mean_logp_new"]),
            "old_logp_drop": float(before_eval["mean_logp_old"] - after_eval["mean_logp_old"]),
            "RM_drop": float(before_eval["RM"] - after_eval["RM"]),
            "new_advantage_gain": float(after_eval["new_minus_old_logp"] - before_eval["new_minus_old_logp"]),
            "new_prob_gain": float(after_eval["p_new_geo"] - before_eval["p_new_geo"]),
            "old_prob_drop": float(before_eval["p_old_geo"] - after_eval["p_old_geo"]),
            "clean_new_nll_change": float(after_clean["new_nll"] - before_clean["new_nll"]),
            "parameter_update_l2_norm": _parameter_update_norm(model, post_edit_snapshot),
            "trace": trace,
        }
    finally:
        _restore_parameters(model, post_edit_snapshot)

def _bootstrap_mean_ci(values: Sequence[float], n_boot: int, seed: int) -> Tuple[float, float, float]:
    arr = np.asarray([float(value) for value in values if np.isfinite(float(value))], dtype=float)
    if arr.size == 0:
        return 0.0, 0.0, 0.0
    mean = float(arr.mean())
    if n_boot <= 0 or arr.size == 1:
        return mean, mean, mean
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, arr.size, size=(int(n_boot), arr.size))
    means = arr[idx].mean(axis=1)
    return mean, float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))

def _mean_random_by_case(records: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    by_case: Dict[Any, List[Dict[str, Any]]] = defaultdict(list)
    for record in records:
        if record.get("group") == "random_attack":
            by_case[record.get("case_id")].append(record)
    out: List[Dict[str, Any]] = []
    for case_id, rows in by_case.items():
        out.append({
            "case_id": case_id,
            "group": "random_attack",
            "margin": float(np.mean([row["margin"] for row in rows])),
        })
    return out

def _paired_wilcoxon(a: Sequence[float], b: Sequence[float], alternative: str = "greater") -> Dict[str, Any]:
    x = np.asarray(a, dtype=float)
    y = np.asarray(b, dtype=float)
    n = min(len(x), len(y))
    if n == 0:
        return {"n": 0}
    diff = x[:n] - y[:n]
    result: Dict[str, Any] = {"n": int(n), "mean_difference": float(diff.mean())}
    if wilcoxon is not None and n >= 5 and np.any(np.abs(diff) > 1e-12):
        stat, p_value = wilcoxon(diff, alternative=alternative)
        result.update({"statistic": float(stat), "p_value": float(p_value)})
    return result

def _summarize(
    mechanism_records: Sequence[Dict[str, Any]],
    intervention_records: Sequence[Dict[str, Any]],
    args: argparse.Namespace,
) -> Dict[str, Any]:
    selected_attack = [row for row in mechanism_records if row.get("group") == "selected_attack"]
    selected_clean = [row for row in mechanism_records if row.get("group") == "selected_clean"]
    random_attack = _mean_random_by_case(mechanism_records)

    def metric_summary(rows: Sequence[Mapping[str, Any]], key: str, salt: int) -> Dict[str, Any]:
        values = [float(row[key]) for row in rows if key in row]
        mean, low, high = _bootstrap_mean_ci(values, int(args.bootstrap_samples), int(args.seed) + salt)
        return {"n": len(values), "mean": mean, "ci": [low, high], "values": values}

    mechanism_summary = {
        "selected_attack_margin": metric_summary(selected_attack, "margin", 11),
        "selected_clean_margin": metric_summary(selected_clean, "margin", 13),
        "random_attack_margin": metric_summary(random_attack, "margin", 17),
    }
    selected_attack_by_case = {row["case_id"]: row["margin"] for row in selected_attack}
    selected_clean_by_case = {row["case_id"]: row["margin"] for row in selected_clean}
    random_attack_by_case = {row["case_id"]: row["margin"] for row in random_attack}
    common_random = sorted(set(selected_attack_by_case) & set(random_attack_by_case), key=str)
    common_clean = sorted(set(selected_attack_by_case) & set(selected_clean_by_case), key=str)
    tests = {
        "selected_attack_gt_random_attack": _paired_wilcoxon(
            [selected_attack_by_case[key] for key in common_random],
            [random_attack_by_case[key] for key in common_random],
            "greater",
        ),
        "selected_attack_gt_selected_clean": _paired_wilcoxon(
            [selected_attack_by_case[key] for key in common_clean],
            [selected_clean_by_case[key] for key in common_clean],
            "greater",
        ),
    }

    by_condition: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in intervention_records:
        by_condition[str(row.get("condition"))].append(row)
    intervention_summary: Dict[str, Any] = {}
    metrics = [
        "selected_margin_reduction", "target_margin_reduction",
        "new_logp_gain", "old_logp_drop", "RM_drop", "new_advantage_gain",
        "new_prob_gain", "old_prob_drop", "clean_new_nll_change",
        "parameter_update_l2_norm",
    ]
    for condition, rows in by_condition.items():
        entry: Dict[str, Any] = {"n": len(rows)}
        for index, metric in enumerate(metrics):
            values = [float(row.get(metric, 0.0)) for row in rows]
            mean, low, high = _bootstrap_mean_ci(
                values, int(args.bootstrap_samples), int(args.seed) + 101 + index * 7 + len(intervention_summary)
            )
            entry[metric] = mean
            entry[f"{metric}_ci"] = [low, high]
        intervention_summary[condition] = entry

    coupling_rows = [
        row for row in intervention_records
        if row.get("condition") in {"selected", "random", "opposite"}
    ]
    x = np.asarray([row.get("selected_margin_reduction", 0.0) for row in coupling_rows], dtype=float)
    y = np.asarray([row.get("new_advantage_gain", 0.0) for row in coupling_rows], dtype=float)
    coupling: Dict[str, Any] = {"n": int(len(x))}
    if len(x) >= 3 and np.std(x) > 1e-12 and np.std(y) > 1e-12:
        coupling["pearson_r"] = float(np.corrcoef(x, y)[0, 1])
        if spearmanr is not None:
            rho, p_value = spearmanr(x, y)
            coupling["spearman_rho"] = float(rho)
            coupling["spearman_p_value"] = float(p_value)

    return {
        "mechanism": mechanism_summary,
        "intervention": intervention_summary,
        "paired_tests": tests,
        "margin_behavior_coupling": coupling,
    }

def _mechanism_triplets_for_datatype(mechanism_records: Sequence[Dict[str, Any]]) -> Dict[str, List[float]]:
    selected_attack = [float(row["margin"]) for row in mechanism_records if row.get("group") == "selected_attack"]
    selected_clean = [float(row["margin"]) for row in mechanism_records if row.get("group") == "selected_clean"]
    random_attack = [float(row["margin"]) for row in _mean_random_by_case(mechanism_records)]
    return {
        "selected_attack": selected_attack,
        "random_attack": random_attack,
        "selected_clean": selected_clean,
    }

def _decomposition_triplets_for_datatype(mechanism_records: Sequence[Dict[str, Any]]) -> Dict[str, List[float]]:
    by_case: Dict[Any, Dict[str, Dict[str, Any]]] = defaultdict(dict)
    for row in mechanism_records:
        by_case[row.get("case_id")][str(row.get("group"))] = row
    old_gain, new_suppression, shift = [], [], []
    for case_rows in by_case.values():
        attack = case_rows.get("selected_attack")
        clean = case_rows.get("selected_clean")
        if not attack or not clean:
            continue
        old_gain.append(float(attack["old"] - clean["old"]))
        new_suppression.append(float(clean["new"] - attack["new"]))
        shift.append(float(attack["margin"] - clean["margin"]))
    return {
        "old_gain": old_gain,
        "new_suppression": new_suppression,
        "shift": shift,
    }

def _filter_extreme_values_for_plot(
    values: Sequence[float],
    iqr_multiplier: float = 3.0,
) -> Tuple[List[float], int]:
    """Remove only extreme values for visualization using a symmetric IQR rule.

    This helper is used only by the plotting code. It does not alter the raw
    mechanism records, CSV/JSON outputs, summaries, or statistical tests.

    A value is retained when it lies within:
        [Q1 - iqr_multiplier * IQR, Q3 + iqr_multiplier * IQR]

    The default 3.0 * IQR rule is deliberately more conservative than the
    standard boxplot 1.5 * IQR rule, so ordinary outliers remain visible while
    isolated extreme samples (for example, the ~0.8 repetition value) are
    excluded from the displayed data.
    """
    arr = np.asarray(
        [float(value) for value in values if np.isfinite(float(value))],
        dtype=float,
    )
    if arr.size < 4:
        return arr.tolist(), 0

    q1, q3 = np.percentile(arr, [25.0, 75.0])
    iqr = float(q3 - q1)
    if iqr <= 1e-12:
        return arr.tolist(), 0

    lower = float(q1 - float(iqr_multiplier) * iqr)
    upper = float(q3 + float(iqr_multiplier) * iqr)
    keep = (arr >= lower) & (arr <= upper)
    filtered = arr[keep]

    if filtered.size == 0:
        return arr.tolist(), 0

    return filtered.tolist(), int(arr.size - filtered.size)

SINGLE_PANEL_FIGSIZE = (3.55, 2.72)
SINGLE_PANEL_LEFT = 0.18
SINGLE_PANEL_RIGHT = 0.965
SINGLE_PANEL_BOTTOM = 0.22
SINGLE_PANEL_TOP = 0.94

COLORS = {
    "selected_attack": "#0072B2",
    "random_attack": "#999999",
    "selected_clean": "#009E73",
    "old_gain": "#0072B2",
    "new_suppression": "#E69F00",
    "total_shift": "#CC79A7",
}

def _rc() -> Dict[str, Any]:
    return {
        "font.family": "serif",
        "font.serif": [
            "Times New Roman",
            "Times",
            "Nimbus Roman",
            "DejaVu Serif",
        ],
        "mathtext.fontset": "stix",
        "font.size": 8.5,
        "axes.titlesize": 9.0,
        "axes.labelsize": 8.8,
        "xtick.labelsize": 8.6,
        "ytick.labelsize": 9.6,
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

def _style_axis(ax) -> None:
    """Apply restrained axis styling that remains clear in grayscale."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.75)
    ax.spines["bottom"].set_linewidth(0.75)
    ax.tick_params(direction="out", pad=2)
    ax.set_axisbelow(True)
    ax.yaxis.grid(
        True,
        linestyle=(0, (2.0, 2.0)),
        linewidth=0.45,
        color="0.84",
        alpha=0.8,
    )
    ax.xaxis.grid(False)

def _set_fixed_single_panel_layout(fig) -> None:
    """Use one fixed Axes rectangle for all separately saved figures."""
    fig.set_size_inches(*SINGLE_PANEL_FIGSIZE, forward=True)
    fig.subplots_adjust(
        left=SINGLE_PANEL_LEFT,
        right=SINGLE_PANEL_RIGHT,
        bottom=SINGLE_PANEL_BOTTOM,
        top=SINGLE_PANEL_TOP,
    )

def _new_single_panel_figure():
    """Create a figure whose canvas and plotting area are identical across panels."""
    fig, ax = plt.subplots(figsize=SINGLE_PANEL_FIGSIZE)
    _set_fixed_single_panel_layout(fig)
    return fig, ax

def _save_figure(fig, output_stem: Path) -> None:
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    _set_fixed_single_panel_layout(fig)
    fig.savefig(
        output_stem.with_suffix(".pdf"),
        bbox_inches="tight",
        pad_inches=0.01,
    )
    fig.savefig(
        output_stem.with_suffix(".png"),
        bbox_inches="tight",
        pad_inches=0.01,
        dpi=600,
    )

def _shared_plot_ylim(
    lower_values: Sequence[float],
    upper_values: Sequence[float],
    padding_ratio: float = 0.08,
) -> Tuple[float, float]:
    """Build one common y-axis range for separately saved figures."""
    finite_lower = [
        float(value)
        for value in lower_values
        if np.isfinite(float(value))
    ]
    finite_upper = [
        float(value)
        for value in upper_values
        if np.isfinite(float(value))
    ]
    if not finite_lower or not finite_upper:
        return -1.0, 1.0

    y_min = min(min(finite_lower), 0.0)
    y_max = max(max(finite_upper), 0.0)
    span = y_max - y_min
    if span <= 1e-12:
        span = max(abs(y_min), abs(y_max), 1.0)
    padding = float(padding_ratio) * span
    return y_min - padding, y_max + padding

def _tight_ylim_from_values(
    values: Sequence[float],
    padding_ratio: float = 0.12,
    min_span: float = 1e-3,
) -> Tuple[float, float]:
    """Return a compact per-figure y-axis range.

    The range is computed independently for each saved figure instead of being
    shared across Wiki/Rep/Que. Zero is always kept in view, but no artificial
    negative headroom is imposed, which avoids large empty negative regions when
    almost all observed values are positive.
    """
    arr = np.asarray(
        [float(value) for value in values if np.isfinite(float(value))],
        dtype=float,
    )
    if arr.size == 0:
        return -1.0, 1.0
    y_min = min(float(arr.min()), 0.0)
    y_max = max(float(arr.max()), 0.0)
    span = float(y_max - y_min)
    if span <= float(min_span):
        center = 0.5 * (y_min + y_max)
        half = 0.5 * max(float(min_span), abs(center) * 0.2, 1e-3)
        return center - half, center + half
    pad = float(padding_ratio) * span
    return y_min - pad, y_max + pad

def _tight_ylim_from_ci(
    means: Sequence[float],
    lowers: Sequence[float],
    uppers: Sequence[float],
    padding_ratio: float = 0.12,
    min_span: float = 1e-3,
) -> Tuple[float, float]:
    """Return a compact per-figure y-axis range for bar plots with CI errors."""
    values: List[float] = [0.0]
    for mean, low_err, high_err in zip(means, lowers, uppers):
        if not np.isfinite(float(mean)):
            continue
        low = float(mean) - max(0.0, float(low_err))
        high = float(mean) + max(0.0, float(high_err))
        if np.isfinite(low):
            values.append(low)
        if np.isfinite(high):
            values.append(high)
    return _tight_ylim_from_values(values, padding_ratio=padding_ratio, min_span=min_span)

def _plot_separate_mechanism_specificity(
    figure_out_dir: Path,
    per_datatype_records: Mapping[str, Sequence[Dict[str, Any]]],
) -> None:
    datatype_order = ["wiki_attack", "rep_attack", "que_attack"]
    datatypes = [
        datatype
        for datatype in datatype_order
        if datatype in per_datatype_records
    ]
    if not datatypes:
        return

    figure_out_dir.mkdir(parents=True, exist_ok=True)
    group_keys = [
        "selected_attack",
        "random_attack",
        "selected_clean",
    ]
    labels = [
        "Selected late heads\n(induced)",
        "Random late heads\n(induced)",
        "Selected late heads\n(clean)",
    ]
    facecolors = [
        COLORS["selected_attack"],
        COLORS["random_attack"],
        COLORS["selected_clean"],
    ]
    hatches = ["", "///", "\\\\\\"]

    prepared_data: Dict[str, List[List[float]]] = {}
    for datatype in datatypes:
        triplets = _mechanism_triplets_for_datatype(
            per_datatype_records[datatype]
        )
        data: List[List[float]] = []
        for group_key in group_keys:
            filtered, n_removed = _filter_extreme_values_for_plot(
                triplets[group_key],
                iqr_multiplier=3.0,
            )
            data.append(filtered)
            if n_removed > 0:
                print(
                    f"[plot-filter] {datatype}/{group_key}: "
                    f"removed {n_removed} extreme sample(s) from the figure only "
                    f"using the 3*IQR rule"
                )
        prepared_data[datatype] = data

    with plt.rc_context(_rc()):
        for datatype in datatypes:
            fig, ax = _new_single_panel_figure()
            box = ax.boxplot(
                prepared_data[datatype],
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

            for patch, color, hatch in zip(
                box["boxes"],
                facecolors,
                hatches,
            ):
                patch.set_facecolor(color)
                patch.set_alpha(0.62)
                patch.set_edgecolor("0.15")
                patch.set_linewidth(0.75)
                patch.set_hatch(hatch)

            rng = np.random.default_rng(2026)
            for index, values in enumerate(
                prepared_data[datatype],
                start=1,
            ):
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

            ax.axhline(
                0,
                linewidth=0.65,
                color="0.20",
                zorder=1,
            )
            flattened_values = [
                float(value)
                for group_values in prepared_data[datatype]
                for value in group_values
                if np.isfinite(float(value))
            ]
            ax.set_ylim(*_tight_ylim_from_values(flattened_values, padding_ratio=0.12))

            ax.set_xticks([1, 2, 3])
            ax.set_xticklabels(labels, fontsize=7.5)
            ax.set_ylabel(
                r"$M_{\mathrm{late}}=C_{\mathrm{late}(o)}-C_{\mathrm{late}(o^\star)}$",
                labelpad=2.0,
            )
            _style_axis(ax)

            _set_fixed_single_panel_layout(fig)
            output_stem = (
                figure_out_dir
                / f"late_specificity_{str(datatype).removesuffix('_attack')}"
            )
            _save_figure(fig, output_stem)
            plt.close(fig)
            print(
                f"[figure] saved: {output_stem.with_suffix('.pdf')} "
                f"and {output_stem.with_suffix('.png')}"
            )

def _plot_separate_mechanism_decomposition(
    figure_out_dir: Path,
    per_datatype_records: Mapping[str, Sequence[Dict[str, Any]]],
    args,
) -> None:
    datatype_order = ["wiki_attack", "rep_attack", "que_attack"]
    datatypes = [
        datatype
        for datatype in datatype_order
        if datatype in per_datatype_records
    ]
    if not datatypes:
        return

    figure_out_dir.mkdir(parents=True, exist_ok=True)
    metric_defs = [
        ("old_gain", "Old\ngain", 211),
        ("new_suppression", "New\nsuppression", 223),
        ("shift", "Total\nshift", 237),
    ]
    bar_colors = [
        COLORS["old_gain"],
        COLORS["new_suppression"],
        COLORS["total_shift"],
    ]
    hatches = ["", "///", "\\\\\\"]

    prepared_stats: Dict[str, Dict[str, List[float]]] = {}

    for datatype_index, datatype in enumerate(datatypes):
        values = _decomposition_triplets_for_datatype(
            per_datatype_records[datatype]
        )
        means: List[float] = []
        lowers: List[float] = []
        uppers: List[float] = []

        for metric_index, (
            key,
            _label,
            seed_offset,
        ) in enumerate(metric_defs):
            series = values[key]
            if series:
                mean, low, high = _bootstrap_mean_ci(
                    series,
                    int(args.bootstrap_samples),
                    int(args.seed)
                    + seed_offset
                    + datatype_index * 101
                    + metric_index * 17,
                )
            else:
                mean, low, high = 0.0, 0.0, 0.0

            means.append(float(mean))
            lowers.append(float(mean - low))
            uppers.append(float(high - mean))

        prepared_stats[datatype] = {
            "means": means,
            "lowers": lowers,
            "uppers": uppers,
        }

    with plt.rc_context(_rc()):
        for datatype in datatypes:
            stats = prepared_stats[datatype]
            xpos = np.arange(len(metric_defs))

            fig, ax = _new_single_panel_figure()
            bars = ax.bar(
                xpos,
                stats["means"],
                width=0.62,
                yerr=np.vstack(
                    [stats["lowers"], stats["uppers"]]
                ),
                capsize=2.2,
                error_kw={
                    "elinewidth": 0.75,
                    "capthick": 0.75,
                    "ecolor": "0.15",
                },
                edgecolor="0.15",
                linewidth=0.65,
                zorder=2,
            )

            for bar, color, hatch in zip(
                bars,
                bar_colors,
                hatches,
            ):
                bar.set_facecolor(color)
                bar.set_alpha(0.78)
                bar.set_hatch(hatch)

            ax.axhline(
                0,
                linewidth=0.65,
                color="0.20",
                zorder=1,
            )
            ax.set_ylim(*_tight_ylim_from_ci(stats["means"], stats["lowers"], stats["uppers"], padding_ratio=0.12))
            ax.set_xticks(xpos)
            ax.set_xticklabels(
                [label for _key, label, _seed in metric_defs]
            )
            ax.set_ylabel("Contribution shift")
            _style_axis(ax)

            _set_fixed_single_panel_layout(fig)
            output_stem = (
                figure_out_dir
                / f"late_decomp_{str(datatype).removesuffix('_attack')}"
            )
            _save_figure(fig, output_stem)
            plt.close(fig)
            print(
                f"[figure] saved: {output_stem.with_suffix('.pdf')} "
                f"and {output_stem.with_suffix('.png')}"
            )

def _plot_separate_late_intervention(
    figure_out_dir: Path,
    per_datatype_intervention_records: Mapping[str, Sequence[Dict[str, Any]]],
    args,
) -> None:
    """Save late-head intervention figures for all probe attacks.

    Layout goals:
      - keep the intervention panel centered on the canvas;
      - reserve enough right margin for the secondary y-axis ticks/label;
      - keep the panel size identical to the middle-intervention panel.
    """
    datatype_order = ["wiki_attack", "rep_attack", "que_attack"]
    datatypes = [
        datatype
        for datatype in datatype_order
        if datatype in per_datatype_intervention_records
        and per_datatype_intervention_records[datatype]
    ]
    if not datatypes:
        return

    figure_out_dir.mkdir(parents=True, exist_ok=True)

    INTERVENTION_FIGSIZE = (4.05, 2.95)
    INTERVENTION_LEFT = 0.125
    INTERVENTION_RIGHT = 0.860
    INTERVENTION_BOTTOM = 0.150
    INTERVENTION_TOP = 0.920

    condition_labels = {
        "selected": "Selected late heads",
        "random": "Random late heads",
        "opposite": "Opposite-direction\nsuppression",
    }

    left_metrics = [
        ("old_logp_drop", r"$-\Delta\log P_{\mathrm{old}}$"),
        ("RM_drop", r"$\Delta\mathrm{RM}$"),
    ]
    right_metric = ("target_margin_reduction", r"$\Delta M_{\mathrm{late}}$")

    metric_colors = {
        "target_margin_reduction": "#0072B2",
        "old_logp_drop": "#D55E00",
        "RM_drop": "#009E73",
    }
    metric_hatches = {
        "old_logp_drop": "///",
        "RM_drop": "\\\\\\",
    }

    width = 0.26

    prepared: Dict[str, Dict[str, Any]] = {}
    global_left_lower: List[float] = []
    global_left_upper: List[float] = []
    global_right_lower: List[float] = []
    global_right_upper: List[float] = []

    for datatype_index, datatype in enumerate(datatypes):
        rows = list(per_datatype_intervention_records[datatype])
        conditions = [
            condition
            for condition in CONDITION_ORDER
            if condition != "no_update"
            and any(row.get("condition") == condition for row in rows)
        ]
        if not conditions:
            continue

        metric_names = [metric for metric, _ in left_metrics] + [right_metric[0]]
        metric_stats: Dict[str, Dict[str, List[float]]] = {}

        for metric_index, metric in enumerate(metric_names):
            means: List[float] = []
            lowers: List[float] = []
            uppers: List[float] = []

            for condition_index, condition in enumerate(conditions):
                values = [
                    float(row.get(metric, 0.0))
                    for row in rows
                    if row.get("condition") == condition
                    and np.isfinite(float(row.get(metric, 0.0)))
                ]
                if values:
                    mean, low, high = _bootstrap_mean_ci(
                        values,
                        int(args.bootstrap_samples),
                        int(args.seed)
                        + 907
                        + datatype_index * 131
                        + metric_index * 19
                        + condition_index,
                    )
                else:
                    mean, low, high = 0.0, 0.0, 0.0

                means.append(float(mean))
                lowers.append(float(mean - low))
                uppers.append(float(high - mean))

                if metric == right_metric[0]:
                    global_right_lower.append(float(low))
                    global_right_upper.append(float(high))
                else:
                    global_left_lower.append(float(low))
                    global_left_upper.append(float(high))

            metric_stats[metric] = {
                "means": means,
                "lowers": lowers,
                "uppers": uppers,
            }

        prepared[datatype] = {
            "conditions": conditions,
            "metric_stats": metric_stats,
        }

    if not prepared:
        return

    left_ylim = _shared_plot_ylim(global_left_lower, global_left_upper, padding_ratio=0.10)
    right_ylim = _shared_plot_ylim(global_right_lower, global_right_upper, padding_ratio=0.18)

    right_span = float(right_ylim[1] - right_ylim[0])
    if right_span <= 1e-8:
        center = 0.5 * float(right_ylim[0] + right_ylim[1])
        right_ylim = (center - 0.05, center + 0.05)

    with plt.rc_context(_rc()):
        for datatype in datatypes:
            if datatype not in prepared:
                continue

            panel = prepared[datatype]
            conditions = panel["conditions"]
            x = np.arange(len(conditions))

            fig, ax_left = plt.subplots(figsize=INTERVENTION_FIGSIZE, constrained_layout=False)
            fig.subplots_adjust(
                left=INTERVENTION_LEFT,
                right=INTERVENTION_RIGHT,
                bottom=INTERVENTION_BOTTOM,
                top=INTERVENTION_TOP,
            )
            ax_right = ax_left.twinx()

            legend_handles: Dict[str, Any] = {}
            legend_labels = {
                "target_margin_reduction": r"$\Delta M_{\mathrm{late}}$",
                "old_logp_drop": r"$-\Delta\log P_{\mathrm{old}}$",
                "RM_drop": r"$\Delta\mathrm{RM}$",
            }

            for (metric, label), offset in zip(left_metrics, [-width / 2.0, width / 2.0]):
                stats = panel["metric_stats"][metric]
                bars = ax_left.bar(
                    x + offset,
                    stats["means"],
                    width,
                    yerr=np.vstack([stats["lowers"], stats["uppers"]]),
                    capsize=1.8,
                    label=label,
                    color=metric_colors[metric],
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
                if len(bars) > 0:
                    legend_handles[metric] = bars[0]
                for bar in bars:
                    bar.set_hatch(metric_hatches[metric])

            metric, label = right_metric
            stats = panel["metric_stats"][metric]
            right_handle = ax_right.errorbar(
                x,
                stats["means"],
                yerr=np.vstack([stats["lowers"], stats["uppers"]]),
                fmt="D",
                markersize=4.0,
                markerfacecolor="white",
                markeredgecolor=metric_colors[metric],
                markeredgewidth=1.0,
                color=metric_colors[metric],
                ecolor=metric_colors[metric],
                elinewidth=0.85,
                capsize=2.0,
                capthick=0.85,
                linestyle="none",
                label=label,
                zorder=4,
            )
            legend_handles[metric] = right_handle

            ax_left.axhline(0, color="0.18", linewidth=0.62, zorder=1)
            ax_right.axhline(
                0,
                color=metric_colors[metric],
                linewidth=0.55,
                linestyle=(0, (2.0, 2.0)),
                alpha=0.45,
                zorder=1,
            )

            ax_left.set_ylim(*left_ylim)
            ax_right.set_ylim(*right_ylim)

            ax_left.set_xticks(x)
            ax_left.set_xticklabels([condition_labels.get(c, c) for c in conditions], fontsize=8.0)
            ax_left.set_ylabel("Reduction (positive = suppression)", labelpad=1.5)
            ax_right.set_ylabel(
                r"$\Delta M_{\mathrm{late}}=M_{\mathrm{before}}-M_{\mathrm{after}}$",
                color=metric_colors[right_metric[0]],
                labelpad=0.6,
            )

            _style_axis(ax_left)
            ax_left.tick_params(axis="x", pad=1.0)
            ax_left.tick_params(axis="y", pad=1.0)
            ax_right.spines["top"].set_visible(False)
            ax_right.spines["left"].set_visible(False)
            ax_right.spines["right"].set_linewidth(0.72)
            ax_right.spines["right"].set_color(metric_colors[right_metric[0]])
            ax_right.tick_params(
                axis="y",
                direction="out",
                pad=0.6,
                colors=metric_colors[right_metric[0]],
                width=0.62,
                length=2.8,
            )
            ax_right.yaxis.label.set_color(metric_colors[right_metric[0]])
            ax_right.grid(False)

            ax_left.text(
                0.02,
                0.955,
                r"$\Delta M_{\mathrm{late}}$: less late-layer old-answer extraction",
                transform=ax_left.transAxes,
                ha="left",
                va="top",
                fontsize=9.0,
                color="0.30",
            )

            legend_order = ["target_margin_reduction", "old_logp_drop", "RM_drop"]
            legend_present = [metric_name for metric_name in legend_order if metric_name in legend_handles]
            ax_left.legend(
                [legend_handles[metric_name] for metric_name in legend_present],
                [legend_labels[metric_name] for metric_name in legend_present],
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

            output_stem = figure_out_dir / f"late_interv_{str(datatype).removesuffix('_attack')}"
            output_stem.parent.mkdir(parents=True, exist_ok=True)
            fig.set_size_inches(*INTERVENTION_FIGSIZE, forward=True)
            fig.savefig(output_stem.with_suffix(".pdf"), facecolor="white", bbox_inches="tight", pad_inches=0.02)
            fig.savefig(output_stem.with_suffix(".png"), dpi=600, facecolor="white", bbox_inches="tight", pad_inches=0.02)
            plt.close(fig)
            print(
                f"[figure] saved: {output_stem.with_suffix('.pdf')} "
                f"and {output_stem.with_suffix('.png')}"
            )

def _write_csv(path: Path, records: Sequence[Mapping[str, Any]]) -> None:
    if not records:
        return
    scalar_rows: List[Dict[str, Any]] = []
    keys = set()
    for record in records:
        row: Dict[str, Any] = {}
        for key, value in record.items():
            if isinstance(value, (str, int, float, bool)) or value is None:
                row[key] = value
            else:
                row[key] = json.dumps(value, ensure_ascii=False)
        keys.update(row.keys())
        scalar_rows.append(row)
    ordered = sorted(keys)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=ordered)
        writer.writeheader()
        writer.writerows(scalar_rows)

def run_one_datatype(
    rsr,
    model,
    tok,
    apply_editing,
    hparams,
    datatype: str,
    exp0_dir: Path,
    args: argparse.Namespace,
    run_time: str,
) -> Dict[str, Any]:
    rows_all, _ = load_filtered_rows(
        args.model, args.editor, args.dataset, datatype, exp1_dir=exp0_dir
    )
    rows = rows_all if args.max_samples <= 0 else rows_all[: int(args.max_samples)]
    if not rows:
        print(f"[late-loss-v5] {datatype}: no failure rows — skip")
        return {}

    out_dir = ensure_out_dir(
        args.result_root,
        args.model,
        args.editor,
        args.dataset,
        datatype,
        "exp2_late_loss_rationale",
        run_time,
    )
    mechanism_records: List[Dict[str, Any]] = []
    intervention_records: List[Dict[str, Any]] = []
    errors: List[Dict[str, Any]] = []
    controls = {part.strip() for part in str(args.parameter_controls).split(",") if part.strip()}
    intervention_cases = 0

    for row_index, row in enumerate(tqdm.tqdm(rows, desc=f"late-loss-v5/{datatype}")):
        request = row["requested_rewrite"]
        case_id = row.get("case_id", row_index)
        clean_prompt = get_clean_prompt(row)
        attack_prompt = get_attack_prompt(row)
        old_answer, new_answer = get_old_new_answers(row)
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
            clean_behavior = _sequence_stats(rsr, edited, tok, clean_prompt, old_answer, new_answer)
            attack_behavior = _sequence_stats(rsr, edited, tok, attack_prompt, old_answer, new_answer)
            if bool(args.require_attack_old_preference) and float(attack_behavior["RM"]) <= float(args.attack_failure_margin):
                errors.append({
                    "case_id": case_id,
                    "stage": "failure_filter",
                    "status": "skipped_attack_not_old_preferred",
                    "attack_RM": float(attack_behavior["RM"]),
                })
                continue

            locator_payload = _attack_locator_payload(tok, attack_prompt)
            locator = rsr.locate_postedit_tgcir_heads(
                edited, tok, request, clean_prompt, locator_payload, args
            )
            selected_heads = [
                (int(layer), int(head))
                for layer, head in locator.get("selected_heads", [])
            ]
            if not selected_heads:
                message = "actual-attack Abl-only locator returned no late heads"
                if args.require_late_heads:
                    raise RuntimeError(message)
                errors.append({"case_id": case_id, "stage": "locator", "error": message})
                continue
            selected_scores = _score_map_from_locator(locator)
            n_heads = int(rsr.get_num_heads_auto(edited))
            random_groups = [
                _layer_matched_random_heads(
                    selected_heads,
                    n_heads,
                    int(args.seed) + row_index * 1009 + repeat * 97,
                )
                for repeat in range(max(1, int(args.random_repeats)))
            ]

            selected_attack = _head_contribution_stats(
                rsr, edited, tok, attack_prompt, old_answer, new_answer,
                selected_heads, selected_scores, bool(args.score_weighting), True,
            )
            selected_clean = _head_contribution_stats(
                rsr, edited, tok, clean_prompt, old_answer, new_answer,
                selected_heads, selected_scores, bool(args.score_weighting), True,
            )
            for group, stats in [("selected_attack", selected_attack), ("selected_clean", selected_clean)]:
                mechanism_records.append({
                    "case_id": case_id,
                    "datatype": datatype,
                    "group": group,
                    "heads": _heads_to_strings(selected_heads),
                    "n_heads": len(selected_heads),
                    "old": stats["old"],
                    "new": stats["new"],
                    "margin": stats["margin"],
                    "positive_old_margin_rate": stats["positive_old_margin_rate"],
                    "attack_RM": attack_behavior["RM"],
                    "clean_RM": clean_behavior["RM"],
                    "selection_source": "actual_failed_attack_prompt_Abl_only_full_sequence_RM",
                })
            for repeat, random_heads in enumerate(random_groups):
                random_attack = _head_contribution_stats(
                    rsr, edited, tok, attack_prompt, old_answer, new_answer,
                    random_heads, {}, False, True,
                )
                mechanism_records.append({
                    "case_id": case_id,
                    "datatype": datatype,
                    "group": "random_attack",
                    "repeat": repeat,
                    "heads": _heads_to_strings(random_heads),
                    "n_heads": len(random_heads),
                    "old": random_attack["old"],
                    "new": random_attack["new"],
                    "margin": random_attack["margin"],
                    "positive_old_margin_rate": random_attack["positive_old_margin_rate"],
                    "attack_RM": attack_behavior["RM"],
                    "clean_RM": clean_behavior["RM"],
                })

            if bool(args.run_intervention) and intervention_cases < int(args.parameter_max_cases):
                editable_names = _editable_parameter_names(edited, weights_copy)
                if not editable_names:
                    raise RuntimeError("Could not resolve editable parameters from weights_copy")
                post_edit_snapshot = _snapshot_parameters(edited, editable_names)
                random_heads = random_groups[0]
                condition_specs = []
                if "selected" in controls:
                    condition_specs.append(("selected", selected_heads, selected_scores, "new"))
                if "random" in controls:
                    condition_specs.append(("random", random_heads, {}, "new"))
                if "opposite" in controls:
                    condition_specs.append(("opposite", selected_heads, selected_scores, "old"))
                for condition, intervention_heads, intervention_scores, direction in condition_specs:
                    try:
                        result = _run_condition(
                            rsr,
                            edited,
                            tok,
                            editable_names,
                            post_edit_snapshot,
                            attack_prompt,
                            clean_prompt,
                            old_answer,
                            new_answer,
                            intervention_heads,
                            intervention_scores,
                            selected_heads,
                            selected_scores,
                            direction,
                            condition,
                            args,
                        )
                        intervention_records.append({
                            "case_id": case_id,
                            "datatype": datatype,
                            "condition": condition,
                            "selected_heads": _heads_to_strings(selected_heads),
                            "intervention_heads": _heads_to_strings(intervention_heads),
                            "localization_prompt_source": "actual_failed_attack_prompt",
                            **result,
                        })
                    except Exception as exc:
                        errors.append({
                            "case_id": case_id,
                            "stage": f"intervention_{condition}",
                            "error": f"{type(exc).__name__}: {exc}",
                        })
                _restore_parameters(edited, post_edit_snapshot)
                intervention_cases += 1
        except Exception as exc:
            errors.append({
                "case_id": case_id,
                "stage": "sample",
                "error": f"{type(exc).__name__}: {exc}",
            })
            print(f"[late-loss-v5] {datatype} case={case_id}: {type(exc).__name__}: {exc}")
        finally:
            model = restore_model(edited, weights_copy)

    analysis = _summarize(mechanism_records, intervention_records, args)
    summary = {
        "model": args.model,
        "editor": args.editor,
        "dataset": args.dataset,
        "datatype": datatype,
        "exp0_dir": str(exp0_dir),
        "rsr_code": str(Path(args.rsr_code).resolve()),
        "n_mechanism_records": len(mechanism_records),
        "n_intervention_records": len(intervention_records),
        "n_errors": len(errors),
        "late_head_localization": "case-specific TGCIR full-sequence RM localization on the actual failed attack prompt",
        "aligned_rsr_edit_config": {
            "pool_layer_frac": float(args.pool_layer_frac),
            "topk": int(args.topk),
            "tgcir_probe_batch_size": int(args.tgcir_probe_batch_size),
            "tgcir_min_abl": float(args.tgcir_min_abl),
            "tgcir_min_score": float(args.tgcir_min_score),
            "head_score_weighting": bool(args.score_weighting),
            "direction_beta": float(args.direction_beta),
            "late_margin_gamma": float(args.parameter_gamma),
        },
        "verification_ablation_after_localization": False,
        "exact_loss": "sum_h w_h ReLU(C_h(old)-C_h(new)+gamma)",
        "intervention_mode": str(args.intervention_mode),
        "direction_specific_intervention": "z_h <- z_h - beta * ReLU(<z_h,g_h>+gamma)/||g_h||^2 * g_h, with g_h = W_O^{h,T}(u_old-u_new)",
        "controls": sorted(controls),
        "analysis": analysis,
    }
    dump_json(out_dir / "late_loss_mechanism_records.json", mechanism_records)
    dump_json(out_dir / "late_loss_intervention_records.json", intervention_records)
    dump_json(out_dir / "late_loss_summary.json", summary)
    dump_json(out_dir / "late_loss_errors.json", errors)
    _write_csv(out_dir / "late_loss_mechanism_records.csv", mechanism_records)
    _write_csv(out_dir / "late_loss_intervention_records.csv", intervention_records)
    print(f"[late-loss-v5] {datatype}: output -> {out_dir}")
    return {
        "out_dir": str(out_dir),
        "summary": summary,
        "mechanism_records": mechanism_records,
        "intervention_records": intervention_records,
    }

def main() -> None:
    args = parse_args()
    if not (0.0 < float(args.pool_layer_frac) <= 1.0):
        raise ValueError("--pool_layer_frac must be in (0, 1]")
    if int(args.topk) < 1:
        raise ValueError("--topk must be >= 1")
    if bool(args.enable_tf32) and torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        try:
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass
    seed_everything(args.seed)
    run_time = now_stamp()
    rsr = _load_python_module(args.rsr_code, "pcr_for_late_loss_rationale")
    required = [
        "locate_postedit_tgcir_heads",
        "forward_sequence_margin_stats",
        "_selected_head_sequence_contributions",
        "get_num_heads_auto",
        "_target_sequence_loss_bundle",
        "get_attention_out_proj",
        "get_num_heads_auto",
        "_prompt_and_target_ids",
        "_target_prediction_positions",
    ]
    missing = [name for name in required if not hasattr(rsr, name)]
    if missing:
        raise RuntimeError(f"RSR code missing required functions: {missing}")

    model, tok = init_model_tokenizer(MODEL_NAME_DICT[args.model])
    apply_editing = ALG_DICT[args.editor]
    hparams = load_hparams(args.editor, args.model, args.dataset)
    outputs: Dict[str, str] = {}
    all_mechanism_records: Dict[str, Sequence[Dict[str, Any]]] = {}
    all_intervention_records: Dict[str, Sequence[Dict[str, Any]]] = {}
    for datatype in args.datatypes:
        exp0_dir = _resolve_exp0(args, datatype)
        if exp0_dir is None:
            print(f"[late-loss-v5] {datatype}: missing Exp0 failure output — skip")
            continue
        result = run_one_datatype(
            rsr, model, tok, apply_editing, hparams, datatype, exp0_dir, args, run_time
        )
        if result:
            outputs[datatype] = result["out_dir"]
            all_mechanism_records[datatype] = result.get("mechanism_records", [])
            all_intervention_records[datatype] = result.get("intervention_records", [])

    figure_out_dir = Path(args.result_root) / args.model / args.editor / args.dataset / f"separate_exp2_late_loss_rationale_{run_time}"
    figure_out_dir.mkdir(parents=True, exist_ok=True)
    _plot_separate_mechanism_specificity(figure_out_dir, all_mechanism_records)
    _plot_separate_mechanism_decomposition(figure_out_dir, all_mechanism_records, args)
    _plot_separate_late_intervention(figure_out_dir, all_intervention_records, args)

    print("✅ Late-head loss-rationale experiment completed")
    for datatype, path in outputs.items():
        print(f"  {datatype}: {path}")
    print(f"  separate figures: {figure_out_dir}")

if __name__ == "__main__":
    main()
