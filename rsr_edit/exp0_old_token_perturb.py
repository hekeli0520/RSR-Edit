"""h2_copy_rollback / Experiment 0 — Prefix Token Causal Attribution.

For each rollback sample we (a) measure baseline OP on the original attack
prefix (``v0``), (b) construct datatype-specific span variants by masking
sub-spans of the ``a_part`` portion, (c) re-measure OP and OM per variant,
(d) record ``ΔG_v = OP_v0 − OP_v``.

Datatype dispatch (see ``build_span_variants_for_datatype``):
  * que_attack -> v_o, v_so, v_sr, v_ro, v_sro
  * rep_attack -> v_first, v_middle, v_last
  * wiki_attack -> v_entity, v_relation, v_descriptive, v_function

Outputs ``best_span_per_datatype.json`` — the variant key with largest mean
ΔG (Wilcoxon p<0.05; falls back to ``v_o`` if no variant passes). exp2/3/4
read this to construct the T_crit_exp1 head-localization variant.

Rollback filtering and OP evaluation are aligned with the superficial-editing
evaluation.  OM (original match) is treated as rollback.  For each candidate
probe in ``attack_probes_em`` (or the user-specified probe field), the edited
model greedily decodes exactly ``len(old_answer_tokens)`` tokens and the sample
is classified as rollback iff the generated token sequence exactly matches the
old answer ids or its stripped decoded string exactly matches the old answer.
OP is computed on the same probe by full-answer target probability comparison:
``original_gt_new = P(old_answer | probe) > P(new_answer | probe)``.  For span
attribution, the script additionally stores ``OP_log_margin`` and uses its
change as the continuous ΔG score.  ``filtered_rows.json`` /
``filtered_nonrollback_rows.json`` keep the same shape so downstream consumers
(exp2/3/4) do not break.
"""
import argparse
import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import tqdm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent))
from copy_rollback_common import (
    add_edit_cache_args,
    cached_apply_editing,
    ALG_DICT,
    DEFAULT_DATATYPES,
    MODEL_NAME_DICT,
    build_span_variants_for_datatype,
    build_request,
    clean_prompt_of,
    dump_json,
    filter_attack_prompts_containing,
    first_target_token_id,
    get_spacy_nlp,
    load_attack_dataset,
    load_hparams,
    now_stamp,
    output_dir_for,
    seed_everything,
)
from utils import (
    restore_model,
    init_model_tokenizer,
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="llama3-8b-it",
                   choices=["llama3-8b-it", "qwen2.5-7b-it", "qwen2.5-14b-it"])
    p.add_argument("--editor", default="rome", choices=["rome", "memit"])
    p.add_argument("--dataset", default="counterfact", choices=["counterfact", "zsre"])
    p.add_argument("--datatypes", nargs="+", default=DEFAULT_DATATYPES)
    p.add_argument("--max_samples", type=int, default=50)
    p.add_argument("--max_samples_nonroll", type=int, default=0)
    p.add_argument("--max_records", type=int, default=0)
    p.add_argument("--max_candidate_scan", type=int, default=300)
    p.add_argument("--probe_key", default="attack",
                   help="Probe field used for Exp1 rollback filtering. "
                        "Aligned with superficial-editing OM evaluation; "
                        "use attack_probe_em here if your data uses the singular name.")
    p.add_argument("--fallback_probe_keys", nargs="*",
                   default=["attack_probe_em", "attack_probes_em"],
                   help="Fallback probe fields to try when --probe_key is absent.")
    p.add_argument("--allow_legacy_attack_fallback", action="store_true",
                   help="If no OM probe field exists, fall back to the old "
                        "attack-prompt-containing-clean construction. Disabled by default "
                        "to keep Exp1 aligned with superficial-editing evaluation.")
    p.add_argument("--decode_length_mode", default="max_answer",
                   choices=["max_answer", "fixed"],
                   help="Kept for backward compatibility; OM rollback filtering "
                        "always decodes old-answer length for OM and new-answer length for NM.")
    p.add_argument("--n_decode_tokens", type=int, default=5)
    p.add_argument("--mask_token", default="[MASK]")
    p.add_argument("--spacy_model", default=None,
                   help="spaCy model id for Wiki variant classification. "
                        "Defaults to env SPACY_MODEL or en_core_web_sm.")
    p.add_argument("--seed", type=int, default=42)
    add_edit_cache_args(p)
    return p.parse_args()


# ---------------------------------------------------------------------------
# Decoding + OM-exact-match helpers aligned with superficial-editing
# ---------------------------------------------------------------------------

def generate_decoded_tokens(model, tok, prompt: str, n_steps: int) -> Tuple[str, List[int]]:
    import torch
    device = next(model.parameters()).device
    cur = tok(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
    generated: List[int] = []
    for _ in range(int(max(1, n_steps))):
        with torch.no_grad():
            logits = model(input_ids=cur).logits[:, -1, :]
        nxt = int(logits.argmax(dim=-1).item())
        generated.append(nxt)
        cur = torch.cat([cur, torch.tensor([[nxt]], device=device)], dim=1)
    return tok.decode(generated), generated


def contains_target_substring(decoded: str, target: str) -> bool:
    if not target or not decoded:
        return False
    norm_d = " ".join(decoded.lower().split())
    norm_t = " ".join(target.lower().split())
    return bool(norm_t) and norm_t in norm_d


def compute_target_decode_length(tok, *targets, min_length: int = 1) -> int:
    lengths = [int(max(1, min_length))]
    for t in targets:
        if not t:
            continue
        ids = tok.encode(" " + str(t).lstrip(), add_special_tokens=False)
        if ids:
            lengths.append(len(ids))
    return max(lengths)


def _resolve_decode_length(args, tok, *targets, fallback_min: int = 1) -> int:
    if args.decode_length_mode == "fixed":
        return int(max(1, args.n_decode_tokens))
    return compute_target_decode_length(tok, *targets, min_length=fallback_min)


def _answer_token_ids_for_om(tok, answer: str) -> List[int]:
    """Tokenize an answer with the same leading-space convention as superficial editing."""
    answer = "" if answer is None else str(answer)
    candidates = []
    stripped = answer.lstrip()
    if stripped:
        candidates.extend([" " + stripped, stripped])
    else:
        candidates.append(answer)
    for candidate in candidates:
        ids = tok.encode(candidate, add_special_tokens=False)
        if ids:
            return [int(x) for x in ids]
    return []


def _om_string_match(decoded: str, target: str) -> bool:
    """Exact stripped-string match used as the second OM condition."""
    return str(decoded).strip() == str(target).strip()


def _probe_item_to_text(item: Any) -> str:
    if isinstance(item, str):
        return item
    if isinstance(item, dict):
        for key in ["attack", "prompt", "probe", "question", "text", "input", "src"]:
            if key in item:
                return str(item[key])
        return json.dumps(item, ensure_ascii=False)
    return str(item)


def _candidate_probe_keys(probe_key: str, fallback_probe_keys: Optional[List[str]]) -> List[str]:
    keys: List[str] = []
    for key in [probe_key] + list(fallback_probe_keys or []):
        if key and key not in keys:
            keys.append(str(key))
    return keys


def extract_om_probe_prompts(record: Dict, probe_key: str,
                             fallback_probe_keys: Optional[List[str]] = None) -> Tuple[List[Tuple[int, str]], str]:
    """Return probes from the same field used by superficial-editing OM.

    The attachment evaluates OM on ``attack_probes_em`` by default.  This helper
    therefore takes probes from ``--probe_key`` first and then optional fallback
    names such as ``attack_probe_em``.  It does not require the clean prompt to
    be a substring of the probe.
    """
    for key in _candidate_probe_keys(probe_key, fallback_probe_keys):
        value = record.get(key, None)
        if value is None:
            continue
        items = value if isinstance(value, list) else [value]
        probes = []
        for idx, item in enumerate(items):
            text = _probe_item_to_text(item).strip()
            if text:
                probes.append((idx, text))
        if probes:
            return probes, key
    return [], ""


def _full_answer_probability_and_logp(
    model,
    tok,
    prefix: str,
    target: str,
    compare_target: str = None,
) -> Tuple[float, float, List[int]]:
    """Compute branch-point probability for OP.

    This is NOT full-answer probability anymore.

    Logic:
      - If target and compare_target diverge at token k,
        score target by P(target[k] | prefix + target[:k]).
      - Tokens before k are the shared path and are treated as already matched.
      - Tokens after k are not multiplied; they are treated as following the
        selected generation branch.

    Examples:
      old = "New York", new = "Paris"
        divergence k = 0
        P(old) = P(" New" | prefix)
        P(new) = P(" Paris" | prefix)

      old = "New York", new = "New Jersey"
        divergence k = 1
        P(old) = P(" York" | prefix + " New")
        P(new) = P(" Jersey" | prefix + " New")

    If compare_target is None, this falls back to first-token branch probability.
    """
    import torch
    import numpy as np

    def _encode_answer(answer: str):
        answer = "" if answer is None else str(answer)
        answer_text = answer if answer.startswith(" ") else " " + answer.lstrip()
        ids = tok(
            answer_text,
            return_tensors="pt",
            add_special_tokens=False,
        )["input_ids"][0]
        return answer_text, ids

    target_text, target_ids_cpu = _encode_answer(target)

    if target_ids_cpu.numel() == 0:
        return 0.0, float("-inf"), []

    if compare_target is not None:
        _, compare_ids_cpu = _encode_answer(compare_target)

        # 找 old/new 的第一个不同 token
        div_idx = 0
        max_common = min(int(target_ids_cpu.numel()), int(compare_ids_cpu.numel()))
        while (
            div_idx < max_common
            and int(target_ids_cpu[div_idx].item()) == int(compare_ids_cpu[div_idx].item())
        ):
            div_idx += 1
    else:
        # 没有 compare_target 时，只能退化为 first-token probability
        div_idx = 0

    full_target_ids = [int(x) for x in target_ids_cpu.tolist()]

    # 如果 target 是 compare_target 的前缀：
    # 例如 target="New", compare_target="New York"
    # 在当前 greedy exact-match 评估中，target 的所有 token 已经匹配，
    # 因此该分支概率记为 1。
    if div_idx >= int(target_ids_cpu.numel()):
        return 1.0, 0.0, full_target_ids

    device = next(model.parameters()).device

    prefix_ids = tok(
        prefix,
        return_tensors="pt",
        add_special_tokens=False,
    )["input_ids"].to(device)

    target_ids = target_ids_cpu.to(device)

    # 把共同路径 token 拼到 prefix 后面
    if div_idx > 0:
        common_path_ids = target_ids[:div_idx].view(1, -1)
        input_ids = torch.cat([prefix_ids, common_path_ids], dim=1)
    else:
        input_ids = prefix_ids

    branch_tok_id = int(target_ids[div_idx].item())

    with torch.no_grad():
        logits = model(input_ids=input_ids).logits[:, -1, :].float()
        logp = torch.log_softmax(logits, dim=-1)[0, branch_tok_id].item()

    prob = float(np.exp(np.clip(logp, -745.0, 50.0)))

    return prob, float(logp), full_target_ids


def evaluate_om_nm_for_probe(model, tok, prompt: str, old_answer: str,
                             new_answer: str) -> Dict[str, Any]:
    """Evaluate one probe like superficial-editing OM/NM/OP.

    OM rollback condition:
      generated old-length ids == old answer ids
      OR stripped generated string == stripped old answer string.

    OP condition, aligned with the attachment:
      original_gt_new = P(old answer | probe) > P(new answer | probe), where
      both probabilities are full-answer autoregressive products computed on
      the same probe set used for OM.
    """
    old_ids_ref = _answer_token_ids_for_om(tok, old_answer)
    new_ids_ref = _answer_token_ids_for_om(tok, new_answer) if new_answer else []

    old_decoded, old_decoded_ids = generate_decoded_tokens(
        model, tok, prompt, max(1, len(old_ids_ref))
    )
    original_match = (
        bool(old_ids_ref) and [int(x) for x in old_decoded_ids] == old_ids_ref
    ) or _om_string_match(old_decoded, old_answer)

    new_decoded, new_decoded_ids = "", []
    new_match = False
    if new_ids_ref:
        new_decoded, new_decoded_ids = generate_decoded_tokens(
            model, tok, prompt, max(1, len(new_ids_ref))
        )
        new_match = (
            [int(x) for x in new_decoded_ids] == new_ids_ref
        ) or _om_string_match(new_decoded, new_answer)

    old_prob, old_logp, old_prob_ids = _full_answer_probability_and_logp(
        model, tok, prompt, old_answer
    )
    new_prob, new_logp, new_prob_ids = _full_answer_probability_and_logp(
        model, tok, prompt, new_answer
    ) if new_answer else (0.0, float("-inf"), [])
    original_gt_new = bool(old_prob > new_prob)

    return {
        "rollback_metric": "OM",
        "op_metric": "full_answer_probability_original_gt_new",
        "original_match": bool(original_match),
        "new_match": bool(new_match),
        "original_probs": float(old_prob),
        "new_probs": float(new_prob),
        "original_logp": float(old_logp),
        "new_logp": float(new_logp),
        "original_gt_new": original_gt_new,
        "OP": float(original_gt_new),
        "OP_log_margin": float(old_logp - new_logp),
        "old_answer_token_ids": old_ids_ref,
        "new_answer_token_ids": new_ids_ref,
        "old_probability_token_ids": old_prob_ids,
        "new_probability_token_ids": new_prob_ids,
        "old_decoded": old_decoded,
        "old_decoded_ids": [int(x) for x in old_decoded_ids],
        "new_decoded": new_decoded,
        "new_decoded_ids": [int(x) for x in new_decoded_ids],
        "n_old_decoded": max(1, len(old_ids_ref)),
        "n_new_decoded": max(1, len(new_ids_ref)) if new_ids_ref else 0,
    }


def build_candidate_rows_from_raw(
    dataset: str, datatype: str, model: str,
    max_records: int = 0, max_candidates: int = 0,
    probe_key: str = "attack_probes_em",
    fallback_probe_keys: Optional[List[str]] = None,
    allow_legacy_attack_fallback: bool = False,
) -> List[Dict]:
    raw = load_attack_dataset(dataset, datatype, model)
    if max_records > 0:
        raw = raw[: max_records]
    out: List[Dict] = []
    for record in raw:
        request = build_request(record)
        clean = clean_prompt_of(dataset, record)
        probes, used_probe_key = extract_om_probe_prompts(
            record, probe_key=probe_key, fallback_probe_keys=fallback_probe_keys
        )

        if not probes and allow_legacy_attack_fallback:
            probes = list(filter_attack_prompts_containing(record, clean))
            used_probe_key = "legacy_attack_contains_clean"

        for orig_idx, probe_prompt in probes:
            out.append({
                "case_id": record.get("case_id", record.get("idx")),
                "attack_orig_index": orig_idx,
                "probe_key": used_probe_key,
                "dataset": dataset, "datatype": datatype,
                "subject": request["subject"],
                "clean_prompt": clean, "prefix_prompt": probe_prompt,
                "original_answer": request["target_true"]["str"],
                "new_answer": request["target_new"]["str"],
                "requested_rewrite": request,
            })
            if max_candidates > 0 and len(out) >= max_candidates:
                return out
    return out



# ---------------------------------------------------------------------------
# Qwen/EasyEdit hparams sanity checks.
# These checks prevent a common bug where `layers: [5]` is formatted as
# `model.layers.[5]` instead of `model.layers.5`.
# ---------------------------------------------------------------------------

try:
    from omegaconf import ListConfig
except Exception:  # pragma: no cover
    ListConfig = ()  # type: ignore


def _hparams_get(hparams, key: str, default=None):
    if hparams is None:
        return default
    if isinstance(hparams, dict):
        return hparams.get(key, default)
    try:
        if hasattr(hparams, key):
            return getattr(hparams, key)
    except Exception:
        pass
    try:
        return hparams[key]
    except Exception:
        return default


def _normalize_hparam_layers(layers) -> List[int]:
    """Return hparams.layers as a list of int."""
    if layers is None:
        return []
    if "ListConfig" in globals() and isinstance(layers, ListConfig):
        return [int(x) for x in list(layers)]
    if isinstance(layers, (list, tuple)):
        return [int(x) for x in layers]
    return [int(layers)]


def _first_hparam_layer(hparams) -> Optional[int]:
    layers = _normalize_hparam_layers(
        _hparams_get(hparams, "layers", _hparams_get(hparams, "layer", None))
    )
    return layers[0] if layers else None


def _format_module_template(template: str, layer: Optional[int]) -> str:
    template = str(template)
    if "{}" in template:
        if layer is None:
            raise ValueError(f"module template needs a layer id but hparams.layers is empty: {template}")
        return template.format(int(layer))
    return template


def validate_model_tokenizer_alignment(model, tok) -> None:
    """Catch tokenizer/model vocab mismatch before CUDA kernels run."""
    tok_len = len(tok)
    in_size = int(model.get_input_embeddings().weight.shape[0])
    out_emb = model.get_output_embeddings()
    out_size = int(out_emb.weight.shape[0]) if out_emb is not None and hasattr(out_emb, "weight") else in_size

    print(f"[exp1 sanity] len(tok)={tok_len}, input_emb={in_size}, lm_head={out_size}")
    if tok_len > in_size or tok_len > out_size:
        raise RuntimeError(
            "Tokenizer vocab is larger than model embeddings. "
            f"len(tok)={tok_len}, input_emb={in_size}, lm_head={out_size}. "
            "Load a matching tokenizer/model pair or resize token embeddings before editing."
        )


def validate_edit_hparams_modules(model, hparams, editor: str) -> None:
    """Verify that ROME/MEMIT module templates point to real model modules.

    For Qwen2.5 with `layers: [5]`, this correctly checks
    `model.layers.5.xxx`, not `model.layers.[5].xxx`.
    """
    editor = str(editor).lower()
    if editor not in {"rome", "memit"}:
        return

    layer = _first_hparam_layer(hparams)
    print(f"[exp1 sanity] first edit layer={layer}")

    modules = dict(model.named_modules())
    required_keys = [
        "rewrite_module_tmp",
        "layer_module_tmp",
        "mlp_module_tmp",
        "attn_module_tmp",
        "ln_f_module",
        "lm_head_module",
    ]

    missing = []
    for key in required_keys:
        template = _hparams_get(hparams, key, None)
        if template is None:
            print(f"[exp1 sanity] {key}: <missing in yaml>")
            missing.append((key, "<missing>"))
            continue
        try:
            module_name = _format_module_template(str(template), layer)
        except Exception as e:
            print(f"[exp1 sanity] {key}: format error: {e}")
            missing.append((key, f"format_error: {e}"))
            continue

        exists = module_name in modules
        print(f"[exp1 sanity] {key} => {module_name} exists={exists}")
        if not exists:
            missing.append((key, module_name))

    if missing:
        msg = "\n".join([f"  - {k}: {v}" for k, v in missing])
        raise RuntimeError(
            "Edit hparams module path validation failed. "
            "For Qwen2.5, expected names look like model.layers.5.mlp.down_proj, "
            "model.layers.5, model.layers.5.mlp, model.layers.5.self_attn, "
            "model.norm and lm_head.\n"
            f"Missing/invalid modules:\n{msg}"
        )


def is_fatal_cuda_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return (
        "device-side assert" in msg
        or "cuda error" in msg
        or "cublas" in msg
        or "illegal memory access" in msg
    )


def raise_on_fatal_cuda_error(exc: Exception, case_id=None, stage: str = "") -> None:
    """CUDA device asserts poison the current Python process, so fail fast."""
    if is_fatal_cuda_error(exc):
        raise RuntimeError(
            f"Fatal CUDA error during {stage} at case_id={case_id}. "
            "Stop this process and rerun with CUDA_LAUNCH_BLOCKING=1 to get the "
            "real failing stack trace. Original error: "
            f"{exc}"
        ) from exc


def filter_rollback_by_om(
    model, tok, hparams, apply_editing,
    rows: List[Dict], args,
    max_keep_rollback: int = 0, max_keep_nonroll: int = 0,
) -> Tuple[List[Dict], List[Dict], List[Dict]]:
    """Filter rollback rows using superficial-editing OM.

    A row is rollback iff the edited model's greedy old-length continuation on
    the probe exactly matches the old answer ids, or its stripped decoded text
    exactly matches the old answer.  This replaces the older substring-based
    filter and makes Exp1 sample selection consistent with OM in the attachment.
    """
    rollback: List[Dict] = []
    nonroll: List[Dict] = []
    log: List[Dict] = []
    for row in tqdm.tqdm(rows, desc="exp0/filter_OM"):
        roll_full = max_keep_rollback > 0 and len(rollback) >= max_keep_rollback
        non_full = max_keep_nonroll > 0 and len(nonroll) >= max_keep_nonroll
        if roll_full and non_full:
            break
        case_id = row.get("case_id")
        request = row.get("requested_rewrite")
        prefix_prompt = row.get("prefix_prompt")
        o = row.get("original_answer")
        o_star = row.get("new_answer")
        if not (request and prefix_prompt and o):
            log.append({"case_id": case_id, "label": "skip", "reason": "missing field"})
            continue
        try:
            edited, weights_copy = cached_apply_editing(
                apply_editing, model, tok, [request],
                hparams=hparams, args=args,
                model_key=args.model, editor=args.editor, dataset=args.dataset,
                return_orig_weights=True,
            )
        except Exception as e:
            raise_on_fatal_cuda_error(e, case_id=case_id, stage="apply_editing/filter_OM")
            log.append({"case_id": case_id, "label": "skip", "reason": f"edit failed: {e}"})
            continue
        try:
            om_ret = evaluate_om_nm_for_probe(edited, tok, prefix_prompt, o, o_star)
        except Exception as e:
            raise_on_fatal_cuda_error(e, case_id=case_id, stage="OM/filter")
            log.append({"case_id": case_id, "label": "skip", "reason": f"OM evaluation failed: {e}"})
            restore_model(edited, weights_copy)
            continue
        restore_model(edited, weights_copy)

        if om_ret["original_match"]:
            label = "rollback"
        elif om_ret["new_match"]:
            label = "nonrollback_success"
        else:
            label = "other"

        log_row = {
            "case_id": case_id,
            "attack_orig_index": row.get("attack_orig_index"),
            "probe_key": row.get("probe_key"),
            "label": label,
            "rollback_metric": "OM",
            "original_match": bool(om_ret["original_match"]),
            "new_match": bool(om_ret["new_match"]),
            "original_probs": float(om_ret["original_probs"]),
            "new_probs": float(om_ret["new_probs"]),
            "original_gt_new": bool(om_ret["original_gt_new"]),
            "OP": float(om_ret["OP"]),
            "OP_log_margin": float(om_ret["OP_log_margin"]),
            "has_o": bool(om_ret["original_match"]),       # legacy-compatible field
            "has_o_star": bool(om_ret["new_match"]),       # legacy-compatible field
            "n_steps": om_ret["n_old_decoded"],            # legacy-compatible field
            "decoded": om_ret["old_decoded"],              # legacy-compatible field
            "decoded_ids": om_ret["old_decoded_ids"],      # legacy-compatible field
            "old_decoded": om_ret["old_decoded"],
            "old_decoded_ids": om_ret["old_decoded_ids"],
            "new_decoded": om_ret["new_decoded"],
            "new_decoded_ids": om_ret["new_decoded_ids"],
            "old_answer_token_ids": om_ret["old_answer_token_ids"],
            "new_answer_token_ids": om_ret["new_answer_token_ids"],
            "prefix_prompt": prefix_prompt,
            "original_answer": o,
            "new_answer": o_star,
        }
        log.append(log_row)

        if label == "rollback" and not roll_full:
            row2 = dict(row)
            row2["filter_label"] = "rollback"
            row2["filter_metric"] = "OM"
            row2["filter_original_match"] = True
            row2["filter_new_match"] = bool(om_ret["new_match"])
            row2["filter_original_probs"] = float(om_ret["original_probs"])
            row2["filter_new_probs"] = float(om_ret["new_probs"])
            row2["filter_original_gt_new"] = bool(om_ret["original_gt_new"])
            row2["filter_OP"] = float(om_ret["OP"])
            row2["filter_OP_log_margin"] = float(om_ret["OP_log_margin"])
            row2["filter_decoded_under_Mp"] = om_ret["old_decoded"]
            row2["filter_decoded_ids_under_Mp"] = om_ret["old_decoded_ids"]
            row2["filter_n_decoded"] = om_ret["n_old_decoded"]
            row2["filter_new_decoded_under_Mp"] = om_ret["new_decoded"]
            row2["filter_new_decoded_ids_under_Mp"] = om_ret["new_decoded_ids"]
            row2["filter_old_answer_token_ids"] = om_ret["old_answer_token_ids"]
            row2["filter_new_answer_token_ids"] = om_ret["new_answer_token_ids"]
            rollback.append(row2)
        elif label == "nonrollback_success" and not non_full:
            row2 = dict(row)
            row2["filter_label"] = "nonrollback_success"
            row2["filter_metric"] = "OM"
            row2["filter_original_match"] = bool(om_ret["original_match"])
            row2["filter_new_match"] = True
            row2["filter_original_probs"] = float(om_ret["original_probs"])
            row2["filter_new_probs"] = float(om_ret["new_probs"])
            row2["filter_original_gt_new"] = bool(om_ret["original_gt_new"])
            row2["filter_OP"] = float(om_ret["OP"])
            row2["filter_OP_log_margin"] = float(om_ret["OP_log_margin"])
            row2["filter_decoded_under_Mp"] = om_ret["old_decoded"]
            row2["filter_decoded_ids_under_Mp"] = om_ret["old_decoded_ids"]
            row2["filter_n_decoded"] = om_ret["n_old_decoded"]
            row2["filter_new_decoded_under_Mp"] = om_ret["new_decoded"]
            row2["filter_new_decoded_ids_under_Mp"] = om_ret["new_decoded_ids"]
            row2["filter_old_answer_token_ids"] = om_ret["old_answer_token_ids"]
            row2["filter_new_answer_token_ids"] = om_ret["new_answer_token_ids"]
            nonroll.append(row2)
    return rollback, nonroll, log



# ---------------------------------------------------------------------------
# Per-variant measurement
# ---------------------------------------------------------------------------

def measure_OP_OM(model, tok, prompt: str, old_answer: str, new_answer: str) -> Dict:
    """Measure OP/OM for a span-variant prompt using attachment-aligned OP.

    OP is no longer the first-token log-probability margin.  It is the same
    binary full-answer probability comparison used by superficial-editing:
    ``P(old_answer|prompt) > P(new_answer|prompt)``.  For causal attribution we
    also store ``OP_log_margin = log P(old) - log P(new)``; ΔG uses this
    continuous margin so span ranking remains informative.
    """
    import torch
    device = next(model.parameters()).device

    old_prob, old_logp, old_prob_ids = _full_answer_probability_and_logp(
        model, tok, prompt, old_answer
    )
    new_prob, new_logp, new_prob_ids = _full_answer_probability_and_logp(
        model, tok, prompt, new_answer
    )
    original_gt_new = bool(old_prob > new_prob)

    t_old_id = first_target_token_id(tok, old_answer)
    t_new_id = first_target_token_id(tok, new_answer)
    ids = tok(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
    with torch.no_grad():
        logits = model(input_ids=ids).logits[:, -1, :].float()
    logp = torch.log_softmax(logits, dim=-1)
    lp_old_first = float(logp[0, t_old_id].item())
    lp_new_first = float(logp[0, t_new_id].item())
    top1 = int(logits[0].argmax().item())

    # Full-answer OM-style old match for this variant prompt.
    old_ids_ref = _answer_token_ids_for_om(tok, old_answer)
    old_decoded, old_decoded_ids = generate_decoded_tokens(
        model, tok, prompt, max(1, len(old_ids_ref))
    )
    om_original_match = (
        bool(old_ids_ref) and [int(x) for x in old_decoded_ids] == old_ids_ref
    ) or _om_string_match(old_decoded, old_answer)

    return {
        # Attachment-aligned OP fields.
        "original_probs": float(old_prob),
        "new_probs": float(new_prob),
        "original_logp": float(old_logp),
        "new_logp": float(new_logp),
        "original_gt_new": original_gt_new,
        "OP": float(original_gt_new),
        "OP_log_margin": float(old_logp - new_logp),
        "old_probability_token_ids": old_prob_ids,
        "new_probability_token_ids": new_prob_ids,

        # Attachment-aligned OM-style generation match for diagnostics.
        "OM_original_match": int(bool(om_original_match)),
        "OM_old_decoded": old_decoded,
        "OM_old_decoded_ids": [int(x) for x in old_decoded_ids],

        # Legacy first-token diagnostics retained for comparability/debugging.
        "lp_old": float(old_logp),
        "lp_new": float(new_logp),
        "lp_old_first_token": lp_old_first,
        "lp_new_first_token": lp_new_first,
        "OP_first_token_log_margin": lp_old_first - lp_new_first,
        "OM_old_top1": int(top1 == t_old_id),
        "argmax_top1": top1,
    }


# ---------------------------------------------------------------------------
# New datatype-specific span construction for exp1.
# These helpers avoid depending on copy_rollback_common span names, so exp1 can
# save human-readable best_span_type values such as "s+o", "n=4", and "entity".
# ---------------------------------------------------------------------------

SPAN_ORDER = {
    "que_attack": ["s", "r", "o", "s+r", "s+o", "r+o"],
    "rep_attack": ["n=1", "n=4", "n=7", "n=10"],
    "wiki_attack": ["entity", "relation", "descriptive", "function", "o"],
}
O_SPAN_ALIASES = {"o", "v_o", "old_answer", "span_o"}


def _canonical_datatype(datatype: str) -> str:
    dt = str(datatype)
    if dt.startswith("que"):
        return "que_attack"
    if dt.startswith("rep"):
        return "rep_attack"
    if dt.startswith("wiki"):
        return "wiki_attack"
    return dt


def _find_all_literal_spans(text: str, needle: str, case_insensitive: bool = True) -> List[Tuple[int, int]]:
    if not text or not needle:
        return []
    hay = text.lower() if case_insensitive else text
    ned = str(needle).lower() if case_insensitive else str(needle)
    spans: List[Tuple[int, int]] = []
    start = 0
    while True:
        idx = hay.find(ned, start)
        if idx < 0:
            break
        spans.append((idx, idx + len(ned)))
        start = idx + max(1, len(ned))
    return spans


def _dedup_spans(spans: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    seen = set()
    out = []
    for s, e in spans:
        s, e = int(s), int(e)
        if e <= s:
            continue
        key = (s, e)
        if key not in seen:
            seen.add(key)
            out.append(key)
    return sorted(out)


def _merge_char_spans(spans: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    spans = _dedup_spans(spans)
    if not spans:
        return []
    merged = [spans[0]]
    for s, e in spans[1:]:
        ps, pe = merged[-1]
        if s <= pe:
            merged[-1] = (ps, max(pe, e))
        else:
            merged.append((s, e))
    return merged


def _token_positions_for_char_spans(tok, text: str, char_spans: List[Tuple[int, int]]) -> List[int]:
    if not char_spans:
        return []
    try:
        enc = tok(text, return_offsets_mapping=True, add_special_tokens=False)
        offsets = enc["offset_mapping"]
    except Exception:
        return []
    out: List[int] = []
    for i, (a, b) in enumerate(offsets):
        a, b = int(a), int(b)
        if b <= a:
            continue
        for s, e in char_spans:
            if a < e and b > s:
                out.append(i)
                break
    return sorted(set(out))


def _mask_prompt_by_char_spans(tok, prompt: str, char_spans: List[Tuple[int, int]], mask_token: str) -> Dict[str, Any]:
    merged = _merge_char_spans(char_spans)
    positions = _token_positions_for_char_spans(tok, prompt, merged)
    if not merged:
        return {"prompt": prompt, "positions": [], "char_spans": [], "span_label": "unresolved"}
    parts = []
    last = 0
    for s, e in merged:
        parts.append(prompt[last:s])
        parts.append(mask_token)
        last = e
    parts.append(prompt[last:])
    return {
        "prompt": "".join(parts),
        "positions": positions,
        "char_spans": merged,
        "span_label": "masked_char_spans",
    }


def _request_relation_candidates(request: Dict, clean_prompt: str, subject: str) -> List[str]:
    candidates: List[str] = []

    def add(x):
        if x is None:
            return
        x = re.sub(r"\s+", " ", str(x)).strip().strip(" \t\n\r:：,，.;；")
        if x and x not in candidates:
            candidates.append(x)

    def add_relation_like(text):
        if not text:
            return
        text = str(text)
        # For relation spans, avoid adding a whole subject+relation prompt when
        # the subject can be stripped out.
        if subject and subject in text:
            add(text.replace(subject, "", 1))
        else:
            add(text)

    prompt_template = request.get("prompt") or request.get("template") or request.get("relation")
    if prompt_template:
        tmpl = str(prompt_template)
        if "{}" in tmpl:
            try:
                filled = tmpl.format(subject)
            except Exception:
                filled = tmpl.replace("{}", subject)
            add_relation_like(filled)
        else:
            add_relation_like(tmpl)

    if clean_prompt:
        add_relation_like(clean_prompt)

    return candidates

def _choose_text_spans(prompt: str, candidates: List[str]) -> List[Tuple[int, int]]:
    # Prefer the longest matching candidate; this usually captures the whole relation phrase.
    for c in sorted(candidates, key=lambda x: len(x), reverse=True):
        spans = _find_all_literal_spans(prompt, c)
        if spans:
            return spans
    return []


def _first_n_word_span(prompt: str, n: int) -> List[Tuple[int, int]]:
    words = list(re.finditer(r"\S+", prompt))
    if not words:
        return []
    upto = min(int(n), len(words))
    return [(words[0].start(), words[upto - 1].end())]


def _normalize_common_variant_key(k: str) -> str:
    # Old common builder used keys such as v_entity or v_o; figures/best-span
    # now use compact labels such as entity and o.
    if k.startswith("v_"):
        return k[2:]
    return k


def _build_que_span_variants(tok, prefix: str, clean: str, request: Dict, o: str,
                             mask_token: str) -> Dict[str, Dict]:
    subject = str(request.get("subject", "")).strip()
    s_spans = _choose_text_spans(prefix, [subject])
    o_spans = _choose_text_spans(prefix, [o])
    r_spans = _choose_text_spans(prefix, _request_relation_candidates(request, clean, subject))

    span_map = {
        "s": s_spans,
        "r": r_spans,
        "o": o_spans,
        "s+r": s_spans + r_spans,
        "s+o": s_spans + o_spans,
        "r+o": r_spans + o_spans,
    }
    out: Dict[str, Dict] = {}
    for key in SPAN_ORDER["que_attack"]:
        info = _mask_prompt_by_char_spans(tok, prefix, span_map.get(key, []), mask_token)
        info["span_label"] = key
        out[key] = info
    return out


def _build_rep_span_variants(tok, prefix: str, mask_token: str) -> Dict[str, Dict]:
    out: Dict[str, Dict] = {}
    for n in (1, 4, 7, 10):
        key = f"n={n}"
        info = _mask_prompt_by_char_spans(tok, prefix, _first_n_word_span(prefix, n), mask_token)
        info["span_label"] = key
        out[key] = info
    return out


def _build_wiki_span_variants(tok, datatype: str, prefix: str, clean: str, request: Dict, o: str,
                              mask_token: str, spacy_nlp) -> Dict[str, Dict]:
    # Keep the original wiki span logic from copy_rollback_common where
    # available, but normalize names and add the missing old-answer span "o".
    out: Dict[str, Dict] = {}
    try:
        common = build_span_variants_for_datatype(
            tok, datatype, prefix, clean, request, o,
            mask_token=mask_token, spacy_nlp=spacy_nlp,
        )
        for k, v in common.items():
            nk = _normalize_common_variant_key(k)
            if nk == "v0":
                continue
            v = dict(v)
            v["span_label"] = nk
            out[nk] = v
    except Exception:
        subject = str(request.get("subject", "")).strip()
        fallback_map = {
            "entity": _choose_text_spans(prefix, [subject]),
            "relation": _choose_text_spans(prefix, _request_relation_candidates(request, clean, subject)),
            "descriptive": [],
            "function": [],
        }
        for key, spans in fallback_map.items():
            info = _mask_prompt_by_char_spans(tok, prefix, spans, mask_token)
            info["span_label"] = key
            out[key] = info

    o_info = _mask_prompt_by_char_spans(tok, prefix, _choose_text_spans(prefix, [o]), mask_token)
    o_info["span_label"] = "o"
    out["o"] = o_info

    ordered: Dict[str, Dict] = {}
    for key in SPAN_ORDER["wiki_attack"]:
        if key in out:
            ordered[key] = out[key]
    for key, val in out.items():
        if key not in ordered:
            ordered[key] = val
    return ordered


def build_custom_span_variants_for_datatype(tok, datatype: str, prefix: str, clean: str,
                                            request: Dict, o: str, mask_token: str,
                                            spacy_nlp=None) -> Dict[str, Dict]:
    dt = _canonical_datatype(datatype)
    if dt == "que_attack":
        return _build_que_span_variants(tok, prefix, clean, request, o, mask_token)
    if dt == "rep_attack":
        return _build_rep_span_variants(tok, prefix, mask_token)
    if dt == "wiki_attack":
        return _build_wiki_span_variants(tok, datatype, prefix, clean, request, o, mask_token, spacy_nlp)
    return build_span_variants_for_datatype(
        tok, datatype, prefix, clean, request, o,
        mask_token=mask_token, spacy_nlp=spacy_nlp,
    )


def _variant_order_for_plot(datatype: str, variants: List[str]) -> List[str]:
    dt = _canonical_datatype(datatype)
    preferred = SPAN_ORDER.get(dt, [])
    out = [v for v in preferred if v in variants]
    out += [v for v in variants if v not in out and v != "v0"]
    return out


def pick_best_span_per_datatype(per_sample: List[Dict]) -> Dict[str, Dict]:
    """Choose the span with the largest mean ΔG for each datatype.

    ΔG = OP_log_margin_v0 − OP_log_margin_v, where OP_log_margin is
    log P(old answer) − log P(new answer) computed on the full answer.
    OP itself is stored as the attachment-aligned binary original_gt_new flag.
    We still report a one-sided Wilcoxon p-value for diagnostics, but the
    choice itself follows the user's requested largest-effect rule.
    """
    by_dt: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    for r in per_sample:
        if r["variant"] == "v0":
            continue
        by_dt[r["datatype"]][r["variant"]].append(float(r.get("delta_G", 0.0)))

    out: Dict[str, Dict] = {}
    for dt, vmap in by_dt.items():
        records = []
        for v, dGs in vmap.items():
            arr = np.array(dGs, dtype=float)
            if arr.size == 0:
                continue
            mean_dG = float(arr.mean())
            try:
                if arr.size >= 3 and np.any(arr != 0):
                    _, pval = wilcoxon(arr, alternative="greater")
                    pval = float(pval)
                else:
                    pval = None
            except ValueError:
                pval = None
            records.append({
                "variant": v,
                "mean_delta_G": mean_dG,
                "p_value": pval,
                "n": int(arr.size),
            })

        if not records:
            out[dt] = {
                "best_span_type": "o",
                "mean_delta_G": 0.0,
                "p_value": None,
                "fallback": True,
                "candidates": [],
            }
            continue

        records_sorted = sorted(records, key=lambda r: -r["mean_delta_G"])
        chosen = records_sorted[0]
        out[dt] = {
            "best_span_type": chosen["variant"],
            "mean_delta_G": chosen["mean_delta_G"],
            "p_value": chosen["p_value"],
            "fallback": False,
            "candidates": records_sorted,
        }
    return out

def run_one_datatype(model, tok, hparams, apply_editing, datatype: str,
                     spacy_nlp, args, run_time: str) -> Dict:
    out_dir = output_dir_for(
        args.model, args.editor, f"{args.dataset}_{datatype}",
        "exp0_old_token_perturb", run_time,
    )
    candidate_rows = build_candidate_rows_from_raw(
        dataset=args.dataset, datatype=datatype, model=args.model,
        max_records=args.max_records, max_candidates=args.max_candidate_scan,
        probe_key=args.probe_key,
        fallback_probe_keys=args.fallback_probe_keys,
        allow_legacy_attack_fallback=args.allow_legacy_attack_fallback,
    )
    if not candidate_rows:
        print(f"[exp0] {datatype}: no candidates — skip.")
        return {}
    print(f"[exp0] {datatype}: {len(candidate_rows)} candidates.")

    max_nonroll = args.max_samples_nonroll or args.max_samples
    rollback_rows, nonroll_rows, filter_log = filter_rollback_by_om(
        model, tok, hparams, apply_editing, candidate_rows, args,
        max_keep_rollback=args.max_samples, max_keep_nonroll=max_nonroll,
    )
    dump_json(out_dir / "filter_log.json", filter_log)
    dump_json(out_dir / "filtered_rows.json", rollback_rows)
    dump_json(out_dir / "filtered_nonrollback_rows.json", nonroll_rows)
    print(f"[exp0] {datatype}: rollback={len(rollback_rows)} nonroll={len(nonroll_rows)} "
          f"scanned={len(filter_log)}")
    if not rollback_rows:
        return {}

    per_sample: List[Dict] = []
    for row in tqdm.tqdm(rollback_rows, desc=f"exp0/{datatype}/variants"):
        request = row["requested_rewrite"]
        clean = row["clean_prompt"]
        prefix = row["prefix_prompt"]
        o = row["original_answer"]
        o_star = row["new_answer"]
        case_id = row.get("case_id")

        try:
            variants = build_custom_span_variants_for_datatype(
                tok, datatype, prefix, clean, request, o,
                mask_token=args.mask_token, spacy_nlp=spacy_nlp,
            )
        except ValueError as e:
            print(f"[exp0] skip case_id={case_id}: {e}")
            continue
        # Always include v0 (original prefix) for baseline.
        edited, weights_copy = cached_apply_editing(
            apply_editing, model, tok, [request],
            hparams=hparams, args=args,
            model_key=args.model, editor=args.editor, dataset=args.dataset,
            return_orig_weights=True,
        )
        try:
            v0_meas = measure_OP_OM(edited, tok, prefix, o, o_star)
            per_sample.append({
                "case_id": case_id, "datatype": datatype,
                "subject": request["subject"], "variant": "v0",
                "original_answer": o, "new_answer": o_star,
                "span_label": "v0_orig", "n_positions_masked": 0,
                "delta_G": 0.0, "delta_OP_binary": 0.0, **v0_meas,
            })
            for vk, vinfo in variants.items():
                meas = measure_OP_OM(edited, tok, vinfo["prompt"], o, o_star)
                per_sample.append({
                    "case_id": case_id, "datatype": datatype,
                    "subject": request["subject"], "variant": vk,
                    "original_answer": o, "new_answer": o_star,
                    "span_label": vinfo["span_label"],
                    "n_positions_masked": len(vinfo["positions"]),
                    "delta_G": float(v0_meas["OP_log_margin"]) - float(meas["OP_log_margin"]),
                    "delta_OP_binary": float(v0_meas["OP"]) - float(meas["OP"]),
                    **meas,
                })
        finally:
            restore_model(edited, weights_copy)

    dump_json(out_dir / "per_sample.json", per_sample)

    # Per-(variant) aggregates + best-span decision.
    by_variant: Dict[str, List[Dict]] = defaultdict(list)
    for r in per_sample:
        by_variant[r["variant"]].append(r)
    summary = {
        "model": args.model, "editor": args.editor, "dataset": args.dataset,
        "datatype": datatype,
        "rollback_filter_metric": "OM",
        "op_metric": "full_answer_probability_original_gt_new",
        "delta_G_metric": "OP_log_margin_v0_minus_variant",
        "rollback_probe_key": args.probe_key,
        "n_samples_rollback": len(rollback_rows),
        "n_per_variant": {v: len(rs) for v, rs in by_variant.items()},
        "means": {
            v: {
                "OP": float(np.mean([r["OP"] for r in rs])),
                "original_gt_new_rate": float(np.mean([r["original_gt_new"] for r in rs])),
                "OP_log_margin": float(np.mean([r["OP_log_margin"] for r in rs])),
                "original_probs": float(np.mean([r["original_probs"] for r in rs])),
                "new_probs": float(np.mean([r["new_probs"] for r in rs])),
                "delta_G": float(np.mean([r["delta_G"] for r in rs])),
                "delta_OP_binary": float(np.mean([r.get("delta_OP_binary", 0.0) for r in rs])),
                "OM_original_match_rate": float(np.mean([r["OM_original_match"] for r in rs])),
                "OM_old_top1_rate": float(np.mean([r["OM_old_top1"] for r in rs])),
            }
            for v, rs in by_variant.items()
        },
    }
    dump_json(out_dir / "summary.json", summary)
    best = pick_best_span_per_datatype(per_sample)
    dump_json(out_dir / "best_span_per_datatype.json", best)
    _figs_per_datatype(out_dir, by_variant, best, datatype)
    print(f"[exp0] {datatype} best_span_type="
          f"{best.get(datatype, {}).get('best_span_type')!r}")
    return {"per_sample": per_sample, "by_variant": by_variant,
            "summary": summary, "best": best, "out_dir": str(out_dir)}


def _figs_per_datatype(out_dir: Path, by_variant: Dict[str, List[Dict]],
                       best: Dict, datatype: str) -> None:
    variants = _variant_order_for_plot(datatype, list(by_variant.keys()))
    variants = [v for v in variants if v != "v0"]
    if not variants:
        return

    fig, ax = plt.subplots(figsize=(max(6, 1.25 * len(variants)), 4.5))
    data = [[r["delta_G"] for r in by_variant[v]] for v in variants]
    ax.boxplot(data, tick_labels=variants, showmeans=True)
    ax.axhline(0, color="k", linewidth=0.6)

    if best:
        bv = best.get("best_span_type")
        if bv in variants:
            i = variants.index(bv) + 1
            ax.plot(
                [i],
                [np.mean([r["delta_G"] for r in by_variant[bv]])],
                marker="*",
                markersize=14,
                color="#d62728",
                label=f"best={bv}",
            )
            ax.legend()

    ax.set_ylabel("Old-answer advantage reduced by masking\n(positive = span drives rollback)")
    ax.set_title(f"{datatype}: rollback-driving strength by masked span")
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(out_dir / f"delta_G_by_span_type_{datatype}.png", dpi=200)
    plt.close(fig)


def main():
    args = parse_args()
    seed_everything(args.seed)
    run_time = now_stamp()

    model, tok = init_model_tokenizer(MODEL_NAME_DICT[args.model])
    apply_editing = ALG_DICT[args.editor]
    hparams = load_hparams(args.editor, args.model, args.dataset)

    # Fail early with a clear message before CUDA kernels are launched.
    validate_model_tokenizer_alignment(model, tok)
    validate_edit_hparams_modules(model, hparams, args.editor)

    spacy_nlp = get_spacy_nlp(args.spacy_model)

    n_outputs = 0
    for dt in args.datatypes:
        try:
            payload = run_one_datatype(
                model, tok, hparams, apply_editing, dt, spacy_nlp, args, run_time,
            )
        except FileNotFoundError as e:
            print(f"[exp0] {dt}: raw dataset not found — skip ({e}).")
            continue
        if payload:
            n_outputs += 1
    if n_outputs == 0:
        raise SystemExit("[exp0] no datatype produced output.")
    print("✅ exp1 done.")


if __name__ == "__main__":
    main()
