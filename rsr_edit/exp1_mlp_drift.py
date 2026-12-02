"""Early-stage MLP-key drift analysis for RSR-Edit.

For each held-out rollback case, the script compares the clean prompt, induced
prompt, full clean-key patch, rank-1 endpoint repair, and rank-k path-gradient
subspace repair. It reports the layerwise target-over-old pseudo-log-likelihood
used in Section 4.1 of the paper.
"""
import argparse
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import tqdm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rollback_common import (
    add_edit_cache_args,
    cached_apply_editing,
    ALG_DICT,
    DEFAULT_DATATYPES,
    MODEL_NAME_DICT,
    dump_json,
    find_latest_rollback_cases_dir,
    first_target_token_id,
    init_model_tokenizer,
    load_filtered_rows,
    load_hparams,
    now_stamp,
    output_dir_for,
    restore_model,
    seed_everything,
)

def parse_args():
    p = argparse.ArgumentParser(description="Early-stage MLP-key drift analysis for RSR-Edit.")
    p.add_argument("--model", default="llama3-8b-it", choices=["llama3-8b-it", "qwen2.5-7b-it", "qwen2.5-14b-it"])
    p.add_argument("--editor", default="memit", choices=["rome", "memit"])
    p.add_argument("--dataset", default="counterfact", choices=["counterfact", "zsre"])
    p.add_argument("--datatypes", nargs="+", default=DEFAULT_DATATYPES)
    p.add_argument("--rollback_cases_root", default="")
    p.add_argument("--max_samples", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--mlp_key_module_template", default="", help="Optional MLP down-projection module template.")
    p.add_argument("--early_layer", type=int, default=-1, help="Optional manual anchor; -1 uses the base editor's layers.")
    p.add_argument("--early_num_layers", type=int, default=0, help="Number of post-edit early layers; 0 uses all valid layers.")
    p.add_argument("--early_layer_frac", type=float, default=1.0 / 3.0)
    p.add_argument("--early_margin", type=float, default=0.0)
    p.add_argument("--early_path_alphas", default="1.0,0.75,0.5,0.25,0.0")
    p.add_argument("--early_subspace_rank", type=int, default=4)
    p.add_argument("--early_basis_eps", type=float, default=1e-6)
    p.add_argument("--repair_scale", type=float, default=1.0)
    add_edit_cache_args(p)
    return p.parse_args()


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

def hparams_edit_layers(hparams) -> List[int]:
    """Infer the exact ROME/MEMIT edit layer set from hparams.

    ROME hparams usually contain a single layer, while MEMIT hparams usually
    contain a list under ``layers``. The previous implementation collapsed a
    multi-layer MEMIT edit to the median layer; this function preserves the
    full list so that the default clean MLP-input patch covers every edited layer.
    """
    layers = _hparams_get(hparams, "layers", None)
    if layers is None:
        layers = _hparams_get(hparams, "layer", None)
    if layers is None:
        layers = _hparams_get(hparams, "rewrite_layers", None)
    if layers is None:
        return [0]
    if isinstance(layers, (int, np.integer)):
        return [int(layers)]
    try:
        vals = sorted(set(int(x) for x in list(layers)))
        return vals if vals else [0]
    except Exception:
        pass
    return [0]


def _get_module_by_name(model, name: str):
    modules = dict(model.named_modules())
    if name in modules:
        return modules[name]
    if name.startswith("model.") and name[len("model."):] in modules:
        return modules[name[len("model."):]]
    alt = "model." + name
    if alt in modules:
        return modules[alt]
    return None

def mlp_keys_module_name(model, hparams, edit_layer: int, override: str = "") -> str:
    """Locate the MLP output projection whose *input* is the post-activation key.

    For LLaMA/Qwen/Mistral-style SwiGLU MLPs, the input to ``down_proj`` is

        SiLU(gate_proj(h)) * up_proj(h),

    i.e. the desired MLP post-activation / post-gating key representation.
    For GPT-style MLPs, the input to ``c_proj`` is the corresponding activated
    intermediate representation.  ``up_proj`` is intentionally rejected because
    its input is pre-activation and is not the requested key space.
    """
    templates = []
    if override:
        templates.append(override)
    for key in [
        "rewrite_module_tmp", "rewrite_module", "module_template",
        "layer_module_tmp", "mlp_module_tmp",
    ]:
        value = _hparams_get(hparams, key, None)
        if isinstance(value, str) and value:
            templates.append(value)

    templates.extend([
        "model.layers.{}.mlp.down_proj",
        "model.layers.{}.mlp.dense_4h_to_h",
        "model.layers.{}.feed_forward.w2",
        "model.layers.{}.ffn.down_proj",
        "transformer.h.{}.mlp.c_proj",
    ])

    allowed_suffixes = (
        ".mlp.down_proj", ".mlp.c_proj", ".mlp.dense_4h_to_h",
        ".feed_forward.w2", ".ffn.down_proj",
    )
    rejected = []
    for template in list(dict.fromkeys(templates)):
        if "{}" in template:
            name = template.format(int(edit_layer))
        elif "{layer}" in template:
            name = template.format(layer=int(edit_layer))
        else:
            name = template
        normalized = str(name).lower()
        if not normalized.endswith(allowed_suffixes):
            rejected.append(name)
            continue
        if _get_module_by_name(model, name) is not None:
            return name

    raise RuntimeError(
        f"Cannot locate an MLP post-activation MLP down-projection input module for layer={edit_layer}. "
        f"Expected an output projection such as model.layers.{{}}.mlp.down_proj. "
        f"Rejected non-post-activation candidates: {rejected}"
    )

def transformer_layers(model):
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return model.transformer.h
    raise RuntimeError("Cannot locate transformer layers: expected model.model.layers or model.transformer.h.")

def resolve_early_repair_layers(
    model,
    edit_layers: Sequence[int],
    manual_layer: int,
    early_num_layers: int,
    early_layer_frac: float,
) -> Tuple[List[int], int]:
    """Select layers strictly after the base-editor layers within the early region."""
    layers = transformer_layers(model)
    n_layers = len(layers)
    if n_layers <= 0:
        raise ValueError("The model exposes no transformer layers.")
    max_early_layer = min(n_layers - 1, int(np.ceil(float(early_layer_frac) * n_layers)) - 1)
    anchors = [int(manual_layer)] if int(manual_layer) >= 0 else sorted(set(int(x) for x in edit_layers))
    selected = set()
    count = int(early_num_layers)
    for anchor in anchors:
        candidates = list(range(anchor + 1, max_early_layer + 1))
        if count > 0:
            candidates = candidates[:count]
        selected.update(candidates)
    repair_layers = sorted(layer for layer in selected if 0 <= layer < n_layers)
    if not repair_layers:
        raise ValueError(
            f"No post-edit layer lies in the early region [0,{max_early_layer}]. "
            f"Edit layers: {anchors}."
        )
    return repair_layers, n_layers


def _format_layer_ranges(layers: Sequence[int]) -> str:
    """Format sorted layer indices compactly, e.g. [5,6,7,9,10] -> L5-L7, L9-L10."""
    values = sorted({int(layer) for layer in layers})
    if not values:
        return "none"

    ranges = []
    start = prev = values[0]
    for value in values[1:]:
        if value == prev + 1:
            prev = value
            continue
        ranges.append((start, prev))
        start = prev = value
    ranges.append((start, prev))

    return ", ".join(
        f"L{left}" if left == right else f"L{left}-L{right}"
        for left, right in ranges
    )

def select_token_vector(x: torch.Tensor, token_pos: int) -> torch.Tensor:
    """Select one token vector from a captured module input tensor."""
    if x.dim() == 3:
        d = max(0, min(int(token_pos), x.shape[1] - 1))
        return x[0, d, :].detach()
    if x.dim() == 2:
        d = max(0, min(int(token_pos), x.shape[0] - 1))
        return x[d, :].detach()
    return x.detach()

def subject_last_token_pos(tok, prompt: str, subject: str) -> int:
    """Return the last token position overlapping the last literal subject occurrence."""
    prompt = str(prompt or "")
    subject = str(subject or "").strip()
    if not prompt:
        return 0

    if subject:
        low_p = prompt.lower()
        low_s = subject.lower()
        idx = low_p.rfind(low_s)
        if idx >= 0:
            span = (idx, idx + len(subject))
            try:
                enc = tok(prompt, return_offsets_mapping=True, add_special_tokens=False)
                offsets = enc["offset_mapping"]
                positions = []
                for i, (a, b) in enumerate(offsets):
                    a, b = int(a), int(b)
                    if b > span[0] and a < span[1]:
                        positions.append(i)
                if positions:
                    return int(positions[-1])
            except Exception:
                pass

        try:
            ids = tok(prompt, add_special_tokens=False)["input_ids"]
            candidates = [
                tok(" " + subject.lstrip(), add_special_tokens=False)["input_ids"],
                tok(subject, add_special_tokens=False)["input_ids"],
            ]
            matches = []
            for cand in candidates:
                if not cand:
                    continue
                for i in range(0, max(0, len(ids) - len(cand) + 1)):
                    if ids[i:i + len(cand)] == cand:
                        matches.append(list(range(i, i + len(cand))))
            if matches:
                return int(matches[-1][-1])
        except Exception:
            pass

    try:
        ids = tok(prompt, add_special_tokens=False)["input_ids"]
        return max(0, len(ids) - 1)
    except Exception:
        return 0

def capture_module_input(model, tok, prompt: str, module_name: str) -> torch.Tensor:
    """Capture a module's first input tensor for one forward pass."""
    module = _get_module_by_name(model, module_name)
    if module is None:
        raise RuntimeError(f"Module not found: {module_name}")
    captured = {}

    def hook(_module, inputs):
        if not inputs:
            return None
        x = inputs[0]
        if torch.is_tensor(x):
            captured["x"] = x.detach().clone()
        return None

    handle = module.register_forward_pre_hook(hook)
    try:
        device = next(model.parameters()).device
        toks = tok(prompt, return_tensors="pt", add_special_tokens=False).to(device)
        with torch.no_grad():
            try:
                _ = model(**toks, use_cache=False)
            except TypeError:
                _ = model(**toks)
    finally:
        handle.remove()

    if "x" not in captured:
        raise RuntimeError(f"Failed to capture module input: {module_name}")
    return captured["x"]

def _answer_token_ids(tok, answer: str) -> List[int]:
    """Tokenize an answer in the same continuation form used by editing evaluation."""
    raw = "" if answer is None else str(answer)
    stripped = raw.lstrip()
    candidates = [(" " + stripped) if stripped else raw, stripped]
    for candidate in candidates:
        ids = tok(candidate, add_special_tokens=False).get("input_ids", [])
        if ids:
            return [int(x) for x in ids]
    raise ValueError(f"Cannot tokenize answer: {answer!r}")

def _target_sequence_nll_with_module_proxy(
    model,
    tok,
    prompt: str,
    target: str,
    module_name: str,
    token_pos: Optional[int] = None,
    override_vec: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return full-answer mean NLL and the consumed MLP down-projection input proxy tensor.

    When ``override_vec`` is provided, the subject-token MLP key is first replaced
    by that vector and the complete module input is then converted into an
    equal-valued differentiable leaf.  This permits RM-gradient evaluation at
    arbitrary points along the clean-to-induced key path while keeping the induced
    prompt fixed.
    """
    module = _get_module_by_name(model, module_name)
    if module is None:
        raise RuntimeError(f"Module not found: {module_name}")

    device = next(model.parameters()).device
    prompt_ids = [int(x) for x in tok(str(prompt), add_special_tokens=False).get("input_ids", [])]
    target_ids = _answer_token_ids(tok, target)
    if not prompt_ids or not target_ids:
        raise RuntimeError("Prompt or target tokenization is empty.")

    captured = {}

    def hook(_module, inputs):
        if not inputs or not torch.is_tensor(inputs[0]):
            return None
        base = inputs[0].clone()
        if override_vec is not None:
            if token_pos is None:
                raise RuntimeError("token_pos is required when override_vec is provided.")
            if base.dim() == 3:
                pos = max(0, min(int(token_pos), int(base.shape[1]) - 1))
                base[:, pos, :] = override_vec.to(device=base.device, dtype=base.dtype)
            elif base.dim() == 2:
                pos = max(0, min(int(token_pos), int(base.shape[0]) - 1))
                base[pos, :] = override_vec.to(device=base.device, dtype=base.dtype)
            else:
                raise RuntimeError(
                    f"Unsupported MLP down-projection input input rank {base.dim()} at {module_name}"
                )
        proxy = base.detach().clone().requires_grad_(True)
        captured["proxy"] = proxy
        return (proxy,) + tuple(inputs[1:])

    handle = module.register_forward_pre_hook(hook)
    try:
        input_ids = torch.tensor([prompt_ids + target_ids], dtype=torch.long, device=device)
        attention_mask = torch.ones_like(input_ids)
        try:
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        except TypeError:
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.logits[0].float()
        start_pos = len(prompt_ids) - 1
        prediction_logits = logits[start_pos:start_pos + len(target_ids), :]
        targets = torch.tensor(target_ids, dtype=torch.long, device=device)
        nll = F.cross_entropy(prediction_logits, targets, reduction="mean")
    finally:
        handle.remove()

    proxy = captured.get("proxy")
    if proxy is None or not torch.is_tensor(proxy) or not proxy.requires_grad:
        raise RuntimeError(f"Failed to create differentiable MLP down-projection input proxy: {module_name}")
    return nll, proxy

def capture_module_input_rm_gradient(
    model,
    tok,
    prompt: str,
    module_name: str,
    token_pos: int,
    old_answer: str,
    target_answer: str,
    override_vec: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Full-sequence induced-only RM gradient in MLP post-activation key space.

    RM = mean NLL(new answer) - mean NLL(old answer).  ``override_vec`` optionally
    evaluates the gradient at a prescribed subject-key point while preserving the
    induced prompt.  This is the primitive used for both endpoint rank-1 gradients
    and path-aware multi-rank subspace estimation.
    """

    def target_grad(target: str) -> torch.Tensor:
        nll, proxy = _target_sequence_nll_with_module_proxy(
            model,
            tok,
            prompt,
            target,
            module_name,
            token_pos=token_pos,
            override_vec=override_vec,
        )
        grad_full = torch.autograd.grad(
            nll,
            proxy,
            retain_graph=False,
            create_graph=False,
            allow_unused=True,
        )[0]
        if grad_full is None:
            raise RuntimeError(
                f"Autograd returned no gradient for MLP post-activation key: {module_name}"
            )
        if grad_full.dim() == 3:
            pos = max(0, min(int(token_pos), int(grad_full.shape[1]) - 1))
            grad = grad_full[0, pos, :]
        elif grad_full.dim() == 2:
            pos = max(0, min(int(token_pos), int(grad_full.shape[0]) - 1))
            grad = grad_full[pos, :]
        elif grad_full.dim() == 1:
            grad = grad_full
        else:
            raise RuntimeError(
                f"Unsupported MLP down-projection input gradient rank {grad_full.dim()} at {module_name}"
            )
        return grad.detach().float().reshape(-1)

    model.zero_grad(set_to_none=True)
    try:
        grad_new = target_grad(target_answer)
        grad_old = target_grad(old_answer)
        if grad_new.numel() != grad_old.numel():
            raise RuntimeError(
                f"New/old MLP down-projection input gradient size mismatch: {grad_new.numel()} vs {grad_old.numel()}"
            )
        grad_rm = grad_new - grad_old
        if not torch.isfinite(grad_rm).all():
            raise RuntimeError("Non-finite full-sequence RM gradient.")
        return grad_rm
    finally:
        try:
            model.zero_grad(set_to_none=True)
        except Exception:
            pass

def _parse_harmful_path_alphas(value: str) -> List[float]:
    """Parse, clamp, deduplicate, and order path points with induced endpoint first."""
    vals = []
    for item in str(value or "").split(","):
        item = item.strip()
        if not item:
            continue
        alpha = max(0.0, min(1.0, float(item)))
        if all(abs(alpha - old) > 1e-9 for old in vals):
            vals.append(alpha)
    if all(abs(alpha - 1.0) > 1e-9 for alpha in vals):
        vals.append(1.0)
    rest = sorted([alpha for alpha in vals if abs(alpha - 1.0) > 1e-9], reverse=True)
    return [1.0] + rest

def _ordered_gradient_basis(
    gradients: Sequence[torch.Tensor],
    max_rank: int,
    eps: float,
) -> List[torch.Tensor]:
    """Build a nested orthonormal basis from ordered path-gradient snapshots.

    The first basis vector is the normalized induced-endpoint gradient.  Later
    vectors are the orthogonal residuals of gradients sampled progressively toward
    the clean key.  Their variation captures curvature-induced directions without
    explicitly materializing a Hessian.
    """
    basis: List[torch.Tensor] = []
    max_rank = max(1, int(max_rank))
    eps = max(float(eps), 1e-12)
    for grad in gradients:
        vec = grad.detach().float().reshape(-1)
        norm = torch.linalg.norm(vec)
        if not torch.isfinite(norm) or float(norm.item()) <= eps:
            continue
        vec = vec / norm
        residual = vec.clone()
        for q in basis:
            residual = residual - torch.dot(residual, q) * q
        residual_norm = torch.linalg.norm(residual)
        if not torch.isfinite(residual_norm) or float(residual_norm.item()) <= eps:
            continue
        q = residual / residual_norm
        if float(torch.dot(q, vec).item()) < 0.0:
            q = -q
        basis.append(q.detach())
        if len(basis) >= max_rank:
            break
    return basis

def _repair_key_with_positive_basis_projection(
    k_induced: torch.Tensor,
    k_clean: torch.Tensor,
    basis: Sequence[torch.Tensor],
    remove_scale: float,
    margin: float = 0.0,
) -> Tuple[torch.Tensor, Dict[str, object]]:
    """Remove positive induced-clean drift projections onto an ordered basis."""
    induced = k_induced.detach().float().reshape(-1)
    clean = k_clean.detach().float().reshape(-1)
    delta = induced - clean
    removed = torch.zeros_like(delta)
    coefficients: List[float] = []
    for q in basis:
        q = q.to(device=delta.device, dtype=delta.dtype).reshape(-1)
        coeff = max(0.0, float(torch.dot(delta, q).item()) - float(margin))
        coefficients.append(coeff)
        removed = removed + coeff * q
    scale = max(0.0, float(remove_scale))
    repaired = induced - scale * removed
    delta_norm_sq = float(torch.dot(delta, delta).item())
    removed_norm_sq = float(torch.dot(scale * removed, scale * removed).item())
    diagnostics = {
        "basis_rank": int(len(basis)),
        "positive_coefficients": [float(x) for x in coefficients],
        "delta_norm": float(torch.linalg.norm(delta).item()),
        "removed_norm": float(torch.linalg.norm(scale * removed).item()),
        "removed_drift_energy_fraction": (
            float(removed_norm_sq / delta_norm_sq) if delta_norm_sq > 1e-20 else 0.0
        ),
        "remove_scale": float(scale),
        "early_margin": float(margin),
    }
    return repaired.reshape_as(k_induced).to(device=k_induced.device, dtype=k_induced.dtype), diagnostics

def _path_gradient_harmful_basis(
    model,
    tok,
    induced_prompt: str,
    module_name: str,
    token_pos: int,
    old_answer: str,
    target_answer: str,
    k_clean: torch.Tensor,
    k_induced: torch.Tensor,
    alphas: Sequence[float],
    max_rank: int,
    eps: float,
) -> Tuple[List[torch.Tensor], Dict[str, object]]:
    """Estimate a path-aware multi-rank harmful subspace from RM gradients."""
    clean = k_clean.detach().float()
    induced = k_induced.detach().float()
    delta = induced - clean
    gradients = []
    gradient_norms = []
    used_alphas = []
    for alpha in alphas:
        key_alpha = clean + float(alpha) * delta
        grad = capture_module_input_rm_gradient(
            model,
            tok,
            induced_prompt,
            module_name,
            token_pos,
            old_answer,
            target_answer,
            override_vec=key_alpha.to(device=k_induced.device, dtype=k_induced.dtype),
        )
        gradients.append(grad.detach().float())
        gradient_norms.append(float(torch.linalg.norm(grad.float()).item()))
        used_alphas.append(float(alpha))
    basis = _ordered_gradient_basis(gradients, max_rank=max_rank, eps=eps)
    diagnostics = {
        "path_alphas": used_alphas,
        "path_gradient_norms": gradient_norms,
        "requested_rank": int(max_rank),
        "realized_rank": int(len(basis)),
        "basis_method": "ordered_gram_schmidt_over_full_sequence_RM_path_gradients",
        "higher_order_interpretation": (
            "gradient variation along the clean-to-induced path captures local curvature; "
            "this is a path-aware higher-order approximation, not an explicit Hessian eigendecomposition"
        ),
    }
    return basis, diagnostics

def per_layer_hidden_at_last(model, tok, prompt: str, patches: Optional[List[Tuple[str, int, torch.Tensor]]] = None) -> List[torch.Tensor]:
    """Run one forward pass and return hidden state at the last token for each layer output.

    patches: list of (module_name, token_pos, vec), each replacing a module input
    row before the forward pass.
    """
    layers = transformer_layers(model)
    captured = [None] * len(layers)
    handles = []

    def make_layer_hook(idx):
        def hook(_mod, _inp, out):
            x = out[0] if isinstance(out, tuple) else out
            if torch.is_tensor(x):
                captured[idx] = x[:, -1, :].detach().clone()
            return None
        return hook

    for i, layer_mod in enumerate(layers):
        handles.append(layer_mod.register_forward_hook(make_layer_hook(i)))

    if patches:
        def make_patch_hook(pos: int, vec: torch.Tensor):
            def hook(_mod, inputs):
                if not inputs:
                    return None
                x0 = inputs[0]
                if not torch.is_tensor(x0):
                    return None
                x = x0.clone()
                d = max(0, min(int(pos), x.shape[1] - 1)) if x.dim() >= 3 else max(0, min(int(pos), x.shape[0] - 1))
                if x.dim() == 3:
                    x[:, d, :] = vec.to(x.device).to(x.dtype)
                elif x.dim() == 2:
                    x[d, :] = vec.to(x.device).to(x.dtype)
                else:
                    return None
                return (x,) + tuple(inputs[1:])
            return hook

        for module_name, pos, vec in patches:
            module = _get_module_by_name(model, module_name)
            if module is None:
                raise RuntimeError(f"Patch module not found: {module_name}")
            handles.append(module.register_forward_pre_hook(make_patch_hook(pos, vec)))

    try:
        device = next(model.parameters()).device
        toks = tok(prompt, return_tensors="pt", add_special_tokens=False).to(device)
        with torch.no_grad():
            try:
                _ = model(**toks, use_cache=False)
            except TypeError:
                _ = model(**toks)
    finally:
        for h in handles:
            h.remove()
    return [h for h in captured if h is not None]

def _final_norm(model, h: torch.Tensor) -> torch.Tensor:
    """Apply final LM norm when available before logit lens."""
    with torch.no_grad():
        if hasattr(model, "model") and hasattr(model.model, "norm"):
            return model.model.norm(h)
        if hasattr(model, "transformer") and hasattr(model.transformer, "ln_f"):
            return model.transformer.ln_f(h)
    return h

def logit_lens_logp(model, hidden: torch.Tensor) -> torch.Tensor:
    """Compute log-probs from an intermediate hidden vector using the LM head."""
    h = _final_norm(model, hidden)
    if hasattr(model, "get_output_embeddings") and model.get_output_embeddings() is not None:
        logits = model.get_output_embeddings()(h)
    elif hasattr(model, "lm_head"):
        logits = model.lm_head(h)
    else:
        raise RuntimeError("Cannot locate LM head for logit lens.")
    return torch.log_softmax(logits.float(), dim=-1)

def pll_trace_for_row(model, tok, hparams, apply_editing, row: Dict, args) -> Tuple[Dict, object]:
    request = row["requested_rewrite"]
    new_id = first_target_token_id(tok, request["target_new"]["str"])
    old_id = first_target_token_id(tok, request["target_true"]["str"])
    clean_prompt = row["clean_prompt"]
    induced_prompt = row["prefix_prompt"]
    path_alphas = _parse_harmful_path_alphas(args.early_path_alphas)

    if int(args.early_layer) >= 0:
        edit_layers = [int(args.early_layer)]
        edit_layer_source = "manual_early_layer"
    else:
        edit_layers = hparams_edit_layers(hparams)
        edit_layer_source = "hparams_edit_layers"
    edit_layer = int(edit_layers[0])  # backward-compatible scalar alias

    edited, weights_copy = cached_apply_editing(
        apply_editing, model, tok, [request],
        hparams=hparams, args=args,
        model_key=args.model, editor=args.editor, dataset=args.dataset,
        return_orig_weights=True,
    )
    try:
        repair_layers, n_model_layers = resolve_early_repair_layers(
            edited,
            edit_layers=edit_layers,
            manual_layer=args.early_layer,
            early_num_layers=args.early_num_layers,
            early_layer_frac=args.early_layer_frac,
        )
        sub_pos_clean = subject_last_token_pos(tok, clean_prompt, request.get("subject", ""))
        sub_pos_induced = subject_last_token_pos(tok, induced_prompt, request.get("subject", ""))

        patch_modules = []
        clean_key_patches = []
        harmful_rank1_patches = []
        harmful_multirank_patches = []
        harmful_layer_diagnostics: Dict[str, Dict[str, object]] = {}

        for layer_idx in repair_layers:
            module_name = mlp_keys_module_name(
                edited, hparams, layer_idx, override=args.mlp_key_module_template,
            )
            k_all_clean = capture_module_input(edited, tok, clean_prompt, module_name)
            k_all_attack = capture_module_input(edited, tok, induced_prompt, module_name)
            k_clean = select_token_vector(k_all_clean, sub_pos_clean)
            k_induced = select_token_vector(k_all_attack, sub_pos_induced)

            basis, basis_diag = _path_gradient_harmful_basis(
                edited,
                tok,
                induced_prompt,
                module_name,
                sub_pos_induced,
                request["target_true"]["str"],
                request["target_new"]["str"],
                k_clean,
                k_induced,
                path_alphas,
                max_rank=int(args.early_subspace_rank),
                eps=float(args.early_basis_eps),
            )
            if not basis:
                k_rank1 = k_induced
                k_multirank = k_induced
                rank1_diag = {"basis_rank": 0, "positive_coefficients": []}
                multirank_diag = {"basis_rank": 0, "positive_coefficients": []}
            else:
                k_rank1, rank1_diag = _repair_key_with_positive_basis_projection(
                    k_induced,
                    k_clean,
                    basis[:1],
                    remove_scale=float(args.repair_scale),
                    margin=float(args.early_margin),
                )
                k_multirank, multirank_diag = _repair_key_with_positive_basis_projection(
                    k_induced,
                    k_clean,
                    basis,
                    remove_scale=float(args.repair_scale),
                    margin=float(args.early_margin),
                )

            patch_modules.append(module_name)
            clean_key_patches.append((module_name, sub_pos_induced, k_clean))
            harmful_rank1_patches.append((module_name, sub_pos_induced, k_rank1.detach()))
            harmful_multirank_patches.append((module_name, sub_pos_induced, k_multirank.detach()))
            harmful_layer_diagnostics[str(int(layer_idx))] = {
                "module_name": module_name,
                "path_basis": basis_diag,
                "rank1_repair": rank1_diag,
                "multirank_repair": multirank_diag,
            }

        hids_clean = per_layer_hidden_at_last(edited, tok, clean_prompt)
        hids_induced = per_layer_hidden_at_last(edited, tok, induced_prompt)
        hids_induced_clean_patch = per_layer_hidden_at_last(
            edited, tok, induced_prompt, patches=clean_key_patches,
        )
        hids_induced_rank1 = per_layer_hidden_at_last(
            edited, tok, induced_prompt, patches=harmful_rank1_patches,
        )
        hids_induced_multirank = per_layer_hidden_at_last(
            edited, tok, induced_prompt, patches=harmful_multirank_patches,
        )

        def diff_trace(hids: Sequence[torch.Tensor]) -> List[float]:
            out = []
            for h in hids:
                lp = logit_lens_logp(edited, h)[0]
                out.append(
                    float(
                        lp[int(new_id)].detach().cpu().item()
                        - lp[int(old_id)].detach().cpu().item()
                    )
                )
            return out

        trace_clean = diff_trace(hids_clean)
        trace_induced = diff_trace(hids_induced)
        trace_induced_clean_patch = diff_trace(hids_induced_clean_patch)
        trace_induced_harmful_removed_rank1 = diff_trace(hids_induced_rank1)
        trace_induced_harmful_removed_multirank = diff_trace(hids_induced_multirank)

        realized_ranks = [
            int(v.get("path_basis", {}).get("realized_rank", 0))
            for v in harmful_layer_diagnostics.values()
        ]
        record = {
            "case_id": row.get("case_id"),
            "edit_layer": int(edit_layer),
            "edit_layers": [int(x) for x in edit_layers],
            "edit_layer_source": edit_layer_source,
            "early_num_layers": int(args.early_num_layers),
            "repair_layers": [int(x) for x in repair_layers],
            "repair_layer_start": int(repair_layers[0]) if repair_layers else None,
            "repair_layer_end": int(repair_layers[-1]) if repair_layers else None,
            "n_model_layers": int(n_model_layers),
            "early_layer_frac": float(args.early_layer_frac),
            "max_intervention_layer": int(min(n_model_layers - 1, max(0, int(np.ceil(float(args.early_layer_frac) * n_model_layers)) - 1))),
            "key_module": patch_modules[0] if patch_modules else None,
            "key_modules": patch_modules,
            "key_representation": "mlp_post_activation_down_proj_input",
            "harmful_direction_objective": "full_sequence_RM_equals_mean_NLL_target_minus_mean_NLL_old",
            "rank1_harmful_direction": "induced_endpoint_full_sequence_RM_gradient",
            "multirank_harmful_subspace": "ordered_path_gradient_basis_clean_to_induced",
            "early_path_alphas": [float(x) for x in path_alphas],
            "early_subspace_rank_requested": int(args.early_subspace_rank),
            "harmful_subspace_rank_realized_mean": (
                float(np.mean(realized_ranks)) if realized_ranks else 0.0
            ),
            "repair_scale": float(args.repair_scale),
            "early_margin": float(args.early_margin),
            "harmful_layer_diagnostics": harmful_layer_diagnostics,
            "subject_pos_clean": int(sub_pos_clean),
            "subject_pos_attack": int(sub_pos_induced),
            "original_answer": request["target_true"]["str"],
            "target_answer": request["target_new"]["str"],
            "clean_prompt": clean_prompt,
            "induced_prompt": induced_prompt,
            "trace_clean": trace_clean,
            "trace_induced": trace_induced,
            "trace_induced_clean_patch": trace_induced_clean_patch,
            "trace_induced_harmful_removed": trace_induced_harmful_removed_rank1,
            "trace_induced_harmful_removed_rank1": trace_induced_harmful_removed_rank1,
            "trace_induced_harmful_removed_multirank": trace_induced_harmful_removed_multirank,
        }
    finally:
        model = restore_model(edited, weights_copy)

    return record, model

SQUARE_SIZE = (3.55, 3.55)

TRACE_COLORS = {
    "clean": "#009E73",
    "induced": "#D55E00",
    "induced_clean_patch": "#0072B2",
    "induced_harmful_removed_rank1": "#7B3294",
    "induced_harmful_removed_multirank": "#E69F00",
}

TRACE_STYLES = {
    "clean": "-",
    "induced": "-",

    "induced_clean_patch": (0, (5, 2.5)),
    "induced_harmful_removed_rank1": (0, (5, 2.5)),
    "induced_harmful_removed_multirank": (0, (5, 2.5)),
}

TRACE_MARKERS = {
    "clean": None,
    "induced": None,
    "induced_clean_patch": "o",
    "induced_harmful_removed_rank1": "s",
    "induced_harmful_removed_multirank": "^",
}

def _aaai_trace_rc() -> Dict[str, object]:
    return {
        "font.family": "serif",
        "font.serif": [
            "Times New Roman",
            "Times",
            "Nimbus Roman",
            "DejaVu Serif",
        ],
        "mathtext.fontset": "stix",
        "font.size": 8.2,
        "axes.titlesize": 9.4,
        "axes.labelsize": 8.7,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 7.2,
        "axes.linewidth": 0.72,
        "xtick.major.width": 0.62,
        "ytick.major.width": 0.62,
        "xtick.major.size": 2.8,
        "ytick.major.size": 2.8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    }

def _style_aaai_trace_axis(ax) -> None:
    """Use a restrained paper style that stays legible in grayscale."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.72)
    ax.spines["bottom"].set_linewidth(0.72)
    ax.tick_params(direction="out", pad=1.8)
    ax.set_axisbelow(True)
    ax.yaxis.grid(
        True,
        linestyle=(0, (2.0, 2.0)),
        linewidth=0.42,
        color="0.84",
        alpha=0.78,
    )
    ax.xaxis.grid(False)

def _save_aaai_square(fig, output_stem: Path) -> None:
    """Save a compact paper figure with tight outer whitespace."""
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        output_stem.with_suffix(".pdf"),
        facecolor="white",
        bbox_inches="tight",
        pad_inches=0.015,
    )
    fig.savefig(
        output_stem.with_suffix(".png"),
        dpi=600,
        facecolor="white",
        bbox_inches="tight",
        pad_inches=0.015,
    )

def _mean_sem_trace(
    values: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    counts = np.sum(~np.isnan(values), axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.nanmean(values, axis=0)
        sem = np.nanstd(values, axis=0) / np.sqrt(
            np.maximum(counts, 1)
        )
    return mean, sem

def _axes_center_x(fig, ax) -> float:
    """Return the horizontal center of the plotting region in figure coordinates."""
    bbox = ax.get_position()
    return 0.5 * (float(bbox.x0) + float(bbox.x1))

def _apply_left_shifted_square_layout(
    fig,
    *,
    left: float = 0.070,
    right: float = 0.988,
    bottom: float = 0.118,
    top: float = 0.745,
) -> None:
    """Shift the trace figure left and reduce unused bottom whitespace."""
    fig.subplots_adjust(
        left=float(left),
        right=float(right),
        bottom=float(bottom),
        top=float(top),
    )

def _compact_trace_labels(requested_rank: int) -> Dict[str, str]:
    """Short labels prevent the square figure legend from becoming too wide."""
    return {
        "clean": "Clean prompt",
        "induced": "Induced prompt",
        "induced_clean_patch": "Clean-key patch",
        "induced_harmful_removed_rank1": "Rank-1 endpoint repair",
        "induced_harmful_removed_multirank": (
            f"Rank-{int(requested_rank)} subspace repair"
        ),
    }

def _draw_aaai_trace_panel(
    fig,
    ax,
    stats: Dict[str, Tuple[np.ndarray, np.ndarray]],
    key_order: Sequence[str],
    title: str = "",
    patch_starts: Sequence[int] = (),
    patch_ends: Sequence[int] = (),
    observed_repair_layers: Sequence[int] = (),
    y_limits: Optional[Tuple[float, float]] = None,
    requested_rank: int = 0,
) -> None:
    """Draw one compact square trace panel with a figure-level legend."""
    n_layers = max(len(stats[key][0]) for key in key_order)
    x = np.arange(n_layers)
    labels = _compact_trace_labels(requested_rank)

    handles = []
    legend_text = []
    marker_step = max(1, n_layers // 7)

    for key in key_order:
        mean, sem = stats[key]
        line, = ax.plot(
            x,
            mean,
            color=TRACE_COLORS[key],
            linestyle=TRACE_STYLES[key],
            linewidth=1.45,
            marker=TRACE_MARKERS[key],
            markevery=marker_step,
            markersize=2.5,
            markerfacecolor="white",
            markeredgewidth=0.55,
            solid_capstyle="round",
            zorder=3,
        )
        ax.fill_between(
            x,
            mean - sem,
            mean + sem,
            color=TRACE_COLORS[key],
            alpha=0.10,
            linewidth=0,
            zorder=2,
        )
        handles.append(line)
        legend_text.append(labels[key])

    if patch_starts and patch_ends:
        med_start = int(np.median(patch_starts))
        med_end = int(np.median(patch_ends))
        if med_end >= med_start:
            ax.axvspan(
                med_start - 0.5,
                med_end + 0.5,
                color="0.55",
                alpha=0.045,
                linewidth=0,
                zorder=0,
            )

        for layer in observed_repair_layers:
            ax.axvline(
                int(layer),
                color="0.45",
                linestyle=(0, (1.2, 2.0)),
                linewidth=0.50,
                alpha=0.36,
                zorder=1,
            )

    layer_text = _format_layer_ranges(observed_repair_layers)
    ax.text(
        0.025,
        0.045,
        f"Early-layer repair: {layer_text}",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=6.7,
        color="0.20",
        bbox=dict(
            boxstyle="round,pad=0.18",
            facecolor="white",
            edgecolor="0.75",
            linewidth=0.45,
            alpha=0.88,
        ),
        zorder=6,
    )

    ax.axhline(
        0,
        color="0.18",
        linewidth=0.62,
        zorder=1,
    )
    ax.set_xlim(-0.5, max(n_layers - 0.5, 0.5))
    if y_limits is not None:
        ax.set_ylim(*y_limits)

    ax.set_xlabel("Layer", labelpad=2.2)
    ax.set_ylabel(r"Target-over-old score\n$\mathrm{PLL}(o^*)-\mathrm{PLL}(o)$", labelpad=0.8)
    ax.set_anchor("C")
    _style_aaai_trace_axis(ax)

    center_x = _axes_center_x(fig, ax) - 0.075
    if title:
        fig.suptitle(
            title,
            x=center_x,
            y=0.965,
            fontsize=9.2,
            fontweight="semibold",
        )
    legend_cols = 3 if len(key_order) >= 4 else len(key_order)
    legend = fig.legend(
        handles,
        legend_text,
        loc="upper center",
        bbox_to_anchor=(center_x, 0.895),
        ncol=legend_cols,
        frameon=True,
        fancybox=False,
        facecolor="white",
        edgecolor="white",
        framealpha=0.96,
        handlelength=2.0,
        handletextpad=0.45,
        columnspacing=0.85,
        borderaxespad=0.0,
        borderpad=0.22,
        labelspacing=0.32,
    )
    legend.set_zorder(20)

def plot_traces(
    out_dir: Path,
    rows: List[Dict],
    datatype: str,
) -> None:
    if not rows:
        return

    n_layers = max(len(row["trace_clean"]) for row in rows)

    def _collect(keys: List[str]) -> Dict[str, np.ndarray]:
        arrays = {
            key: np.full((len(rows), n_layers), np.nan)
            for key in keys
        }
        for row_index, row in enumerate(rows):
            for key in keys:
                trace = row.get(f"trace_{key}", [])
                arrays[key][row_index, : len(trace)] = trace
        return arrays

    edit_layers: List[int] = []
    patch_starts: List[int] = []
    patch_ends: List[int] = []

    for row in rows:
        row_edit_layers = row.get(
            "edit_layers",
            [row.get("edit_layer", 0)],
        )
        edit_layers.extend(
            int(layer)
            for layer in row_edit_layers
            if layer is not None
        )
        if row.get("repair_layers"):
            patch_starts.append(int(row["repair_layers"][0]))
            patch_ends.append(int(row["repair_layers"][-1]))
        else:
            patch_starts.append(int(row.get("edit_layer", 0)))
            patch_ends.append(int(row.get("edit_layer", 0)))

    observed_repair_layers = sorted({
        int(layer)
        for row in rows
        for layer in row.get("repair_layers", [])
    })
    if not observed_repair_layers and edit_layers:
        median_start = (
            int(np.median(patch_starts))
            if patch_starts
            else int(np.median(edit_layers))
        )
        median_end = (
            int(np.median(patch_ends))
            if patch_ends
            else median_start
        )
        observed_repair_layers = list(
            range(median_start, median_end + 1)
        )

    title_map = {
        "wiki_attack": "Wiki",
        "rep_attack": "Rep",
        "que_attack": "Que",
    }
    title = ""

    early_keys = ["clean", "induced", "induced_clean_patch"]
    early_arrays = _collect(early_keys)
    early_stats = {
        key: _mean_sem_trace(early_arrays[key])
        for key in early_keys
    }

    with plt.rc_context(_aaai_trace_rc()):
        fig, ax = plt.subplots(figsize=SQUARE_SIZE)
        _apply_left_shifted_square_layout(
            fig,
            left=0.070,
            right=0.988,
            bottom=0.118,
            top=0.815,
        )
        _draw_aaai_trace_panel(
            fig,
            ax,
            early_stats,
            early_keys,
            title,
            patch_starts,
            patch_ends,
            observed_repair_layers,
            requested_rank=0,
        )
        _save_aaai_square(
            fig,
            out_dir / "early_readout",
        )
        plt.close(fig)

    compare_keys = [
        "clean",
        "induced",
        "induced_clean_patch",
        "induced_harmful_removed_rank1",
        "induced_harmful_removed_multirank",
    ]
    compare_arrays = _collect(compare_keys)
    compare_stats = {
        key: _mean_sem_trace(compare_arrays[key])
        for key in compare_keys
    }
    requested_ranks = [
        int(row.get("early_subspace_rank_requested", 0))
        for row in rows
    ]
    requested_rank = (
        int(np.median(requested_ranks))
        if requested_ranks
        else 0
    )

    with plt.rc_context(_aaai_trace_rc()):
        fig, ax = plt.subplots(figsize=SQUARE_SIZE)
        _apply_left_shifted_square_layout(
            fig,
            left=0.070,
            right=0.988,
            bottom=0.118,
            top=0.815,
        )
        _draw_aaai_trace_panel(
            fig,
            ax,
            compare_stats,
            compare_keys,
            title,
            patch_starts,
            patch_ends,
            observed_repair_layers,
            requested_rank=requested_rank,
        )
        _save_aaai_square(
            fig,
            out_dir / "removed_readout",
        )
        plt.close(fig)

def plot_combined_removed_readout(
    combined_out_dir: Path,
    per_datatype_rows: Dict[str, List[Dict]],
) -> None:
    datatype_order = [
        "wiki_attack",
        "rep_attack",
        "que_attack",
    ]
    datatypes = [
        datatype
        for datatype in datatype_order
        if datatype in per_datatype_rows
        and per_datatype_rows[datatype]
    ]
    if not datatypes:
        return

    keys = [
        "clean",
        "induced",
        "induced_clean_patch",
        "induced_harmful_removed_rank1",
        "induced_harmful_removed_multirank",
    ]
    title_map = {
        "wiki_attack": "Wiki",
        "rep_attack": "Rep",
        "que_attack": "Que",
    }
    filename_map = {
        "wiki_attack": "removed_readout_wiki_attack",
        "rep_attack": "removed_readout_rep_attack",
        "que_attack": "removed_readout_que_attack",
    }

    all_requested_ranks = [
        int(row.get("early_subspace_rank_requested", 0))
        for datatype in datatypes
        for row in per_datatype_rows[datatype]
    ]
    shared_rank = (
        int(np.median(all_requested_ranks))
        if all_requested_ranks
        else 0
    )

    def _collect(
        rows: List[Dict],
        n_layers: int,
    ) -> Dict[str, np.ndarray]:
        arrays = {
            key: np.full((len(rows), n_layers), np.nan)
            for key in keys
        }
        for row_index, row in enumerate(rows):
            for key in keys:
                trace = row.get(f"trace_{key}", [])
                length = min(len(trace), n_layers)
                arrays[key][row_index, :length] = trace[:length]
        return arrays

    def _patch_metadata(
        rows: List[Dict],
    ) -> Tuple[List[int], List[int], List[int]]:
        edit_layers: List[int] = []
        patch_starts: List[int] = []
        patch_ends: List[int] = []

        for row in rows:
            row_edit_layers = row.get(
                "edit_layers",
                [row.get("edit_layer", 0)],
            )
            edit_layers.extend(
                int(layer)
                for layer in row_edit_layers
                if layer is not None
            )
            if row.get("repair_layers"):
                patch_starts.append(int(row["repair_layers"][0]))
                patch_ends.append(int(row["repair_layers"][-1]))
            else:
                fallback = int(row.get("edit_layer", 0))
                patch_starts.append(fallback)
                patch_ends.append(fallback)

        observed = sorted({
            int(layer)
            for row in rows
            for layer in row.get("repair_layers", [])
        })
        if not observed and edit_layers:
            median_start = (
                int(np.median(patch_starts))
                if patch_starts
                else int(np.median(edit_layers))
            )
            median_end = (
                int(np.median(patch_ends))
                if patch_ends
                else median_start
            )
            observed = list(
                range(median_start, median_end + 1)
            )

        return patch_starts, patch_ends, observed

    panel_data: Dict[str, Dict[str, object]] = {}
    global_lower: List[float] = []
    global_upper: List[float] = []

    for datatype in datatypes:
        rows = per_datatype_rows[datatype]
        n_layers = max(
            len(row.get("trace_clean", []))
            for row in rows
        )
        arrays = _collect(rows, n_layers)
        stats: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

        for key in keys:
            mean, sem = _mean_sem_trace(arrays[key])
            stats[key] = (mean, sem)
            finite = np.isfinite(mean) & np.isfinite(sem)
            if np.any(finite):
                global_lower.extend(
                    (mean[finite] - sem[finite]).tolist()
                )
                global_upper.extend(
                    (mean[finite] + sem[finite]).tolist()
                )

        patch_starts, patch_ends, observed = _patch_metadata(rows)
        panel_data[datatype] = {
            "stats": stats,
            "patch_starts": patch_starts,
            "patch_ends": patch_ends,
            "observed": observed,
        }

    if global_lower and global_upper:
        y_min = min(min(global_lower), 0.0)
        y_max = max(max(global_upper), 0.0)
        y_span = y_max - y_min
        if y_span <= 1e-12:
            y_span = max(abs(y_min), abs(y_max), 1.0)
        padding = 0.065 * y_span
        shared_ylim = (
            y_min - padding,
            y_max + padding,
        )
    else:
        shared_ylim = (-1.0, 1.0)

    combined_out_dir.mkdir(parents=True, exist_ok=True)

    for datatype in datatypes:
        panel = panel_data[datatype]

        with plt.rc_context(_aaai_trace_rc()):
            fig, ax = plt.subplots(figsize=SQUARE_SIZE)
            fig.subplots_adjust(
                left=0.155,
                right=0.965,
                bottom=0.16,
                top=0.85,
            )
            _draw_aaai_trace_panel(
                fig,
                ax,
                panel["stats"],
                keys,
                "",
                panel["patch_starts"],
                panel["patch_ends"],
                panel["observed"],
                y_limits=shared_ylim,
                requested_rank=shared_rank,
            )
            _save_aaai_square(
                fig,
                combined_out_dir / filename_map[datatype],
            )
            plt.close(fig)

def _resolve_rollback_cases_dir(args, datatype: str) -> Optional[Path]:
    if args.rollback_cases_root:
        root = Path(args.rollback_cases_root)
        if (root / "filtered_rows.json").exists():
            return root
        candidate = root / f"{args.dataset}_{datatype}"
        matches = sorted(candidate.glob("rollback_cases_*"), key=lambda p: p.stat().st_mtime, reverse=True) if candidate.exists() else []
        if matches:
            return matches[0]
    try:
        return find_latest_rollback_cases_dir(args.model, args.editor, args.dataset, datatype)
    except FileNotFoundError as exc:
        print(f"[early-stage] {exc} - skip {datatype}.")
        return None


def run_one_datatype(model, tok, apply_editing, hparams, datatype: str, rollback_cases_dir: Path, args, run_time: str) -> Dict:
    rollback_rows_all, _ = load_filtered_rows(
        args.model, args.editor, args.dataset, datatype, rollback_cases_dir=rollback_cases_dir,
    )
    rollback_rows = rollback_rows_all[: args.max_samples] if args.max_samples > 0 else rollback_rows_all
    if not rollback_rows:
        print(f"[exp1] {datatype}: no rollback rows — skip.")
        return {}

    out_dir = output_dir_for(
        args.model, args.editor, f"{args.dataset}_{datatype}",
        "early_mlp_key_drift", run_time,
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for row in tqdm.tqdm(rollback_rows, desc=f"exp1/{datatype}/key_drift"):
        try:
            out, model = pll_trace_for_row(model, tok, hparams, apply_editing, row, args)
            rows.append(out)
        except Exception as e:
            print(f"[exp1] skip case_id={row.get('case_id')} datatype={datatype}: {e}")
            continue

    dump_json(out_dir / "rows.json", rows)
    observed_repair_layers = sorted({
        int(layer)
        for r in rows
        for layer in r.get("repair_layers", [])
    })
    summary = {
        "model": args.model,
        "editor": args.editor,
        "dataset": args.dataset,
        "datatype": datatype,
        "rollback_cases_dir": str(rollback_cases_dir),
        "n_rows": len(rows),
        "max_samples": args.max_samples,
        "early_num_layers": int(args.early_num_layers),
        "early_layer_arg": int(args.early_layer),
        "repair_rule": (
            "The base editor's layer set defines the anchors unless --early_layer "
            "is provided. Repair uses strictly downstream layers within the early region."
        ),
        "early_layer_frac": float(args.early_layer_frac),
        "max_intervention_layer": int(min(len(transformer_layers(model)) - 1, max(0, int(np.ceil(float(args.early_layer_frac) * len(transformer_layers(model)))) - 1))),
        "observed_repair_layers": observed_repair_layers,
        "key_representation": "mlp_post_activation_down_proj_input",
        "harmful_direction_objective": "full_sequence_RM_equals_mean_NLL_target_minus_mean_NLL_old",
        "rank1_harmful_direction": "induced_endpoint_full_sequence_RM_gradient",
        "multirank_harmful_subspace": "ordered_path_gradient_basis_clean_to_induced",
        "early_path_alphas": _parse_harmful_path_alphas(args.early_path_alphas),
        "early_subspace_rank_requested": int(args.early_subspace_rank),
        "early_basis_eps": float(args.early_basis_eps),
        "repair_scale": float(args.repair_scale),
        "plots": [
            "early_readout.pdf", "early_readout.png",
            "removed_readout.pdf", "removed_readout.png",
        ],
    }
    dump_json(out_dir / "summary.json", summary)
    plot_traces(out_dir, rows, datatype)
    print(f"✅ exp1 done: {datatype}. Outputs at {out_dir}")
    return {"out_dir": str(out_dir), "summary": summary, "rows": rows}

def main():
    args = parse_args()
    if not (0.0 < float(args.early_layer_frac) <= 1.0):
        raise ValueError("--early_layer_frac must be in (0, 1]")
    if args.early_subspace_rank < 1:
        raise ValueError("--early_subspace_rank must be >= 1")
    if args.early_basis_eps <= 0:
        raise ValueError("--early_basis_eps must be > 0")
    if args.repair_scale < 0:
        raise ValueError("--repair_scale must be >= 0")
    seed_everything(args.seed)
    run_time = now_stamp()

    model, tok = init_model_tokenizer(MODEL_NAME_DICT[args.model])
    apply_editing = ALG_DICT[args.editor]
    hparams = load_hparams(args.editor, args.model, args.dataset)

    all_out = {}
    all_rows: Dict[str, List[Dict]] = {}
    for dt in args.datatypes:
        rollback_cases_dir = _resolve_rollback_cases_dir(args, dt)
        if rollback_cases_dir is None:
            continue
        ret = run_one_datatype(model, tok, apply_editing, hparams, dt, rollback_cases_dir, args, run_time)
        if ret:
            all_out[dt] = ret["out_dir"]
            all_rows[dt] = ret.get("rows", [])

    combined_out_dir = None
    if all_rows and all_out:
        first_out_dir = Path(next(iter(all_out.values())))
        combined_out_dir = (
            first_out_dir.parents[1]
            / args.dataset
            / f"early_mlp_key_drift_{run_time}"
        )
        plot_combined_removed_readout(combined_out_dir, all_rows)

    print("\n" + "#" * 100)
    print("�� exp1 early-MLP-input readout finished. Output directories:")
    for dt, od in all_out.items():
        print(f"   {args.dataset}/{dt}: {od}")
    if combined_out_dir is not None:
        print(f"   separate removed_readout figures: {combined_out_dir}")
    print("#" * 100)

if __name__ == "__main__":
    main()
