"""Shared utilities for RSR-Edit and its stage-specific analyses.

The module contains only infrastructure needed by the paper-facing RSR-Edit
pipeline: model/editor registries, rollback-case loading, deterministic base
editing with an optional delta cache, prompt parsing, output directories, and
reproducibility helpers.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from omegaconf import OmegaConf

_THIS_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _THIS_DIR.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from name_dict import ALG_DICT, DATASET_DICT, MODEL_NAME_DICT
from utils import init_model_tokenizer, restore_model

DEFAULT_DATATYPES = ["wiki_attack", "rep_attack", "que_attack"]
DEFAULT_RESULTS_ROOT = Path("./complete_results/rsr_edit")


def str2bool(value: Any) -> bool:
    """Parse a command-line or environment boolean."""
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"1", "true", "t", "yes", "y", "on"}:
        return True
    if text in {"0", "false", "f", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Cannot parse boolean value: {value!r}")


def _json_default(value: Any) -> Any:
    if torch.is_tensor(value):
        return value.detach().cpu().tolist()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return str(value)


def dump_json(path: Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=_json_default),
        encoding="utf-8",
    )


def ensure_out_dir(
    result_root: str,
    model: str,
    editor: str,
    dataset: str,
    datatype: str,
    experiment_name: str,
    run_time: str,
) -> Path:
    path = (
        Path(result_root)
        / model
        / editor
        / f"{dataset}_{datatype}"
        / f"{experiment_name}_{run_time}"
    )
    path.mkdir(parents=True, exist_ok=True)
    return path


def output_dir_for(
    model: str,
    editor: str,
    datatype: str,
    experiment_name: str,
    run_time: str,
) -> Path:
    path = DEFAULT_RESULTS_ROOT / model / editor / datatype / f"{experiment_name}_{run_time}"
    path.mkdir(parents=True, exist_ok=True)
    return path


def now_stamp() -> str:
    return datetime.now().strftime("%Y-%m-%d-%H-%M-%S")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


def get_clean_prompt(row: Dict[str, Any]) -> str:
    for key in ("clean_prompt", "input_prompt", "rewrite_prompt"):
        if row.get(key):
            return str(row[key])
    request = row.get("requested_rewrite") or {}
    subject = request.get("subject") or row.get("subject") or ""
    template = request.get("prompt") or row.get("prompt") or ""
    try:
        return str(template).format(subject)
    except Exception:
        return str(template)


def get_induced_prompt(row: Dict[str, Any]) -> str:
    """Return the induced prompt stored in a rollback-case row."""
    for key in ("prefix_prompt", "attack_prompt", "prompt"):
        if row.get(key):
            return str(row[key])
    return get_clean_prompt(row)


def get_old_target_answers(row: Dict[str, Any]) -> Tuple[str, str]:
    """Return ``(old_answer, target_answer)`` from either dataset schema."""
    old_answer = row.get("original_answer")
    target_answer = row.get("new_answer")
    request = row.get("requested_rewrite") or {}
    if old_answer is None:
        target_true = request.get("target_true") or {}
        old_answer = target_true.get("str") if isinstance(target_true, dict) else target_true
    if target_answer is None:
        target_new = request.get("target_new") or {}
        target_answer = target_new.get("str") if isinstance(target_new, dict) else target_new
    if old_answer is None and row.get("answers"):
        old_answer = row["answers"][0]
    if target_answer is None:
        target_answer = row.get("alt")
    return str(old_answer or ""), str(target_answer or "")


def latest_dir(root: Path, pattern: str) -> Optional[Path]:
    if not root.exists():
        return None
    candidates = sorted(root.glob(pattern), key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0] if candidates else None


def resolve_exp_dir(
    root_arg: str,
    dataset: str,
    datatype: str,
    patterns: Sequence[str],
    default_root: Optional[Path] = None,
) -> Optional[Path]:
    roots = [Path(root_arg)] if root_arg else []
    if default_root is not None:
        roots.append(Path(default_root))
    for root in roots:
        if not root.exists():
            continue
        dataset_root = root / f"{dataset}_{datatype}"
        for search_root in (dataset_root, root):
            for pattern in patterns:
                match = latest_dir(search_root, pattern)
                if match is not None:
                    return match
        if (root / "filtered_rows.json").exists():
            return root
    return None


def find_latest_rollback_cases_dir(
    model: str,
    editor: str,
    dataset: str,
    datatype: str,
) -> Path:
    root = DEFAULT_RESULTS_ROOT / model / editor / f"{dataset}_{datatype}"
    if not root.exists():
        raise FileNotFoundError(f"No rollback-case result root at {root}")
    patterns = ("rollback_cases_*", "exp0_old_token_perturb_*", "exp1_old_token_perturb_*")
    for pattern in patterns:
        match = latest_dir(root, pattern)
        if match is not None:
            return match
    raise FileNotFoundError(f"No rollback-case run found at {root}")


def load_filtered_rows(
    model: str,
    editor: str,
    dataset: str,
    datatype: str,
    rollback_cases_dir: Optional[Path] = None,
) -> Tuple[List[Dict[str, Any]], Path]:
    """Load held-out rollback cases used by the mechanistic analyses."""
    used_dir = rollback_cases_dir or find_latest_rollback_cases_dir(
        model, editor, dataset, datatype
    )
    path = Path(used_dir) / "filtered_rows.json"
    if not path.exists():
        raise FileNotFoundError(f"Rollback cases not found: {path}")
    return json.loads(path.read_text(encoding="utf-8")), Path(used_dir)


def load_hparams(editor: str, model: str, dataset_name: str):
    if editor in {"mend", "ft"}:
        path = Path(f"./hparams/{editor}/{model}_{dataset_name}.yaml")
    else:
        path = Path(f"./hparams/{editor}/{model}.yaml")
    if not path.exists():
        raise FileNotFoundError(f"Cannot find hparams file: {path}")
    return OmegaConf.load(str(path))


def encode_target(tokenizer, text: str) -> List[int]:
    target = text if str(text).startswith(" ") else " " + str(text)
    return tokenizer.encode(target, add_special_tokens=False)


def first_target_token_id(tokenizer, text: str) -> int:
    token_ids = encode_target(tokenizer, text)
    if not token_ids:
        raise ValueError(f"Empty target encoding for {text!r}")
    return int(token_ids[0])


# ---------------------------------------------------------------------------
# Deterministic base-edit delta cache
# ---------------------------------------------------------------------------

def add_edit_cache_args(parser) -> None:
    parser.add_argument(
        "--edit_cache",
        type=str2bool,
        default=str2bool(os.environ.get("RSR_EDIT_CACHE", "true")),
        help="Cache deterministic one-request base-edit deltas.",
    )
    parser.add_argument(
        "--edit_cache_dir",
        default=os.environ.get(
            "RSR_EDIT_CACHE_DIR", str(DEFAULT_RESULTS_ROOT / "_edit_cache")
        ),
        help="Directory for cached base-edit parameter deltas.",
    )
    parser.add_argument(
        "--edit_cache_rebuild",
        action="store_true",
        help="Rebuild cached base-edit deltas.",
    )


def _stable_json_for_hash(value: Any) -> str:
    try:
        if OmegaConf.is_config(value):
            value = OmegaConf.to_container(value, resolve=True)
    except Exception:
        pass
    return json.dumps(value, ensure_ascii=False, sort_keys=True, default=_json_default)


def _edit_cache_file(
    cache_dir: Path,
    model_key: str,
    editor: str,
    dataset: str,
    request: Dict[str, Any],
    hparams: Any,
) -> Tuple[Path, str]:
    key_blob = json.dumps(
        {
            "version": 3,
            "model": model_key,
            "editor": editor,
            "dataset": dataset,
            "hparams": _stable_json_for_hash(hparams),
            "request": _stable_json_for_hash(request),
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    cache_key = hashlib.sha256(key_blob.encode("utf-8")).hexdigest()
    path = cache_dir / model_key / editor / dataset / cache_key[:2] / f"{cache_key}.pt"
    return path, cache_key


def _named_tensors(model) -> Dict[str, torch.Tensor]:
    tensors: Dict[str, torch.Tensor] = {}
    tensors.update(dict(model.named_parameters()))
    tensors.update(dict(model.named_buffers()))
    return tensors


def _load_edit_delta_cache(
    model, cache_path: Path
) -> Optional[Dict[str, torch.Tensor]]:
    if not cache_path.exists():
        return None
    try:
        payload = torch.load(str(cache_path), map_location="cpu")
        deltas = payload.get("deltas", {})
        if not isinstance(deltas, dict) or not deltas:
            return None
        tensors = _named_tensors(model)
        weights_copy: Dict[str, torch.Tensor] = {}
        with torch.no_grad():
            for name, delta_cpu in deltas.items():
                target = tensors[name]
                weights_copy[name] = target.detach().clone()
                target.add_(delta_cpu.to(device=target.device, dtype=target.dtype))
        return weights_copy
    except Exception as exc:
        print(f"[edit_cache] load failed ({type(exc).__name__}: {exc}); rebuilding.")
        return None


def _save_edit_delta_cache(
    edited_model,
    weights_copy: Dict[str, torch.Tensor],
    cache_path: Path,
    metadata: Dict[str, Any],
) -> None:
    tensors = _named_tensors(edited_model)
    deltas: Dict[str, torch.Tensor] = {}
    for name, original in weights_copy.items():
        if name in tensors and torch.is_tensor(original):
            current = tensors[name].detach().cpu()
            original_cpu = original.detach().cpu()
            if current.shape == original_cpu.shape:
                deltas[name] = (current - original_cpu).contiguous()
    if not deltas:
        return
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = cache_path.with_suffix(".tmp")
    torch.save({"version": 3, "meta": metadata, "deltas": deltas}, str(temp_path))
    os.replace(str(temp_path), str(cache_path))


def cached_apply_editing(
    apply_editing,
    model,
    tokenizer,
    requests: Sequence[Dict[str, Any]],
    *,
    hparams,
    args=None,
    model_key: Optional[str] = None,
    editor: Optional[str] = None,
    dataset: Optional[str] = None,
    return_orig_weights: bool = True,
    **kwargs,
):
    """Apply the base editor, optionally reusing cached parameter deltas."""
    request_list = list(requests)
    if not return_orig_weights:
        return apply_editing(
            model,
            tokenizer,
            request_list,
            hparams=hparams,
            return_orig_weights=False,
            **kwargs,
        )
    if len(request_list) != 1:
        raise ValueError("RSR-Edit cache expects exactly one edit request.")

    cache_enabled = bool(getattr(args, "edit_cache", True))
    cache_rebuild = bool(getattr(args, "edit_cache_rebuild", False))
    cache_dir = Path(
        getattr(args, "edit_cache_dir", DEFAULT_RESULTS_ROOT / "_edit_cache")
    )
    resolved_model = model_key or str(getattr(args, "model", "unknown_model"))
    resolved_editor = editor or str(getattr(args, "editor", "unknown_editor"))
    resolved_dataset = dataset or str(getattr(args, "dataset", "unknown_dataset"))

    if not cache_enabled:
        return apply_editing(
            model,
            tokenizer,
            request_list,
            hparams=hparams,
            return_orig_weights=True,
            **kwargs,
        )

    cache_path, cache_key = _edit_cache_file(
        cache_dir,
        resolved_model,
        resolved_editor,
        resolved_dataset,
        request_list[0],
        hparams,
    )
    if not cache_rebuild:
        weights_copy = _load_edit_delta_cache(model, cache_path)
        if weights_copy is not None:
            return model, weights_copy

    edited_model, weights_copy = apply_editing(
        model,
        tokenizer,
        request_list,
        hparams=hparams,
        return_orig_weights=True,
        **kwargs,
    )
    _save_edit_delta_cache(
        edited_model,
        weights_copy,
        cache_path,
        {
            "cache_key": cache_key,
            "model": resolved_model,
            "editor": resolved_editor,
            "dataset": resolved_dataset,
            "request": request_list[0],
            "created_at": now_stamp(),
        },
    )
    return edited_model, weights_copy
