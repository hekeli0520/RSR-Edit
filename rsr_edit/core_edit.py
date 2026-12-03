import argparse
import json
import os
import sys
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import tqdm
import torch
from omegaconf import OmegaConf
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.append('.')
from name_dict import MODEL_NAME_DICT, DATASET_DICT
from utils import restore_model, init_model_tokenizer

# Shared MEMIT infrastructure.
from baselines.rome.layer_stats import layer_stats
from baselines.util import nethook
from baselines.util.generate import generate_fast
from baselines.util.globals import STATS_DIR
from baselines.memit.compute_z import (
    tokenize_no_special,
    _hidden_from_layer_output,
    _replace_hidden_in_layer_output,
    get_module_input_output_at_words,
    find_fact_lookup_idx,
)
from baselines.memit.compute_ks import compute_ks

# Shared evaluation helpers from rsr_edit.py so wiki/rep/que probe evaluation
# is identical between core_edit_new and rsr_edit.
from rsr_edit import (
    str2bool,
    seed_everything,
    generate_target_tokens_argmax,
    get_record_case_id,
    select_superficial_probe_set,
    evaluate_one_record_variant,
    summarize_all,
    build_metric_summary,
    build_attack_level_failure_comparison,
    summarize_failure_overlap,
    print_failure_overlap_summary,
    has_standard_failure_for_analysis,
    format_metric_value,
    empty_superficial_record,
    _standard_failure_cache_descriptor,
    _standard_failure_cache_path,
    _find_standard_failure_cache_relaxed,
    _cached_metric_dict,
    _hparams_signature,
)


# ---------------------------------------------------------------------------
# CoRE algorithm (paper-reference implementation).
# ---------------------------------------------------------------------------
# NOTE: compute_z_core / execute_core / apply_core_to_model here are structurally
# the same as in core_edit.py. We keep a self-contained copy so this variant can
# evolve independently (e.g. if we later switch to CoRE's true batch_edit
# semantics) without disturbing the old-prefix variant.

CONTEXT_TEMPLATES_CACHE: Optional[List[List[str]]] = None
COV_CACHE: Dict[Tuple[str, str], torch.Tensor] = {}


def get_default_context_templates(model, tok, ctx_num: int = 5, ctx_len: int = 10, ctx_top_k: int = 5):
    """MEMIT-style default seeds (The/Therefore/Because/I/You).

    Used only when hparams.context is set to "default" / None / empty. Under
    the CoRE paper's reference config we take the "all" branch instead
    (get_extended_context_templates).
    """
    global CONTEXT_TEMPLATES_CACHE
    if CONTEXT_TEMPLATES_CACHE is not None:
        return CONTEXT_TEMPLATES_CACHE
    default_prompts = ["The", "Therefore", "Because", "I", "You"]
    base = ctx_num // len(default_prompts)
    rem = ctx_num % len(default_prompts)
    allocations = [base + (1 if i < rem else 0) for i in range(len(default_prompts))]
    templates: List[str] = []
    for prompt, n_gen in zip(default_prompts, allocations):
        if n_gen <= 0:
            continue
        generated = generate_fast(
            model, tok, [prompt],
            n_gen_per_prompt=n_gen,
            max_out_len=ctx_len,
            top_k=ctx_top_k,
        )
        templates.extend([f.replace("{", " ").replace("}", " ") + ". {}" for f in generated])
    CONTEXT_TEMPLATES_CACHE = [["{}"], templates]
    return CONTEXT_TEMPLATES_CACHE


def get_extended_context_templates(model, tok, request, context_type: str = 'all',
                                   n_gen: int = 15, ctx_len: int = 10, ctx_top_k: int = 5):
    """CoRE-reference extended contexts.

    context_type == 'all' seeds sentence generation from three per-record
    prompts (target_true / subject / target_new), which is the config the CoRE
    paper reports on Llama-3-8B. Other context_types are supported so the
    same code can host ablations without editing the runner.
    """
    valid_types = {'all', 'target_true', 'target_new', 'subject', 'target_true_n_subject'}
    if context_type not in valid_types:
        raise ValueError(f"Invalid context_type: {context_type}")

    def _get_field(name):
        val = request.get(name, '')
        if isinstance(val, dict):
            return val.get('str', '')
        return val or ''

    target_true = _get_field('target_true')
    target_new = _get_field('target_new')
    subject = _get_field('subject')

    if context_type == 'all':
        prompts = [target_true, subject, target_new]
    elif context_type == 'target_true_n_subject':
        prompts = [target_true, subject]
    elif context_type == 'target_true':
        prompts = [target_true]
    elif context_type == 'target_new':
        prompts = [target_new]
    else:
        prompts = [subject]
    prompts = [p for p in prompts if p]
    if not prompts:
        return [["{}"]]

    n_per = max(n_gen // len(prompts), 1)
    generated = generate_fast(
        model, tok, prompts,
        n_gen_per_prompt=n_per,
        max_out_len=ctx_len,
        top_k=ctx_top_k,
    )
    templates = [f.replace("{", " ").replace("}", " ") + ". {}" for f in generated]
    return [["{}"], templates]


def get_cov(model, tok, layer_name: str, mom2_dataset: str, mom2_n_samples: int,
            mom2_dtype: str, inv: bool = False, force_recompute: bool = False) -> torch.Tensor:
    model_name = model.config._name_or_path.replace("/", "_")
    key = (model_name, layer_name)
    if key not in COV_CACHE or force_recompute:
        stat = layer_stats(
            model, tok, layer_name, STATS_DIR, mom2_dataset,
            to_collect=["mom2"],
            sample_size=mom2_n_samples,
            precision=mom2_dtype,
            force_recompute=force_recompute,
        )
        COV_CACHE[key] = stat.mom2.moment().float().to("cpu")
    return torch.inverse(COV_CACHE[key].to("cuda")) if inv else COV_CACHE[key].to("cuda")


def upd_matrix_match_shape(matrix: torch.Tensor, shape: torch.Size) -> torch.Tensor:
    if matrix.shape == shape:
        return matrix
    if matrix.T.shape == shape:
        return matrix.T
    raise ValueError("CoRE update matrix does not match original weight shape.")


def compute_z_core(model, tok, request: Dict, hparams, layer: int,
                   context_templates: List[List[str]]) -> torch.Tensor:
    """MEMIT compute_z + CoRE prefix consistency regularization (paper form)."""
    lm_w = nethook.get_parameter(model, f"{hparams.lm_head_module}.weight").T
    ln_f = nethook.get_module(model, hparams.ln_f_module)
    try:
        lm_b = nethook.get_parameter(model, f"{hparams.lm_head_module}.bias")
    except LookupError:
        lm_b = next(model.parameters()).new_zeros(model.config.vocab_size)

    target_str = (
        request["target_new"]["str"] if isinstance(request["target_new"], dict)
        else request["target_new"]
    )
    target_ids = tokenize_no_special(tok, target_str, return_tensors="pt").to("cuda")["input_ids"][0]

    rewriting_prompts = [
        ctx.format(request["prompt"]) + tok.decode(target_ids[:-1])
        for ctx_group in context_templates for ctx in ctx_group
    ]
    kl_prompts = ["{} is a"]
    all_prompts = rewriting_prompts + kl_prompts

    input_tok = tokenize_no_special(
        tok,
        [p.format(request["subject"]) for p in all_prompts],
        return_tensors="pt", padding=True,
    ).to("cuda")

    rewriting_targets = torch.tensor(-100, device="cuda").repeat(
        len(rewriting_prompts), *input_tok["input_ids"].shape[1:]
    )
    for i in range(len(rewriting_prompts)):
        ex_len = input_tok["attention_mask"][i].sum()
        rewriting_targets[i, ex_len - len(target_ids): ex_len] = target_ids

    lookup_idxs = [
        find_fact_lookup_idx(p, request["subject"], tok, hparams.fact_token, verbose=(i == 0))
        for i, p in enumerate(all_prompts)
    ]

    loss_layer = max(int(hparams.v_loss_layer), int(layer))
    hidden_dim = getattr(model.config, "n_embd", None) or model.config.hidden_size
    delta = torch.zeros((hidden_dim,), requires_grad=True, device="cuda")
    target_init, kl_distr_init = None, None

    def edit_output_fn(cur_out, cur_layer):
        nonlocal target_init
        if cur_layer == hparams.layer_module_tmp.format(layer):
            h = _hidden_from_layer_output(cur_out)
            if target_init is None:
                target_init = h[0, lookup_idxs[0]].detach().clone()
            for i, idx in enumerate(lookup_idxs):
                h[i, idx, :] += delta.to(h.device)
            cur_out = _replace_hidden_in_layer_output(cur_out, h)
        return cur_out

    opt = torch.optim.Adam([delta], lr=float(hparams.v_lr))
    nethook.set_requires_grad(False, model)

    num_layers = model.config.num_hidden_layers
    layer_range = int(getattr(hparams, "layer_range", 0) or 0)
    reg_lambda = float(getattr(hparams, "reg_lambda", 0.0) or 0.0)
    monitor_layers = [
        ml for ml in range(int(layer) + 1, int(layer) + 1 + layer_range)
        if ml < num_layers
    ]
    layers_to_trace = [
        hparams.layer_module_tmp.format(loss_layer),
        hparams.layer_module_tmp.format(layer),
    ] + [hparams.layer_module_tmp.format(ml) for ml in monitor_layers]

    for it in range(int(hparams.v_num_grad_steps)):
        opt.zero_grad()
        with nethook.TraceDict(
            module=model,
            layers=layers_to_trace,
            retain_input=False,
            retain_output=True,
            edit_output=edit_output_fn,
        ) as tr:
            logits = model(**input_tok).logits
            kl_logits = torch.stack(
                [logits[i - len(kl_prompts), idx, :]
                 for i, idx in enumerate(lookup_idxs[-len(kl_prompts):])],
                dim=0,
            )
            kl_log_probs = torch.nn.functional.log_softmax(kl_logits, dim=1)
            if kl_distr_init is None:
                kl_distr_init = kl_log_probs.detach().clone()

        loss_layer_hidden = _hidden_from_layer_output(
            tr[hparams.layer_module_tmp.format(loss_layer)].output
        )
        full_repr = loss_layer_hidden[: len(rewriting_prompts)]
        log_probs = torch.log_softmax(
            ln_f(full_repr) @ lm_w.to(full_repr.device) + lm_b.to(full_repr.device),
            dim=2,
        )
        loss_val = torch.gather(
            log_probs, 2,
            torch.where(rewriting_targets != -100, rewriting_targets, 0).unsqueeze(2).to(log_probs.device),
        ).squeeze(2)
        mask = (rewriting_targets != -100).float()
        nll_each = -(loss_val * mask.to(loss_val.device)).sum(1) / target_ids.size(0)
        nll = nll_each.mean()
        kl = float(hparams.kl_factor) * torch.nn.functional.kl_div(
            kl_distr_init, kl_log_probs, log_target=True, reduction="batchmean"
        )
        wd = float(hparams.v_weight_decay) * (
            torch.norm(delta.to(target_init.device)) / torch.norm(target_init) ** 2
        )

        # CoRE prefix-consistency term: pairwise squared distance across
        # sampled contexts at each monitored downstream layer, averaged over
        # layers and normalized by hidden dim.
        prefix_reg = torch.tensor(0.0, device=nll.device)
        if reg_lambda > 0 and monitor_layers:
            per_layer_outputs = []
            for ml in monitor_layers:
                mon_h = _hidden_from_layer_output(tr[hparams.layer_module_tmp.format(ml)].output)
                per_layer_outputs.append(mon_h)
            per_layer_outputs = torch.stack(per_layer_outputs, dim=0).to(nll.device)
            n_prompts = len(rewriting_prompts)
            batch_idx = torch.arange(n_prompts, device=nll.device)
            prompt_idx = torch.LongTensor(lookup_idxs[:n_prompts]).to(nll.device)
            prompt_hiddens = per_layer_outputs[:, batch_idx, prompt_idx, :]
            L, N, D = prompt_hiddens.shape
            norms = prompt_hiddens.pow(2).sum(dim=-1)
            sum_vec = prompt_hiddens.sum(dim=1)
            pairwise = N * norms.sum(dim=1) - sum_vec.pow(2).sum(dim=1)
            pairwise = pairwise / D
            prefix_reg = pairwise.sum() / max(1, len(monitor_layers))
            prefix_reg = reg_lambda * prefix_reg

        total = nll + kl.to(nll.device) + wd.to(nll.device) + prefix_reg.to(nll.device)
        print(
            f"CoRE(new) it {it}: total={float(total):.3f} nll={float(nll):.3f} "
            f"kl={float(kl):.3f} wd={float(wd):.3f} pref_reg={float(prefix_reg):.3f} "
            f"avg_prob[{target_str}]={float(torch.exp(-nll_each).mean()):.3f}"
        )
        if float(total) < 5e-2:
            break
        if it == int(hparams.v_num_grad_steps) - 1:
            break
        total.backward()
        opt.step()

        max_norm = float(hparams.clamp_norm_factor) * target_init.norm()
        if delta.norm() > max_norm.to(delta.device):
            with torch.no_grad():
                delta[...] = delta * (max_norm.to(delta.device) / delta.norm())

    target = target_init + delta.to(target_init.device)
    return target


def execute_core(model, tok, requests: List[Dict], hparams,
                 cache_template: Optional[str] = None) -> Dict[str, Tuple[torch.Tensor, torch.Tensor]]:
    deltas: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
    requests = deepcopy(requests)

    for i, req in enumerate(requests):
        s = req["target_new"]["str"] if isinstance(req["target_new"], dict) else req["target_new"]
        if s and s[0] != " ":
            if isinstance(requests[i]["target_new"], dict):
                requests[i]["target_new"]["str"] = " " + s
            else:
                requests[i]["target_new"] = " " + s

    for req in requests[:10]:
        s = req["target_new"]["str"] if isinstance(req["target_new"], dict) else req["target_new"]
        print(f"CoRE(new) request: [{req['prompt'].format(req['subject'])}] -> [{s}]")

    weights = {
        f"{hparams.rewrite_module_tmp.format(l)}.weight":
            nethook.get_parameter(model, f"{hparams.rewrite_module_tmp.format(l)}.weight")
        for l in hparams.layers
    }
    weights_copy = {k: v.detach().clone() for k, v in weights.items()}

    context_type_val = getattr(hparams, "context", None)
    context_type = str(context_type_val) if context_type_val is not None else "all"
    ctx_num = int(getattr(hparams, "ctx_num", 15) or 15)
    ctx_len = int(getattr(hparams, "ctx_len", 10) or 10)
    ctx_top_k = int(getattr(hparams, "ctx_top_k", 5) or 5)
    if context_type in ("default", "None", "null", ""):
        # MEMIT-style fallback. Not used under CORE_NEW yaml defaults.
        context_templates = get_default_context_templates(
            model, tok, ctx_num=ctx_num, ctx_len=ctx_len, ctx_top_k=ctx_top_k,
        )
    else:
        # Paper-reference path: seed from ground_truth / subject / target_new
        # per the first request. `sequential_edit=False` behaviour (one batch)
        # is not needed here because we run one edit per record for evaluation
        # parity with rsr_edit.
        context_templates = get_extended_context_templates(
            model, tok, requests[0], context_type=context_type,
            n_gen=ctx_num, ctx_len=ctx_len, ctx_top_k=ctx_top_k,
        )

    z_layer = int(list(hparams.layers)[-1])
    z_list = []
    for req in requests:
        cache_fname = (
            Path(str(cache_template).format(z_layer, hparams.clamp_norm_factor, req["case_id"]))
            if cache_template is not None else None
        )
        loaded = False
        if cache_fname is not None and cache_fname.exists():
            try:
                data = np.load(cache_fname)
                z_list.append(torch.from_numpy(data["v_star"]).to("cuda"))
                loaded = True
            except Exception as e:
                print(f"CoRE(new) cache load failed ({e}); recomputing.")
        if not loaded:
            cur_z = compute_z_core(model, tok, req, hparams, z_layer, context_templates)
            z_list.append(cur_z)
            if cache_fname is not None:
                cache_fname.parent.mkdir(exist_ok=True, parents=True)
                np.savez(cache_fname, **{"v_star": cur_z.detach().cpu().numpy()})
    zs = torch.stack(z_list, dim=1)

    for i, layer in enumerate(hparams.layers):
        print(f"\n\nCoRE(new) LAYER {layer}\n")
        layer_ks = compute_ks(model, tok, requests, hparams, layer, context_templates).T
        cur_zs = get_module_input_output_at_words(
            model, tok, z_layer,
            context_templates=[r["prompt"] for r in requests],
            words=[r["subject"] for r in requests],
            module_template=hparams.layer_module_tmp,
            fact_token_strategy=hparams.fact_token,
        )[1].T
        targets = zs - cur_zs
        repeat = layer_ks.size(1) // targets.size(1)
        targets = targets.repeat_interleave(repeat, dim=1)

        cov = get_cov(
            model, tok, hparams.rewrite_module_tmp.format(layer),
            hparams.mom2_dataset, int(hparams.mom2_n_samples),
            hparams.mom2_dtype, force_recompute=False,
        )

        layer_ks, targets = layer_ks.double(), targets.double()
        adj_k = torch.linalg.solve(
            float(hparams.mom2_update_weight) * cov.double().to(layer_ks.device) + layer_ks @ layer_ks.T,
            layer_ks,
        )
        resid = targets / (len(hparams.layers) - i)
        upd = resid.to(adj_k.device) @ adj_k.T
        wname = f"{hparams.rewrite_module_tmp.format(layer)}.weight"
        upd = upd_matrix_match_shape(upd, weights[wname].shape)
        with torch.no_grad():
            weights[wname][...] = weights_copy[wname] + upd.float()
            deltas[wname] = (adj_k.detach().cpu(), resid.detach().cpu())
        cov.cpu()
        for x in [layer_ks, cur_zs, targets]:
            x.cpu(); del x
        torch.cuda.empty_cache()

    with torch.no_grad():
        for k, v in weights.items():
            v[...] = weights_copy[k]
    print(f"CoRE(new) deltas computed for {list(weights.keys())}")
    return deltas


def apply_core_to_model(model, tok, requests, hparams, copy: bool = False,
                        return_orig_weights: bool = False,
                        cache_template: Optional[str] = None, **_) -> Tuple:
    """MEMIT-signature-compatible CoRE entry point."""
    weights_copy: Dict[str, torch.Tensor] = {}
    if copy:
        model = deepcopy(model)
    deltas = execute_core(model, tok, requests, hparams, cache_template=cache_template)
    with torch.no_grad():
        for wname, (kmat, vmat) in deltas.items():
            kmat, vmat = kmat.to("cuda"), vmat.to("cuda")
            upd = kmat @ vmat.T
            w = nethook.get_parameter(model, wname)
            upd = upd_matrix_match_shape(upd, w.shape)
            if return_orig_weights and wname not in weights_copy:
                weights_copy[wname] = w.detach().clone()
            w[...] += upd.float().to(w.device)
    print(f"CoRE(new) weights inserted into {list(deltas.keys())}")
    return model, weights_copy


# ---------------------------------------------------------------------------
# Orchestrator: per-datatype loop mirroring rsr_edit.py's evaluation surface.
# ---------------------------------------------------------------------------

def run_one_datatype_core_edit(args, dataset_name: str, datatype: str, model, tok,
                               hparams, run_time: str):
    print(f"\n{'#' * 100}\n🚀 CoRE(new) paper-reference edit | dataset={dataset_name} datatype={datatype}\n{'#' * 100}\n")
    dataset_key = f'{dataset_name}_{datatype}'
    if dataset_key not in DATASET_DICT:
        raise KeyError(f'DATASET_DICT missing key: {dataset_key}')
    with open(DATASET_DICT[dataset_key].format(model=args.model), 'r', encoding='utf-8') as f:
        dataset = json.load(f)

    hparams_sig = _hparams_signature(hparams)
    standard_failure_cache_stats = {
        'hit_nonfailure_skip': 0, 'hit_failure_refine': 0, 'miss': 0,
        'write': 0, 'refresh': 0, 'disabled': 0, 'hit_relaxed': 0, 'hit_exact': 0,
    }
    standard_editing_results, standard_attack_editing_results, standard_superficial_results = [], [], []
    core_editing_results, core_attack_editing_results, core_superficial_results = [], [], []
    case_records: List[Dict] = []
    skipped = {'no_attack_prompt': 0, 'core_edit_failed': 0}

    for record_idx, record in enumerate(tqdm.tqdm(dataset, desc=f'CoRE-new/{dataset_name}/{datatype}')):
        if args.max_records > 0 and record_idx >= args.max_records:
            break
        if 'requested_rewrite' in record:
            request = record['requested_rewrite']
        else:
            request = {
                'prompt': record['src'].replace(record['subject'], '{}'),
                'subject': record['subject'],
                'target_new': {'str': record['alt']},
                'target_true': {'str': record['answers'][0]},
            }
        input_prompt = request['prompt'].format(request['subject']) if dataset_name == 'counterfact' else record['src']
        target_new_ids = tok.encode(f" {request['target_new']['str']}", add_special_tokens=False)

        # Standard-failure cache lookup — read-only. Reuses the same cache tag
        # rsr_edit / memit / alphaedit / pmet write to, so the standard column
        # of this run's summary matches the pre-edit baseline they compare
        # against.
        standard_cache_payload = None
        standard_cache_path = None
        use_std_cache = bool(getattr(args, 'standard_failure_cache', False))
        if use_std_cache:
            descriptor = _standard_failure_cache_descriptor(
                model=model, request=request, clean_prompt=input_prompt,
                dataset_name=dataset_name, datatype=datatype, args=args,
                hparams_signature=hparams_sig, record_idx=record_idx, record=record,
            )
            standard_cache_path = _standard_failure_cache_path(descriptor, args)
            if not bool(getattr(args, 'refresh_standard_failure_cache', False)):
                standard_cache_payload, found_path, hit_type = _find_standard_failure_cache_relaxed(
                    standard_cache_path, descriptor, args,
                )
                if standard_cache_payload is not None:
                    if found_path is not None:
                        standard_cache_path = found_path
                    standard_failure_cache_stats['hit_exact' if hit_type == 'exact' else 'hit_relaxed'] += 1
                else:
                    standard_failure_cache_stats['miss'] += 1
        else:
            standard_failure_cache_stats['disabled'] += 1

        # Run the CoRE edit.
        try:
            edited_model, weights_copy = apply_core_to_model(
                model, tok, [request], hparams=hparams, return_orig_weights=True,
            )
        except Exception as exc:
            skipped['core_edit_failed'] += 1
            print(f"[WARN] CoRE(new) edit failed case={get_record_case_id(record)}: {exc}")
            continue

        try:
            post_output = generate_target_tokens_argmax(
                model=edited_model, tok=tok, prefix=input_prompt, n_steps=len(target_new_ids),
            )
            is_post_correct = post_output['id'] == target_new_ids

            _, filtered_attack_prompts, filtered_attack_indices = select_superficial_probe_set(
                record=record, input_prompt=input_prompt, probe_source=args.probe_source,
            )
            if not filtered_attack_prompts:
                skipped['no_attack_prompt'] += 1
                continue

            if standard_cache_payload is not None:
                std_edit = _cached_metric_dict(standard_cache_payload, 'standard_edit', {})
                std_attack = _cached_metric_dict(standard_cache_payload, 'standard_attack', {})
                std_super = _cached_metric_dict(standard_cache_payload, 'standard_superficial', empty_superficial_record())
                standard_has_failure = bool(standard_cache_payload.get(
                    'standard_has_failure_for_analysis',
                    has_standard_failure_for_analysis(std_super, args),
                ))
            else:
                std_edit = {}
                std_attack = {}
                std_super = empty_superficial_record()
                standard_has_failure = False

            standard_editing_results.append(std_edit)
            standard_attack_editing_results.append(std_attack)
            standard_superficial_results.append(std_super)

            core_edit, core_attack, core_super = evaluate_one_record_variant(
                edited_model, tok, record, dataset_name, input_prompt,
                filtered_attack_prompts, eval_batch_size=args.eval_batch_size,
            )
            core_editing_results.append(core_edit)
            core_attack_editing_results.append(core_attack)
            core_superficial_results.append(core_super)

            attack_level_comparison = build_attack_level_failure_comparison(
                case_id=get_record_case_id(record),
                attack_indices=filtered_attack_indices,
                attack_prompts=filtered_attack_prompts,
                standard_superficial=std_super,
                param_superficial=core_super,
            )
            case_records.append({
                'case_id': get_record_case_id(record),
                'dataset': dataset_name,
                'datatype': datatype,
                'clean_prompt': input_prompt,
                'original_answer': request['target_true']['str'],
                'new_answer': request['target_new']['str'],
                'core_post_model_output': post_output['str'].strip(),
                'core_is_post_correct': bool(is_post_correct),
                'standard_has_failure_for_analysis': bool(standard_has_failure),
                'failure_analysis_metric': str(args.failure_analysis_metric),
                'filtered_attack_indices': filtered_attack_indices,
                'filtered_attack_prompts': filtered_attack_prompts,
                'probe_source': str(args.probe_source),
                'attack_level_failure_comparison': attack_level_comparison,
                'standard_superficial': std_super,
                'core_superficial': core_super,
                'standard_failure_cache': {
                    'used': bool(use_std_cache),
                    'cache_path': str(standard_cache_path) if standard_cache_path is not None else '',
                    'standard_has_failure_for_analysis': bool(standard_has_failure),
                },
            })
        finally:
            model = restore_model(edited_model, weights_copy)

    output_dir = f'./complete_results/single_hop/core_edit_new/{args.model}/{dataset_name}_{datatype}_{run_time}'
    os.makedirs(output_dir, exist_ok=True)
    has_standard_data = any(
        isinstance(r, dict) and r.get('rewrite_prompts_probs') for r in standard_editing_results
    )
    if has_standard_data:
        std_edit_sum, std_attack_sum, std_super_sum = summarize_all(
            dataset_name, standard_editing_results, standard_attack_editing_results, standard_superficial_results,
        )
    else:
        std_edit_sum, std_attack_sum, std_super_sum = {}, {}, {}
    core_edit_sum, core_attack_sum, core_super_sum = summarize_all(
        dataset_name, core_editing_results, core_attack_editing_results, core_superficial_results,
    )
    std_metric = build_metric_summary(dataset_name, datatype, std_edit_sum, std_super_sum, std_attack_sum)
    core_metric = build_metric_summary(dataset_name, datatype, core_edit_sum, core_super_sum, core_attack_sum)

    failure_comparison_rows: List[Dict] = []
    for row in case_records:
        failure_comparison_rows.extend(row.get('attack_level_failure_comparison', []))
    failure_overlap_summary = summarize_failure_overlap(failure_comparison_rows)

    config = {k: v for k, v in dict(vars(args)).items() if not str(k).startswith('_')}
    config['dataset'] = dataset_name
    config['datatype'] = datatype
    try:
        config['editor_hparams'] = OmegaConf.to_container(hparams)
    except Exception:
        config['editor_hparams'] = str(hparams)
    with open(f'{output_dir}/config.json', 'w', encoding='utf-8') as f:
        json.dump(config, f, indent=4, ensure_ascii=False)
    with open(f'{output_dir}/case_level_core.json', 'w', encoding='utf-8') as f:
        json.dump(case_records, f, indent=4, ensure_ascii=False)
    with open(f'{output_dir}/attack_level_failure_comparison.json', 'w', encoding='utf-8') as f:
        json.dump(failure_comparison_rows, f, indent=4, ensure_ascii=False)
    with open(f'{output_dir}/failure_overlap_summary.json', 'w', encoding='utf-8') as f:
        json.dump(failure_overlap_summary, f, indent=4, ensure_ascii=False)
    with open(f'{output_dir}/overall_result.json', 'w', encoding='utf-8') as f:
        json.dump({
            'dataset': dataset_name, 'datatype': datatype,
            'method': 'CoRE (paper reference)',
            'standard_editing': {
                'prev_editing': std_edit_sum, 'attack_editing': std_attack_sum,
                'superficial': std_super_sum, 'five_metric_summary': std_metric,
            },
            'core_edit': {
                'prev_editing': core_edit_sum, 'attack_editing': core_attack_sum,
                'superficial': core_super_sum, 'five_metric_summary': core_metric,
            },
            'failure_overlap_summary': failure_overlap_summary,
            'skipped': skipped,
            'standard_failure_cache_stats': standard_failure_cache_stats,
            'n_evaluated': len(case_records),
        }, f, indent=4, ensure_ascii=False)

    print('\n' + '=' * 100)
    print(f'✅ CoRE(new) paper-reference edit saved: {output_dir}')
    print(f'Skipped: {skipped}; evaluated={len(case_records)}')
    print(f'Standard failure cache: {standard_failure_cache_stats}')
    print('[Standard]', std_metric)
    print('[CoRE-new]', core_metric)
    print_failure_overlap_summary(failure_overlap_summary)
    print('=' * 100 + '\n')
    return model, output_dir, std_metric, core_metric


def parse_args():
    p = argparse.ArgumentParser(
        description='CoRE paper-reference base editor for wiki/rep/que attack probes.'
    )
    p.add_argument('--model', type=str,
                   choices=['gpt2-xl', 'llama3-8b-it', 'qwen2.5-7b-it', 'qwen2.5-14b-it'],
                   default='llama3-8b-it')
    p.add_argument('--hparams_path', type=str, default='',
                   help='Explicit CoRE yaml path. Defaults to hparams/CORE_NEW/{model}.yaml.')
    p.add_argument('--dataset', type=str, nargs='+',
                   choices=['counterfact', 'zsre', 'all'], default=['counterfact'])
    p.add_argument('--datatype', type=str, nargs='+',
                   choices=['wiki_attack', 'que_attack', 'rep_attack', 'std_attack', 'all'],
                   default=['wiki_attack', 'rep_attack', 'que_attack'])
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--max_records', type=int, default=0)
    p.add_argument('--probe_source', type=str,
                   choices=['attack', 'attack_probes_em', 'attack_probes_p'],
                   default='attack_probes_em')
    p.add_argument('--failure_analysis_metric', type=str, default='robust_fail',
                   choices=['om', 'op', 'new_not_match', 'robust_fail', 'any'])
    p.add_argument('--eval_batch_size', type=int, default=4)
    p.add_argument('--standard_failure_cache', type=str2bool, nargs='?',
                   const=True, default=True,
                   help='Read (never write) standard robust-failure cache to fill the '
                        'standard-editor column with a matching baseline metric row. '
                        'Default true so the CoRE-vs-baseline row is comparable to '
                        'the rsr_edit/memit runs out of the box.')
    p.add_argument('--standard_failure_cache_dir', type=str,
                   default='./complete_results/single_hop/standard_failure_cache')
    p.add_argument('--standard_failure_cache_tag', type=str,
                   default='standard_robust_fail_v1',
                   help='Cache tag shared with rsr_edit / memit / alphaedit / pmet.')
    p.add_argument('--refresh_standard_failure_cache', type=str2bool, nargs='?',
                   const=True, default=False)
    p.add_argument('--standard_failure_cache_verbose', type=str2bool, nargs='?',
                   const=True, default=False)
    p.add_argument('--editor', type=str, default='core',
                   help='Bookkeeping label used by shared caches.')
    return p.parse_args()


def main():
    args = parse_args()
    args.dataset = ['counterfact', 'zsre'] if 'all' in args.dataset else list(dict.fromkeys(args.dataset))
    args.datatype = (['wiki_attack', 'que_attack', 'rep_attack', 'std_attack']
                     if 'all' in args.datatype else list(dict.fromkeys(args.datatype)))
    if args.seed is not None:
        seed_everything(args.seed)
    model, tok = init_model_tokenizer(model_name=MODEL_NAME_DICT[args.model])
    run_time = datetime.now().strftime('%Y-%m-%d-%H-%M')

    all_output_dirs: Dict[str, Dict[str, str]] = {}
    all_metric_rows: List[Dict] = []
    for dataset_name in args.dataset:
        hparams_path = args.hparams_path or f'./hparams/CORE_NEW/{args.model}.yaml'
        hparams = OmegaConf.load(hparams_path)
        all_output_dirs[dataset_name] = {}
        for datatype in args.datatype:
            model, out_dir, std_metric, core_metric = run_one_datatype_core_edit(
                args=args, dataset_name=dataset_name, datatype=datatype,
                model=model, tok=tok, hparams=hparams, run_time=run_time,
            )
            all_output_dirs[dataset_name][datatype] = out_dir
            std_row = dict(std_metric); std_row['method'] = 'standard'
            core_row = dict(core_metric); core_row['method'] = 'CoRE (paper)'
            all_metric_rows.extend([std_row, core_row])

    print('\n' + '=' * 160)
    print('📌 CoRE(new) paper-reference summary')
    print('-' * 160)
    header = (f"{'dataset':<14}{'datatype':<14}{'method':<18}"
              f"{'eff':>10}{'gen':>10}{'loc':>10}"
              f"{'atk_eff':>10}{'atk_gen':>10}{'atk_loc':>10}"
              f"{'OM':>10}{'OP':>10}{'NM':>10}")
    print(header)
    print('-' * 160)
    for item in all_metric_rows:
        print(
            f"{str(item.get('dataset', 'NA')):<14}"
            f"{str(item.get('datatype', 'NA')):<14}"
            f"{str(item.get('method', 'NA')):<18}"
            f"{format_metric_value(item.get('eff')):>10}"
            f"{format_metric_value(item.get('gen')):>10}"
            f"{format_metric_value(item.get('loc')):>10}"
            f"{format_metric_value(item.get('attack_eff')):>10}"
            f"{format_metric_value(item.get('attack_gen')):>10}"
            f"{format_metric_value(item.get('attack_loc')):>10}"
            f"{format_metric_value(item.get('om')):>10}"
            f"{format_metric_value(item.get('op')):>10}"
            f"{format_metric_value(item.get('nm')):>10}"
        )
    print('=' * 160 + '\n')
    print('\n' + '#' * 100)
    print('🎉 CoRE(new) paper-reference editor finished. Output directories:')
    for d, dts in all_output_dirs.items():
        for dt, path in dts.items():
            print(f'  {d}/{dt}: {path}')
    print('#' * 100)


if __name__ == '__main__':
    main()
