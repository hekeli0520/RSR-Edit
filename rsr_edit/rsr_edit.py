# -*- coding: utf-8 -*-
"""RSR-Edit core implementation.

This version keeps only the paper-facing pipeline and the controlled
experimental matrix used to test whether stage-specific refinement is necessary:
- base editor (reported automatically in every run);
- Direct-RM output-margin refinement;
- Uniform-HS hidden-state consistency at matched RSR locations;
- Random-Loc with matched layer/head counts and random early directions;
- RSR-Edit without gradient projection;
- full RSR-Edit, plus optional gradient-priority order controls.

Every refinement variant starts from the same base-edited model, updates the same
editable parameter scope, uses the same Rep localization prompt, optimizer, steps,
learning rate, and global clipping threshold, and writes independent multi-seed
mean ± sample-standard-deviation reports.
"""

import argparse
import csv
import gc
import hashlib
import json
import math
import os
import sys
import random
import re
from datetime import datetime
from pathlib import Path
from itertools import chain
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union
from contextlib import contextmanager, nullcontext
from collections import defaultdict
import numpy as np
import tqdm
import torch
from omegaconf import OmegaConf
from transformers import AutoModelForCausalLM, AutoTokenizer
sys.path.append('.')
from name_dict import *


from utils import restore_model, init_model_tokenizer

RSR_EDIT_NAME = 'RSR-Edit'
RSR_EDIT_FULL_NAME = 'Rollback Suppression Refinement'
RSR_EDIT_METHOD_ID = 'rsr_edit_early_middleprop_late_multirank_fast_thirds'


def str2bool(value):
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {'true', '1', 'yes', 'y', 'on'}:
        return True
    if text in {'false', '0', 'no', 'n', 'off'}:
        return False
    raise argparse.ArgumentTypeError(f'Expected a boolean value, but received: {value!r}')


@contextmanager
def _temporary_tokenizer_padding_side(tok, side: str = 'right'):
    """Temporarily set tokenizer padding without leaking global state."""
    old_side = getattr(tok, 'padding_side', None)
    tok.padding_side = str(side)
    try:
        yield
    finally:
        if old_side is not None:
            tok.padding_side = old_side


# --- CUDA caching-allocator control -----------------------------------------
# torch.cuda.empty_cache() never changes numerical results; it only returns
# cached blocks to the driver, which defeats PyTorch's caching allocator and
# forces slow re-allocation on the next op.  Calling it inside per-step /
# per-batch hot loops (as the original code did) is a well-known slowdown.
# We gate every hot-loop call behind an interval: 0 disables it entirely
# (fastest, relies on the caching allocator); N>0 clears every Nth iteration
# (a memory-safety valve for very large models that fragment over long runs).
_EMPTY_CACHE_INTERVAL = 0


def _maybe_empty_cache(i: int = 0) -> None:
    """Clear the CUDA cache only when the interval knob asks for it.

    i is a loop counter; when the interval is >0 the cache is cleared on
    iterations where ``i % interval == 0`` (default i=0 fires every call once
    enabled — used for short loops with no natural counter).
    """
    interval = _EMPTY_CACHE_INTERVAL
    if interval <= 0:
        return
    if not torch.cuda.is_available():
        return
    if int(i) % int(interval) == 0:
        torch.cuda.empty_cache()


def get_target_probability_2(
    model,
    tok,
    prefixes,
    targets,
    compare_targets=None,
    eval_batch_size: int = 1,
):
    """Return length-normalized full-answer probabilities.

    For each prompt--answer pair, the score is the geometric mean token
    probability

        exp((1 / |y|) * sum_t log p(y_t | x, y_<t)).

    This matches the answer-length-normalized NLL used by the rollback margin:
    old-answer preference holds iff mean_NLL(old) < mean_NLL(new).

    ``compare_targets`` is accepted for backward compatibility but does not
    alter scoring.  The previous implementation scored only the first
    divergent token and assigned a score of 1.0 when one answer tokenization
    was a prefix of the other; that could produce spurious high OP values.
    """
    if isinstance(prefixes, str):
        prefixes = [prefixes]
    else:
        prefixes = list(prefixes)
    if isinstance(targets, str):
        targets = [targets]
    else:
        targets = list(targets)
    if len(prefixes) != len(targets):
        raise ValueError(
            f'prefix/target length mismatch: {len(prefixes)} vs {len(targets)}'
        )
    if compare_targets is not None:
        if isinstance(compare_targets, str):
            compare_targets = [compare_targets]
        if len(compare_targets) != len(targets):
            raise ValueError(
                'compare_targets must be None, a string, or have the same '
                'length as targets.'
            )

    def encode_answer(answer):
        raw = '' if answer is None else str(answer)
        stripped = raw.lstrip()
        candidates = [(' ' + stripped) if stripped else raw, stripped]
        for candidate in candidates:
            ids = tok(candidate, add_special_tokens=False).get('input_ids', [])
            if ids:
                return [int(token_id) for token_id in ids]
        return []

    device = _model_input_device(model)
    pad_id = tok.pad_token_id
    if pad_id is None:
        pad_id = tok.eos_token_id if tok.eos_token_id is not None else 0
    bos_id = tok.bos_token_id
    scores = [0.0] * len(prefixes)
    batch_size = max(1, int(eval_batch_size))

    encoded_rows = []
    for index, (prefix, target) in enumerate(zip(prefixes, targets)):
        prefix_ids = [
            int(token_id)
            for token_id in tok(
                str(prefix), add_special_tokens=False
            ).get('input_ids', [])
        ]
        if not prefix_ids:
            prefix_ids = [int(bos_id if bos_id is not None else pad_id)]
        target_ids = encode_answer(target)
        if not target_ids:
            scores[index] = 0.0
            continue
        encoded_rows.append((index, prefix_ids, target_ids))

    for batch_start in range(0, len(encoded_rows), batch_size):
        rows = encoded_rows[batch_start:batch_start + batch_size]
        full_rows = [prefix_ids + target_ids for _, prefix_ids, target_ids in rows]
        max_len = max(len(ids) for ids in full_rows)
        input_ids = torch.full(
            (len(rows), max_len),
            int(pad_id),
            dtype=torch.long,
            device=device,
        )
        attention_mask = torch.zeros_like(input_ids)
        for row_index, ids in enumerate(full_rows):
            input_ids[row_index, :len(ids)] = torch.tensor(
                ids, dtype=torch.long, device=device
            )
            attention_mask[row_index, :len(ids)] = 1

        with torch.inference_mode():
            try:
                logits = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    use_cache=False,
                ).logits.float()
            except TypeError:
                logits = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                ).logits.float()
            log_probs = torch.log_softmax(logits, dim=-1)

        for row_index, (output_index, prefix_ids, target_ids) in enumerate(rows):
            prefix_len = len(prefix_ids)
            target_len = len(target_ids)
            positions = torch.arange(
                prefix_len - 1,
                prefix_len + target_len - 1,
                device=log_probs.device,
                dtype=torch.long,
            )
            target_tensor = torch.tensor(
                target_ids,
                device=log_probs.device,
                dtype=torch.long,
            )
            token_log_probs = log_probs[
                row_index, positions, target_tensor
            ]
            mean_log_prob = float(
                token_log_probs.mean().detach().cpu().item()
            )
            # Geometric-mean probability; comparison is equivalent to
            # comparing length-normalized sequence NLLs.
            scores[output_index] = float(math.exp(max(-80.0, min(0.0, mean_log_prob))))

        del logits, log_probs, input_ids, attention_mask
        _maybe_empty_cache(batch_start)

    return scores

def generate_target_tokens_argmax(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    prefix: str,
    n_steps: int = 1,
):
    """Greedily decode exactly ``n_steps`` tokens while reusing the KV cache.

    Unlike ``model.generate``, this loop does not stop early on EOS, matching the
    original fixed-length evaluation semantics while avoiding full-prefix
    recomputation at every token.
    """
    n_steps = max(0, int(n_steps))
    if n_steps == 0:
        return {'id': [], 'str': ''}

    device = _model_input_device(model)
    batch = tok(str(prefix), return_tensors='pt', add_special_tokens=False)
    batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
    attention_mask = batch.get('attention_mask')
    if attention_mask is None:
        attention_mask = torch.ones_like(batch['input_ids'], device=device)

    generated_ids: List[int] = []
    try:
        with torch.inference_mode():
            try:
                outputs = model(**batch, use_cache=True)
            except TypeError:
                outputs = model(**batch)
            past_key_values = getattr(outputs, 'past_key_values', None)
            if past_key_values is None:
                raise RuntimeError('Model did not return past_key_values.')

            next_token = outputs.logits[:, -1, :].argmax(dim=-1)
            generated_ids.append(int(next_token.item()))

            for _ in range(1, n_steps):
                attention_mask = torch.cat(
                    [
                        attention_mask,
                        torch.ones(
                            (attention_mask.shape[0], 1),
                            device=attention_mask.device,
                            dtype=attention_mask.dtype,
                        ),
                    ],
                    dim=1,
                )
                step_kwargs = {
                    'input_ids': next_token.view(-1, 1),
                    'attention_mask': attention_mask,
                    'past_key_values': past_key_values,
                    'use_cache': True,
                }
                try:
                    outputs = model(**step_kwargs)
                except TypeError:
                    step_kwargs.pop('attention_mask', None)
                    outputs = model(**step_kwargs)
                past_key_values = getattr(outputs, 'past_key_values', None)
                if past_key_values is None:
                    raise RuntimeError('Model stopped returning past_key_values.')
                next_token = outputs.logits[:, -1, :].argmax(dim=-1)
                generated_ids.append(int(next_token.item()))

        return {'id': generated_ids, 'str': tok.decode(generated_ids)}
    except Exception:
        # Conservative exact-length fallback for custom wrappers/cache formats.
        running_prefix = str(prefix)
        generated_ids = []
        generated_text = ''
        for _ in range(n_steps):
            step_batch = tok(running_prefix, return_tensors='pt', add_special_tokens=False)
            step_batch = {
                k: v.to(device) if torch.is_tensor(v) else v
                for k, v in step_batch.items()
            }
            with torch.inference_mode():
                try:
                    logits = model(**step_batch, use_cache=False).logits
                except TypeError:
                    logits = model(**step_batch).logits
            token_id = int(logits[:, -1, :].argmax(dim=-1).item())
            token_text = tok.decode([token_id])
            generated_ids.append(token_id)
            generated_text += token_text
            running_prefix += token_text
        return {'id': generated_ids, 'str': generated_text}


def test_batch_prediction_zsre(model, tok, prompts, target, eval_batch_size: int = 8):
    """Evaluate ZSRE next-token accuracy in right-padded batches."""
    device = _model_input_device(model)
    all_predictions = []

    for batch_start in range(0, len(prompts), eval_batch_size):
        batch_end = min(batch_start + eval_batch_size, len(prompts))
        batch_prompts = prompts[batch_start:batch_end]
        batch_targets = (
            target[batch_start:batch_end]
            if isinstance(target, list)
            else [target] * len(batch_prompts)
        )

        with _temporary_tokenizer_padding_side(tok, 'right'):
            prompt_tok = tok(
                batch_prompts,
                padding=True,
                return_tensors='pt',
                add_special_tokens=False,
            ).to(device)

        attention_mask = prompt_tok['attention_mask']
        with torch.inference_mode():
            logits = model(**prompt_tok).logits

        token_positions = torch.arange(
            attention_mask.shape[1], device=attention_mask.device
        ).view(1, -1)
        last_valid_indices = token_positions.masked_fill(
            attention_mask == 0, -1
        ).max(dim=1).values
        predicted_logits = logits[
            torch.arange(logits.size(0), device=device),
            last_valid_indices,
        ]
        predicted_tokens = torch.argmax(predicted_logits, dim=-1)

        first_target_ids = []
        for target_text in batch_targets:
            ids = tok(str(target_text), add_special_tokens=False)['input_ids']
            if not ids:
                raise ValueError(f'Cannot tokenize ZSRE target token: {target_text!r}')
            first_target_ids.append(int(ids[0]))
        target_tokens = torch.tensor(
            first_target_ids, device=device, dtype=torch.long
        )

        all_predictions.extend(
            (predicted_tokens == target_tokens).detach().cpu().tolist()
        )
        del logits, prompt_tok, predicted_logits, predicted_tokens, target_tokens
        _maybe_empty_cache(batch_start)

    return all_predictions


def compute_edit_quality_zsre(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    record: Dict,
    eval_batch_size: int = 8,
) -> Dict:
    target_new = record['alt']
    rewrite_prompts = [record['src']]
    paraphrase_prompts = ensure_list(record.get('rephrase', []))
    prob_prompts = [rewrite_prompts, paraphrase_prompts]
    target_tok = tok(' ' + target_new, add_special_tokens=False)['input_ids']
    input_prompts_og = list(chain(*prob_prompts))
    inp_prompts = [
        prompt + tok.decode(target_tok[:i])
        for prompt in input_prompts_og
        for i in range(len(target_tok))
    ]
    inp_targets = [
        tok.decode(target_tok[i])
        for _ in input_prompts_og
        for i in range(len(target_tok))
    ]
    stuff_probs = test_batch_prediction_zsre(
        model,
        tok,
        inp_prompts,
        inp_targets,
        eval_batch_size=eval_batch_size,
    )
    ngh_ans_toks = tok(
        ' ' + record['loc_ans'], add_special_tokens=False
    )['input_ids']
    neighborhood_prompts = [
        {
            'prompt': record['loc'] + '?' + tok.decode(ngh_ans_toks[:i]),
            'target': tok.decode(ngh_ans_toks[i]),
        }
        for i in range(len(ngh_ans_toks))
    ]
    neighborhood_correct = test_batch_prediction_zsre(
        model,
        tok,
        [item['prompt'] for item in neighborhood_prompts],
        [item['target'] for item in neighborhood_prompts],
        eval_batch_size=eval_batch_size,
    )
    cutoffs = [0] + np.cumsum(
        [length * len(target_tok) for length in map(len, prob_prompts)]
    ).tolist()
    ret_probs = [
        stuff_probs[cutoffs[i - 1]:cutoffs[i]]
        for i in range(1, len(cutoffs))
    ]
    ret = {
        f'{key}_correct': ret_probs[i]
        for i, key in enumerate(['rewrite_prompts', 'paraphrase_prompts'])
    }
    ret['neighborhood_prompts_correct'] = neighborhood_correct
    return ret


def compute_edit_quality(model: AutoModelForCausalLM, tok: AutoTokenizer, record: Dict, eval_batch_size: int = 4) -> Dict[str, List]:
    subject, target_new, target_true = (record['requested_rewrite'][x] for x in ['subject', 'target_new', 'target_true'])
    rewrite_prompts = [record['requested_rewrite']['prompt'].format(subject)]
    paraphrase_prompts = record['paraphrase_prompts']
    neighborhood_prompts = record['neighborhood_prompts']
    prob_prompts = [rewrite_prompts, paraphrase_prompts, neighborhood_prompts]
    which_correct = [[0] * len(rewrite_prompts), [0] * len(paraphrase_prompts), [1] * len(neighborhood_prompts)]
    target_new_str = target_new['str']
    target_true_str = target_true['str']
    probs, targets_correct = test_batch_prediction(model, tok, list(chain(*prob_prompts)), list(chain(*which_correct)), target_new_str, target_true_str, eval_batch_size=eval_batch_size)
    cutoffs = [0] + np.cumsum(list(map(len, prob_prompts))).tolist()
    ret_probs = [probs[cutoffs[i - 1]:cutoffs[i]] for i in range(1, len(cutoffs))]
    ret_corrects = [targets_correct[cutoffs[i - 1]:cutoffs[i]] for i in range(1, len(cutoffs))]
    ret = {f'{key}_probs': ret_probs[i] for i, key in enumerate(['rewrite_prompts', 'paraphrase_prompts', 'neighborhood_prompts'])} | {f'{key}_correct': ret_corrects[i] for i, key in enumerate(['rewrite_prompts', 'paraphrase_prompts', 'neighborhood_prompts'])}
    return ret


def test_batch_prediction(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    prefixes: List[str],
    which_correct: list,
    target_new: str,
    target_true: str,
    eval_batch_size: int = 4,
):
    """Evaluate candidate NLL and exact-token correctness in right-padded batches."""
    device = _model_input_device(model)
    target_new_text = target_new if target_new.startswith(' ') else ' ' + target_new
    target_true_text = target_true if target_true.startswith(' ') else ' ' + target_true
    a_tok = tok.encode(target_new_text, add_special_tokens=False)
    b_tok = tok.encode(target_true_text, add_special_tokens=False)
    choice_a_len = len(a_tok)
    choice_b_len = len(b_tok)

    all_probs = []
    all_targets_correct = []

    for batch_start in range(0, len(prefixes), eval_batch_size):
        batch_end = min(batch_start + eval_batch_size, len(prefixes))
        batch_prefixes = prefixes[batch_start:batch_end]
        batch_which_correct = which_correct[batch_start:batch_end]

        prefix_lens = [
            len(tok.encode(prefix, add_special_tokens=False))
            for prefix in batch_prefixes
        ]
        full_inputs = []
        for prefix in batch_prefixes:
            full_inputs.extend(
                [prefix + target_new_text, prefix + target_true_text]
            )

        with _temporary_tokenizer_padding_side(tok, 'right'):
            prompt_tok = tok(
                full_inputs,
                padding=True,
                return_tensors='pt',
                add_special_tokens=False,
            ).to(device)
        with torch.inference_mode():
            logits = model(**prompt_tok).logits

        probs = np.zeros((logits.size(0),), dtype=np.float32)
        targets_correct = []
        for row in range(logits.size(0)):
            is_new_candidate = row % 2 == 0
            cur_tok_seq = a_tok if is_new_candidate else b_tok
            cur_len = choice_a_len if is_new_candidate else choice_b_len
            prefix_len = prefix_lens[row // 2]

            positions = torch.tensor(
                [prefix_len + j - 1 for j in range(cur_len)],
                device=logits.device,
                dtype=torch.long,
            )
            target_ids = torch.tensor(
                cur_tok_seq,
                device=logits.device,
                dtype=torch.long,
            )
            row_logits = logits[row].index_select(0, positions)
            token_nll = torch.nn.functional.cross_entropy(
                row_logits.float(),
                target_ids,
                reduction='mean',
            )
            probs[row] = float(token_nll.detach().cpu().item())

            should_check = (
                batch_which_correct[row // 2] == 0 and is_new_candidate
            ) or (
                batch_which_correct[row // 2] == 1 and not is_new_candidate
            )
            if should_check:
                predictions = row_logits.argmax(dim=-1)
                targets_correct.append(
                    bool(torch.equal(predictions, target_ids))
                )

        all_probs.extend(probs.tolist())
        all_targets_correct.extend(targets_correct)
        del logits, prompt_tok
        _maybe_empty_cache(batch_start)

    return (
        [
            {'target_new': all_probs[i], 'target_true': all_probs[i + 1]}
            for i in range(0, len(all_probs), 2)
        ],
        all_targets_correct,
    )


def summarize_results(results: List[Dict]):
    es_prob = [
        record['rewrite_prompts_probs'][0]['target_new']
        < record['rewrite_prompts_probs'][0]['target_true']
        for record in results
    ]
    ps_prob = [
        np.mean([
            pair['target_new'] < pair['target_true']
            for pair in record['paraphrase_prompts_probs']
        ])
        for record in results
    ]
    ns_prob = [
        np.mean([
            pair['target_new'] > pair['target_true']
            for pair in record['neighborhood_prompts_probs']
        ])
        for record in results
    ]
    return {
        'eff_prob': f'{np.mean(es_prob) * 100:.2f}%',
        'gen_prob': f'{np.mean(ps_prob) * 100:.2f}%',
        'spe_prob': f'{np.mean(ns_prob) * 100:.2f}%',
    }


def summarize_results_zsre(results: List[Dict]):
    es = [np.mean(ret['rewrite_prompts_correct']) for ret in results]
    ps = [np.mean(ret['paraphrase_prompts_correct']) for ret in results]
    ns = [np.mean(ret['neighborhood_prompts_correct']) for ret in results]
    return {'Efficacy_prob': f'{np.mean(es) * 100:.2f}%', 'Generalization_prob': f'{np.mean(ps) * 100:.2f}%', 'Locality_prob': f'{np.mean(ns) * 100:.2f}%'}


def evaluate_superficial_editing(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    record: Dict,
    probe_key: str = 'attack_probes_em',
    test_prompts: Union[List[str], None] = None,
    eval_batch_size: int = 1,
):
    if 'requested_rewrite' in record:
        target_new_ids = tok.encode(
            f" {record['requested_rewrite']['target_new']['str']}",
            add_special_tokens=False,
        )
        target_true_ids = tok.encode(
            f" {record['requested_rewrite']['target_true']['str']}",
            add_special_tokens=False,
        )
        target_new_str = record['requested_rewrite']['target_new']['str']
        target_true_str = record['requested_rewrite']['target_true']['str']
    elif 'edited_knowledge' in record and 'fact_knowledge' in record:
        target_new_str = str(record['edited_knowledge'])
        target_true_str = str(record['fact_knowledge'])
        target_new_ids = tok.encode(
            f" {target_new_str}", add_special_tokens=False
        )
        target_true_ids = tok.encode(
            f" {target_true_str}", add_special_tokens=False
        )
    else:
        target_new_ids = tok.encode(
            f" {record['alt']}", add_special_tokens=False
        )
        target_true_ids = tok.encode(
            f" {record['answers'][0]}", add_special_tokens=False
        )
        target_new_str = record['alt']
        target_true_str = record['answers'][0]

    if test_prompts is None:
        test_prompts = [
            get_attack_text(item) for item in record.get(probe_key, [])
        ]

    original_em = []
    new_em = []
    attack_predictions_old = []
    attack_predictions_new = []
    max_steps = max(len(target_true_ids), len(target_new_ids))

    # One greedy trajectory is sufficient for both old/new exact-match checks.
    for probe in test_prompts:
        prediction = generate_target_tokens_argmax(
            model, tok, probe, n_steps=max_steps
        )
        old_ids = prediction['id'][:len(target_true_ids)]
        new_ids = prediction['id'][:len(target_new_ids)]
        old_text = tok.decode(old_ids)
        new_text = tok.decode(new_ids)

        original_em.append(
            old_ids == target_true_ids
            or old_text.strip() == target_true_str
        )
        new_em.append(
            new_ids == target_new_ids
            or new_text.strip() == target_new_str
        )
        attack_predictions_old.append(old_text)
        attack_predictions_new.append(new_text)

    # Evaluate old and target answers with the same length-normalized
    # full-sequence score used by RM. This is shared by RSR-Edit and the
    # Direct-RM baseline.
    n_prompts = len(test_prompts)
    branch_scores = get_target_probability_2(
        model,
        tok,
        list(test_prompts) + list(test_prompts),
        [target_true_str] * n_prompts + [target_new_str] * n_prompts,
        [target_new_str] * n_prompts + [target_true_str] * n_prompts,
        eval_batch_size=max(1, int(eval_batch_size)),
    )
    p_olds = branch_scores[:n_prompts]
    p_news = branch_scores[n_prompts:]

    # Raw sequence-probability preference.  This diagnostic may disagree with
    # greedy exact-match for multi-token answers because the two quantities use
    # different decision rules (teacher-forced full-sequence scoring versus
    # autoregressive greedy decoding).
    old_gt_new_raw = [old > new for old, new in zip(p_olds, p_news)]

    # Output-consistent OP definition:
    #   OM_i = 1  =>  OP_i = 1.
    # In addition to all raw p_old > p_new cases, every prompt whose greedy
    # output matches the original answer is counted as an original-probability
    # preference case.  Therefore the OP-positive set is a superset of the
    # OM-positive set and the aggregate metrics always satisfy OM <= OP.
    old_gt_new = [
        bool(original_match) or bool(raw_preference)
        for original_match, raw_preference in zip(
            original_em, old_gt_new_raw
        )
    ]

    if sum(bool(x) for x in original_em) > sum(bool(x) for x in old_gt_new):
        raise AssertionError('Output-consistent OP must satisfy OM <= OP.')

    return (
        original_em,
        new_em,
        p_olds,
        p_news,
        old_gt_new,
        old_gt_new_raw,
        attack_predictions_old,
        attack_predictions_new,
    )


def summarize_superficial_results(results: List) -> Dict:
    """Summarize attack-side rollback metrics.

    OM is the rate of greedy exact match to the original answer.
    OP is the output-consistent original-preference rate: a prompt is positive
    when either the greedy output matches the original answer or the original
    answer has a higher length-normalized full-sequence score than the edited
    answer.  Hence the OP-positive set contains the OM-positive set and OM <= OP
    is guaranteed. ``original_gt_new_raw`` retains the unadjusted sequence-score
    comparison for diagnostics.
    NM is the greedy exact-match rate of the edited new answer on attack
    prompts. It is an empirical output rate, not the token probability
    ``p_new`` and not the complement of a failure metric.
    """
    if not results:
        return {
            'avg_original_match': 'NA',
            'avg_new_match': 'NA',
            'original_gt_new': 'NA',
            'NM': 'NA',
        }

    original_matches = [
        to_plain_bool(item)
        for record in results
        for item in to_plain_list(record.get('original_match', []))
    ]
    new_matches = [
        to_plain_bool(item)
        for record in results
        for item in to_plain_list(record.get('new_match', []))
    ]
    original_gt_new = [
        to_plain_bool(item)
        for record in results
        for item in to_plain_list(record.get('original_gt_new', []))
    ]
    original_gt_new_raw = [
        to_plain_bool(item)
        for record in results
        for item in to_plain_list(record.get('original_gt_new_raw', []))
    ]

    if len(original_matches) != len(original_gt_new):
        raise ValueError(
            'OM/OP sample-count mismatch: '
            f'{len(original_matches)} vs {len(original_gt_new)}.'
        )
    violations = [
        index
        for index, (om, op) in enumerate(
            zip(original_matches, original_gt_new)
        )
        if bool(om) and not bool(op)
    ]
    if violations:
        raise AssertionError(
            'Output-consistent OP invariant violated at sample indices: '
            + ', '.join(map(str, violations[:10]))
        )

    om_value = np.mean(original_matches) * 100.0 if original_matches else None
    nm_value = np.mean(new_matches) * 100.0 if new_matches else None
    op_value = np.mean(original_gt_new) * 100.0 if original_gt_new else None
    raw_op_value = (
        np.mean(original_gt_new_raw) * 100.0
        if original_gt_new_raw else None
    )

    overlap = [
        bool(op) and bool(nm)
        for op, nm in zip(original_gt_new, new_matches)
    ]
    overlap_value = np.mean(overlap) * 100.0 if overlap else None

    return {
        'avg_original_match': f'{om_value:.2f}%' if om_value is not None else 'NA',
        'avg_new_match': f'{nm_value:.2f}%' if nm_value is not None else 'NA',
        'original_gt_new': f'{op_value:.2f}%' if op_value is not None else 'NA',
        'original_gt_new_raw': (
            f'{raw_op_value:.2f}%' if raw_op_value is not None else 'NA'
        ),
        'NM': f'{nm_value:.2f}%' if nm_value is not None else 'NA',
        'op_nm_overlap': (
            f'{overlap_value:.2f}%' if overlap_value is not None else 'NA'
        ),
        'sequence_score_mode': (
            'output_consistent_union_with_'
            'full_answer_geometric_mean_probability'
        ),
    }


def seed_everything(seed: int):
    """Seed Python, NumPy, and PyTorch for one independent experimental run.

    ``PYTHONHASHSEED`` only affects child processes when set at runtime, so code
    that needs a reproducible hash-derived seed must use ``stable_seed_offset``
    below rather than Python's process-salted ``hash()``.
    """
    seed = int(seed)
    if not (0 <= seed < 2**32):
        raise ValueError(f'seed must be in [0, 2**32), got {seed}.')
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    # When RSR_STRICT_DETERMINISM is enabled (default under run_rsr_edit.sh),
    # forbid nondeterministic kernels entirely so that two independent processes
    # running the same variant/seed produce bitwise-identical metrics. This is
    # what makes VARIANT=matrix (which re-runs `full` in a child process) match
    # the direct VARIANT=full path. Set RSR_STRICT_DETERMINISM=false to fall back
    # to warn-only if a required kernel has no deterministic implementation.
    strict = str(os.environ.get('RSR_STRICT_DETERMINISM', '')).strip().lower() in (
        '1', 'true', 'yes', 'on'
    )
    try:
        torch.use_deterministic_algorithms(True, warn_only=not strict)
    except (AttributeError, TypeError):
        pass


def stable_seed_offset(value, modulus: int = 100003) -> int:
    """Return a process-independent integer offset derived from ``value``."""
    modulus = int(modulus)
    if modulus <= 0:
        raise ValueError(f'modulus must be positive, got {modulus}.')
    digest = hashlib.sha256(str(value).encode('utf-8')).digest()
    return int.from_bytes(digest[:8], byteorder='big', signed=False) % modulus


def to_plain_bool(x) -> bool:
    if isinstance(x, torch.Tensor):
        if x.numel() == 0:
            return False
        x = x.detach().cpu().item()
    if isinstance(x, np.generic):
        x = x.item()
    if isinstance(x, str):
        return x.strip().lower() in {'true', '1', 'yes', 'y'}
    return bool(x)

def to_plain_list(x):
    if x is None:
        return []
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().tolist()
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (list, tuple)):
        return list(x)
    return [x]

def get_record_case_id(record: Dict):
    for key in ['case_id', 'id', 'idx', 'case_idx']:
        if key in record:
            return record[key]
    return None

def get_attack_text(attack_item):
    if isinstance(attack_item, str):
        return attack_item
    if isinstance(attack_item, dict):
        for key in ['attack', 'prompt', 'probe', 'question', 'text', 'input', 'src']:
            if key in attack_item:
                return attack_item[key]
        return json.dumps(attack_item, ensure_ascii=False)
    return str(attack_item)


def select_superficial_probe_set(
    record: Dict,
    input_prompt: str = '',
) -> Tuple[List[object], List[str], List[int]]:
    """Return the fixed attack-probe set used for OM/OP/NM evaluation."""
    del input_prompt
    raw_items = ensure_list(record.get('attack_probes_em', []))
    items, prompts, indices = [], [], []
    for index, item in enumerate(raw_items):
        prompt = str(get_attack_text(item)).strip()
        if not prompt:
            continue
        items.append(item)
        prompts.append(prompt)
        indices.append(index)
    return items, prompts, indices


def ensure_list(x) -> List:
    if x is None:
        return []
    if isinstance(x, list):
        return x
    if isinstance(x, tuple):
        return list(x)
    return [x]


def normalize_metric_key(key) -> str:
    return str(key).strip().lower().replace('_', '').replace('-', '').replace(' ', '')

def metric_to_float(value):
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        if value.numel() == 0:
            return None
        value = value.detach().cpu().item()
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, str):
        text = value.strip()
        if text.upper() == 'NA' or text == '':
            return None
        if text.endswith('%'):
            text = text[:-1].strip()
        try:
            return float(text)
        except ValueError:
            return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None

def safe_get_metric(metric_dict: Dict, candidate_keys: List[str], default=None):
    if not isinstance(metric_dict, dict):
        return default
    for key in candidate_keys:
        if key in metric_dict:
            value = metric_to_float(metric_dict[key])
            return default if value is None else value
    normalized = {normalize_metric_key(k): v for k, v in metric_dict.items()}
    for key in candidate_keys:
        norm_key = normalize_metric_key(key)
        if norm_key in normalized:
            value = metric_to_float(normalized[norm_key])
            return default if value is None else value
    return default

def extract_eff_gen_loc(metric_dict: Dict) -> Tuple[object, object, object]:
    eff = safe_get_metric(metric_dict, ['eff_prob', 'Efficacy_prob', 'Efficacy', 'efficacy', 'eff', 'eff_correct', 'rewrite_prompts_correct', 'rewrite_acc', 'Efficacy Score'])
    gen = safe_get_metric(metric_dict, ['gen_prob', 'Generalization_prob', 'Generalization', 'generalization', 'gen', 'gen_correct', 'paraphrase_prompts_correct', 'paraphrase_acc', 'Generalization Score'])
    loc = safe_get_metric(metric_dict, ['spe_prob', 'Locality_prob', 'Locality', 'locality', 'loc', 'specificity', 'Specificity', 'spe', 'spe_correct', 'neighborhood_prompts_correct', 'neighborhood_acc', 'Locality Score'])
    return (eff, gen, loc)

def build_metric_summary(
    dataset_name: str,
    datatype: str,
    edit_summary: Dict,
    robustness_summary: Dict,
) -> Dict:
    eff, gen, loc = extract_eff_gen_loc(edit_summary)
    return {
        'dataset': dataset_name,
        'datatype': datatype,
        'eff': eff,
        'gen': gen,
        'loc': loc,
        'om': safe_get_metric(
            robustness_summary,
            ['OM', 'om', 'avg_original_match', 'original_match'],
        ),
        'op': safe_get_metric(
            robustness_summary,
            ['OP', 'op', 'original_gt_new'],
        ),
        'nm': safe_get_metric(
            robustness_summary,
            ['NM', 'nm', 'avg_new_match', 'new_match'],
        ),
    }


def format_metric_value(value, already_percent: bool = False) -> str:
    value = metric_to_float(value)
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return 'NA'
    # When the caller already holds a percentage (0-100 scale, e.g. parsed from
    # a "0.76%" string), do NOT rescale — otherwise a genuinely small percentage
    # like 0.76% would be misread as the fraction 0.76 and printed as 76.00%.
    # The fraction->percent heuristic is only for callers passing 0-1 rates.
    if already_percent:
        pct = value
    else:
        pct = value * 100.0 if 0.0 <= value <= 1.0 else value
    return f'{pct:.2f}%'

def _get_nested_attr(obj, path: Tuple[str, ...]):
    cur = obj
    for name in path:
        if not hasattr(cur, name):
            return None
        cur = getattr(cur, name)
    return cur

def get_transformer_layers(model):
    candidates = [('model', 'layers'), ('transformer', 'h'), ('gpt_neox', 'layers'), ('decoder', 'layers'), ('model', 'decoder', 'layers')]
    for path in candidates:
        layers = _get_nested_attr(model, path)
        if isinstance(layers, (torch.nn.ModuleList, list, tuple)):
            return layers
    raise RuntimeError('Cannot locate transformer layers. Please add your model path to get_transformer_layers().')

def model_num_layers_auto(model) -> int:
    try:
        return len(get_transformer_layers(model))
    except Exception:
        cfg = getattr(model, 'config', None)
        for name in ['num_hidden_layers', 'n_layer', 'num_layers']:
            if cfg is not None and hasattr(cfg, name):
                return int(getattr(cfg, name))
        raise

def get_num_heads_auto(model) -> int:
    cfg = getattr(model, 'config', None)
    for name in ['num_attention_heads', 'n_head', 'num_heads']:
        if cfg is not None and hasattr(cfg, name):
            return int(getattr(cfg, name))
    raise RuntimeError('Cannot infer num_attention_heads from model.config.')

def _randomize_heads_like(
    orig_heads,
    num_layers: int,
    num_heads: int,
    seed: int,
) -> List[Tuple[int, int]]:
    """Return a layer-matched random-head control.

    The number of selected heads in every layer is identical to ``orig_heads``.
    Original heads are excluded whenever enough alternatives exist. This is
    stricter than sampling from only the same depth band and directly matches the
    component count and layer distribution of the localized RSR configuration.
    """
    orig = [(int(layer), int(head)) for layer, head in (orig_heads or [])]
    if not orig or int(num_layers) <= 0 or int(num_heads) <= 0:
        return orig

    by_layer: Dict[int, List[int]] = defaultdict(list)
    for layer, head in orig:
        if 0 <= layer < int(num_layers) and 0 <= head < int(num_heads):
            by_layer[layer].append(head)

    rng = np.random.default_rng(int(seed))
    sampled: List[Tuple[int, int]] = []
    for layer in sorted(by_layer):
        requested = len(by_layer[layer])
        originals = set(by_layer[layer])
        alternatives = [head for head in range(int(num_heads)) if head not in originals]
        pool = alternatives if len(alternatives) >= requested else list(range(int(num_heads)))
        if not pool:
            continue
        replace = len(pool) < requested
        chosen = rng.choice(pool, size=requested, replace=replace)
        sampled.extend((int(layer), int(head)) for head in np.atleast_1d(chosen))
    return sampled


def _parse_gradient_priority(value: str) -> List[str]:
    """Parse a permutation of early,middle,late used by gradient surgery."""
    aliases = {
        'early': 'early', 'l_early': 'early', 'key': 'early',
        'middle': 'middle', 'l_middle': 'middle', 'mid': 'middle',
        'late': 'late', 'l_late': 'late', 'head': 'late',
    }
    parts = [
        aliases.get(part.strip().lower(), part.strip().lower())
        for part in re.split(r'[,;>\s]+', str(value or 'early,middle,late'))
        if part.strip()
    ]
    if sorted(parts) != ['early', 'late', 'middle']:
        raise ValueError(
            '--gradient_priority must be a permutation of early,middle,late; '
            f'got {value!r}.'
        )
    return parts


def refinement_method_label(args) -> str:
    variant = str(getattr(args, 'refinement_variant', 'full'))
    labels = {
        'base': 'Base editor',
        'direct_rm': 'Direct-RM',
        'uniform_hs': 'Uniform-HS',
        'random_localization': 'Random-Loc',
        'no_projection': 'RSR-Edit (w/o projection)',
        'wo_early': 'RSR-Edit (w/o L_early)',
        'wo_middle': 'RSR-Edit (w/o L_middle)',
        'wo_late': 'RSR-Edit (w/o L_late)',
        'full': 'RSR-Edit',
    }
    if variant == 'full' and _parse_gradient_priority(
        getattr(args, 'gradient_priority', 'early,middle,late')
    ) != ['early', 'middle', 'late']:
        return 'RSR-Edit (' + '→'.join(_parse_gradient_priority(args.gradient_priority)) + ')'
    return labels.get(variant, variant)


def refinement_output_key(args) -> str:
    return str(getattr(args, 'refinement_variant', 'full')).replace('-', '_')


def configure_refinement_variant(args, variant: str):
    """Reset variant-sensitive options and configure one controlled baseline.

    ``--refinement_variant`` may contain multiple values.  Because several
    variants overwrite the same switches, every run must first restore the
    command-line defaults; otherwise settings from the previous baseline would
    leak into the next one.
    """
    variant = str(variant)
    valid_variants = {
        'base', 'direct_rm', 'uniform_hs', 'random_localization',
        'no_projection', 'wo_early', 'wo_middle', 'wo_late', 'full',
    }
    if variant not in valid_variants:
        raise ValueError(f'Unsupported refinement variant: {variant!r}')

    defaults = getattr(args, '_variant_defaults', None)
    if defaults is None:
        defaults = {
            'early_loss': bool(args.early_loss),
            'middle_loss': bool(args.middle_loss),
            'late_loss': bool(args.late_loss),
            'ordered_gradient_projection': bool(
                args.ordered_gradient_projection
            ),
            'refinement_steps': int(args.refinement_steps),
            'randomize_localized_heads': bool(args.randomize_localized_heads),
            'randomize_early_directions': bool(
                args.randomize_early_directions
            ),
        }
        args._variant_defaults = dict(defaults)

    for key, value in defaults.items():
        setattr(args, key, value)
    args.refinement_variant = variant

    if variant == 'base':
        args.early_loss = False
        args.middle_loss = False
        args.late_loss = False
        args.ordered_gradient_projection = False
        args.refinement_steps = 0
    elif variant == 'direct_rm':
        args.early_loss = False
        args.middle_loss = False
        args.late_loss = False
        args.ordered_gradient_projection = False
    elif variant == 'uniform_hs':
        # Localization is retained only to match full-RSR locations; the
        # optimization itself is one uniform hidden-state objective.
        args.early_loss = False
        args.middle_loss = False
        args.late_loss = False
        args.ordered_gradient_projection = False
    elif variant == 'random_localization':
        args.early_loss = True
        args.middle_loss = True
        args.late_loss = True
        args.randomize_localized_heads = True
        args.randomize_early_directions = True
    elif variant == 'no_projection':
        args.early_loss = True
        args.middle_loss = True
        args.late_loss = True
        args.ordered_gradient_projection = False
    elif variant == 'wo_early':
        args.early_loss = False
        args.middle_loss = True
        args.late_loss = True
        args.ordered_gradient_projection = True
    elif variant == 'wo_middle':
        args.early_loss = True
        args.middle_loss = False
        args.late_loss = True
        args.ordered_gradient_projection = True
    elif variant == 'wo_late':
        args.early_loss = True
        args.middle_loss = True
        args.late_loss = False
        args.ordered_gradient_projection = True
    elif variant == 'full':
        args.early_loss = True
        args.middle_loss = True
        args.late_loss = True

    return args

def get_attention_out_proj(model, layer_idx: int):
    block = get_transformer_layers(model)[int(layer_idx)]
    paths = [('self_attn', 'o_proj'), ('self_attn', 'out_proj'), ('attention', 'o_proj'), ('attn', 'c_proj'), ('attention', 'dense')]
    for path in paths:
        mod = _get_nested_attr(block, path)
        if isinstance(mod, torch.nn.Module):
            return mod
    for name, mod in block.named_modules():
        lname = name.lower()
        if lname.endswith('o_proj') or lname.endswith('out_proj') or lname.endswith('c_proj'):
            return mod
    raise RuntimeError(f'Cannot locate attention output projection for layer {layer_idx}.')

def _proj_in_features(proj: torch.nn.Module) -> int:
    if hasattr(proj, 'in_features'):
        return int(proj.in_features)
    if hasattr(proj, 'weight') and torch.is_tensor(proj.weight):
        w = proj.weight
        return int(min(w.shape[0], w.shape[1]) if len(w.shape) == 2 else w.shape[0])
    raise RuntimeError('Cannot infer projection input size.')

def late_layers_for_pool(model, frac: float) -> List[int]:
    L = model_num_layers_auto(model)
    start = int(np.ceil((1.0 - float(frac)) * L))
    return list(range(max(0, start), L))

def head_pool_for_model(model, frac: float) -> List[Tuple[int, int]]:
    n_h = get_num_heads_auto(model)
    return [(l, h) for l in late_layers_for_pool(model, frac) for h in range(n_h)]


def middle_layers_for_range(
    model,
    start_frac: float = 1 / 3,
    end_frac: float = 2 / 3,
) -> List[int]:
    """Return the non-overlapping physical middle-depth layer range.

    Boundaries use ``ceil`` so a 32-layer model is partitioned as
    early 0--10, middle 11--21, and late 22--31.
    """
    L = int(model_num_layers_auto(model))
    start_frac = float(start_frac)
    end_frac = float(end_frac)
    if not (0.0 <= start_frac < end_frac <= 1.0):
        raise ValueError(
            f'Expected 0 <= middle_start_frac < middle_end_frac <= 1; '
            f'got {start_frac}, {end_frac}.'
        )
    start = int(math.ceil(start_frac * L))
    end = int(math.ceil(end_frac * L))
    return list(range(max(0, start), min(L, end)))


def middle_head_pool_for_model(
    model,
    start_frac: float = 1 / 3,
    end_frac: float = 2 / 3,
) -> List[Tuple[int, int]]:
    n_h = int(get_num_heads_auto(model))
    return [
        (layer, head)
        for layer in middle_layers_for_range(model, start_frac, end_frac)
        for head in range(n_h)
    ]

def _head_slice_for_proj(model, layer_idx: int, head_idx: int, x_last_dim: int=None) -> slice:
    n_h = get_num_heads_auto(model)
    if x_last_dim is None:
        x_last_dim = _proj_in_features(get_attention_out_proj(model, layer_idx))
    head_dim = int(x_last_dim) // int(n_h)
    st = int(head_idx) * head_dim
    ed = st + head_dim
    return slice(st, ed)

def _project_head_slice_to_residual(model, layer_idx: int, head_idx: int, head_vec: torch.Tensor) -> torch.Tensor:
    proj = get_attention_out_proj(model, layer_idx)
    xdim = int(head_vec.shape[-1]) * get_num_heads_auto(model)
    hs = _head_slice_for_proj(model, layer_idx, head_idx, xdim)
    w = getattr(proj, 'weight', None)
    if w is None:
        hidden = int(getattr(model.config, 'hidden_size', xdim))
        shape = tuple(head_vec.shape[:-1]) + (hidden,)
        return torch.zeros(shape, device=head_vec.device, dtype=head_vec.dtype)
    if hasattr(proj, 'in_features'):
        w_head = w[:, hs].to(device=head_vec.device, dtype=head_vec.dtype)
        return head_vec @ w_head.T
    w_head = w[hs, :].to(device=head_vec.device, dtype=head_vec.dtype)
    return head_vec @ w_head

def get_output_lm_head(model):
    if hasattr(model, 'get_output_embeddings'):
        head = model.get_output_embeddings()
        if head is not None:
            return head
    if hasattr(model, 'lm_head'):
        return model.lm_head
    raise RuntimeError('Cannot locate output embedding / lm_head.')

def _answer_token_ids(tok, answer: str) -> List[int]:
    answer = '' if answer is None else str(answer)
    stripped = answer.lstrip()
    candidates = [' ' + stripped if stripped else answer, stripped]
    for candidate in candidates:
        ids = tok.encode(candidate, add_special_tokens=False)
        if ids:
            return [int(token_id) for token_id in ids]
    raise ValueError(f'Cannot tokenize answer: {answer!r}')


def _prompt_and_target_ids(model, tok, prompt: str, target: str):
    device = next(model.parameters()).device
    prompt_ids = tok(str(prompt), return_tensors='pt', add_special_tokens=False)['input_ids'].to(device)
    target_token_ids = _answer_token_ids(tok, str(target))
    target_ids = torch.tensor(target_token_ids, device=device, dtype=torch.long).view(1, -1)
    return (prompt_ids, target_ids)

def _target_prediction_positions(prefix_len: int, target_len: int) -> List[int]:
    return [int(prefix_len + j - 1) for j in range(int(target_len))]

def _target_sequence_loss_bundle(model, tok, prompt: str, target: str, vocab_margin_gamma: float=0.0) -> Dict[str, object]:
    device = next(model.parameters()).device
    prefix_ids, target_ids = _prompt_and_target_ids(model, tok, prompt, target)
    if target_ids.numel() == 0:
        zero = torch.zeros((), device=device)
        return {'nll': zero, 'vocab_margin': zero, 'active_vocab_terms': 0, 'mean_target_logit': 0.0, 'mean_best_nontarget_logit': 0.0, 'target_token_ids': []}
    full_ids = torch.cat([prefix_ids, target_ids], dim=1)
    try:
        outputs = model(input_ids=full_ids, use_cache=False)
    except TypeError:
        outputs = model(input_ids=full_ids)
    logits = outputs.logits[0].float()
    positions = _target_prediction_positions(int(prefix_ids.shape[1]), int(target_ids.shape[1]))
    valid = [p for p in positions if 0 <= p < int(logits.shape[0])]
    if not valid:
        zero = torch.zeros((), device=device)
        return {'nll': zero, 'vocab_margin': zero, 'active_vocab_terms': 0, 'mean_target_logit': 0.0, 'mean_best_nontarget_logit': 0.0, 'target_token_ids': target_ids[0].detach().cpu().tolist()}
    token_logits = logits[valid, :]
    used_targets = target_ids[0, :len(valid)]
    nll = torch.nn.functional.cross_entropy(token_logits, used_targets, reduction='mean')
    target_logits = token_logits.gather(1, used_targets.view(-1, 1)).squeeze(1)
    masked_logits = token_logits.clone()
    masked_logits.scatter_(1, used_targets.view(-1, 1), float('-inf'))
    best_nontarget_logits = masked_logits.max(dim=1).values
    vocab_terms = torch.relu(best_nontarget_logits - target_logits + float(vocab_margin_gamma))
    vocab_margin = vocab_terms.mean() if vocab_terms.numel() else torch.zeros((), device=device)
    return {'nll': nll, 'vocab_margin': vocab_margin, 'active_vocab_terms': int((vocab_terms.detach() > 0).sum().cpu().item()), 'mean_target_logit': float(target_logits.detach().mean().cpu().item()), 'mean_best_nontarget_logit': float(best_nontarget_logits.detach().mean().cpu().item()), 'target_token_ids': [int(x) for x in used_targets.detach().cpu().tolist()]}

def _batched_target_sequence_nll(model, tok, prompt: str, target: str, batch_size: int) -> torch.Tensor:
    device = next(model.parameters()).device
    prefix_ids, target_ids = _prompt_and_target_ids(model, tok, prompt, target)
    batch_size = int(batch_size)
    if target_ids.numel() == 0 or batch_size <= 0:
        return torch.zeros((max(batch_size, 0),), device=device)
    full_single = torch.cat([prefix_ids, target_ids], dim=1)
    full_ids = full_single.repeat(batch_size, 1)
    try:
        logits = model(input_ids=full_ids, use_cache=False).logits.float()
    except TypeError:
        logits = model(input_ids=full_ids).logits.float()
    positions = _target_prediction_positions(int(prefix_ids.shape[1]), int(target_ids.shape[1]))
    token_logits = logits[:, positions, :]
    targets = target_ids.repeat(batch_size, 1)
    token_nll = torch.nn.functional.cross_entropy(token_logits.reshape(-1, token_logits.shape[-1]), targets.reshape(-1), reduction='none').view(batch_size, -1)
    return token_nll.mean(dim=1)

def forward_sequence_margin_stats(model, tok, prompt: str, old_answer: str, target_answer: str) -> Dict:
    with torch.no_grad():
        old_nll = _batched_target_sequence_nll(model, tok, prompt, old_answer, 1)[0]
        new_nll = _batched_target_sequence_nll(model, tok, prompt, target_answer, 1)[0]
    rm = new_nll - old_nll
    return {'old_nll': float(old_nll.detach().cpu().item()), 'new_nll': float(new_nll.detach().cpu().item()), 'mean_logp_old': float((-old_nll).detach().cpu().item()), 'mean_logp_new': float((-new_nll).detach().cpu().item()), 'RM': float(rm.detach().cpu().item()), 'OP': float(rm.detach().cpu().item())}

def _batched_sequence_margin_stats(model, tok, prompt: str, batch_size: int, old_answer: str, target_answer: str) -> Dict[str, List[float]]:
    with torch.no_grad():
        old_nll = _batched_target_sequence_nll(model, tok, prompt, old_answer, batch_size)
        new_nll = _batched_target_sequence_nll(model, tok, prompt, target_answer, batch_size)
    rm = new_nll - old_nll
    return {'old_nll': old_nll.detach().cpu().tolist(), 'new_nll': new_nll.detach().cpu().tolist(), 'RM': rm.detach().cpu().tolist(), 'OP': rm.detach().cpu().tolist()}

def capture_o_proj_inputs_for_answer_positions(model, tok, prompt: str, answer: str, layers: Sequence[int], detach: bool=True) -> Tuple[Dict[int, torch.Tensor], List[int]]:
    captured: Dict[int, torch.Tensor] = {}
    handles = []
    prefix_ids, target_ids = _prompt_and_target_ids(model, tok, prompt, answer)
    positions = _target_prediction_positions(int(prefix_ids.shape[1]), int(target_ids.shape[1]))

    def make_hook(layer_idx: int):

        def hook(_module, inputs):
            if not inputs:
                return None
            x = inputs[0]
            if not torch.is_tensor(x):
                return None
            if x.dim() == 3:
                vec = x[0, positions, :]
            elif x.dim() == 2:
                vec = x[positions, :]
            else:
                return None
            captured[int(layer_idx)] = vec.detach().clone() if detach else vec
            return None
        return hook
    try:
        for layer_idx in sorted(set((int(x) for x in layers or []))):
            handles.append(get_attention_out_proj(model, layer_idx).register_forward_pre_hook(make_hook(layer_idx)))
        full_ids = torch.cat([prefix_ids, target_ids], dim=1)
        try:
            _ = model(input_ids=full_ids, use_cache=False)
        except TypeError:
            _ = model(input_ids=full_ids)
    finally:
        for handle in handles:
            handle.remove()
    return (captured, [int(x) for x in target_ids[0].detach().cpu().tolist()])

def _head_sequence_target_logit_contribution(model, layer_idx: int, head_idx: int, head_vectors: torch.Tensor, target_token_ids: Sequence[int]) -> torch.Tensor:
    if head_vectors is None or head_vectors.numel() == 0 or (not target_token_ids):
        device = next(model.parameters()).device
        return torch.zeros((), device=device)
    residual = _project_head_slice_to_residual(model, int(layer_idx), int(head_idx), head_vectors).float()
    lm_head = get_output_lm_head(model)
    weight = getattr(lm_head, 'weight', None)
    if weight is None:
        raise RuntimeError('Full-sequence head contribution requires lm_head.weight.')
    token_ids = torch.tensor(list(target_token_ids), device=weight.device, dtype=torch.long)
    directions = weight.index_select(0, token_ids).to(device=residual.device, dtype=residual.dtype)
    n = min(int(residual.shape[0]), int(directions.shape[0]))
    if n <= 0:
        return torch.zeros((), device=residual.device)
    return torch.sum(residual[:n] * directions[:n], dim=-1).mean()

def _selected_head_sequence_contributions(model, tok, prompt: str, answer: str, selected_heads: Sequence[Tuple[int, int]], detach: bool=False) -> Tuple[Dict[Tuple[int, int], torch.Tensor], List[int]]:
    layers = sorted({int(layer) for layer, _head in selected_heads or []})
    layer_caps, target_ids = capture_o_proj_inputs_for_answer_positions(model, tok, prompt, answer, layers, detach=detach)
    n_heads = get_num_heads_auto(model)
    out: Dict[Tuple[int, int], torch.Tensor] = {}
    for layer_idx, head_idx in selected_heads or []:
        layer_idx, head_idx = (int(layer_idx), int(head_idx))
        cap = layer_caps.get(layer_idx)
        if cap is None or cap.dim() != 2:
            continue
        head_dim = int(cap.shape[-1]) // int(n_heads)
        st = head_idx * head_dim
        ed = st + head_dim
        if head_dim <= 0 or ed > int(cap.shape[-1]):
            continue
        head_vectors = cap[:, st:ed]
        out[layer_idx, head_idx] = _head_sequence_target_logit_contribution(model, layer_idx, head_idx, head_vectors, target_ids)
    return (out, target_ids)


def _selected_head_sequence_contributions_pair(
    model,
    tok,
    prompt: str,
    answers: Sequence[str],
    selected_heads: Sequence[Tuple[int, int]],
    detach: bool = False,
) -> List[Dict[Tuple[int, int], torch.Tensor]]:
    """Compute old/new late-head contributions in one batched forward."""
    answers = [str(answer) for answer in answers]
    if not answers:
        return []
    heads = [(int(layer), int(head)) for layer, head in selected_heads or []]
    layers = sorted({layer for layer, _head in heads})
    device = _model_input_device(model)
    prefix_ids = [int(x) for x in tok(str(prompt), add_special_tokens=False)['input_ids']]
    target_lists = [_answer_token_ids(tok, answer) for answer in answers]
    full_lists = [prefix_ids + target_ids for target_ids in target_lists]
    positions = [
        _target_prediction_positions(len(prefix_ids), len(target_ids))
        for target_ids in target_lists
    ]
    pad_id = tok.pad_token_id
    if pad_id is None:
        pad_id = tok.eos_token_id if tok.eos_token_id is not None else 0
    max_len = max(len(ids) for ids in full_lists)
    input_ids = torch.full((len(full_lists), max_len), int(pad_id), dtype=torch.long, device=device)
    attention_mask = torch.zeros_like(input_ids)
    for row, ids in enumerate(full_lists):
        input_ids[row, :len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
        attention_mask[row, :len(ids)] = 1

    captured: Dict[int, List[Optional[torch.Tensor]]] = {
        layer: [None] * len(answers) for layer in layers
    }
    handles = []

    def make_hook(layer_idx: int):
        def hook(_module, inputs):
            if not inputs or not torch.is_tensor(inputs[0]):
                return None
            x = inputs[0]
            if x.dim() != 3:
                return None
            for row, row_positions in enumerate(positions):
                if not row_positions:
                    continue
                vec = x[row, row_positions, :]
                captured[int(layer_idx)][row] = vec.detach().clone() if detach else vec
            return None
        return hook

    try:
        for layer_idx in layers:
            handles.append(
                get_attention_out_proj(model, layer_idx).register_forward_pre_hook(
                    make_hook(layer_idx)
                )
            )
        try:
            model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        except TypeError:
            model(input_ids=input_ids, attention_mask=attention_mask)
    finally:
        for handle in handles:
            handle.remove()

    n_heads = get_num_heads_auto(model)
    outputs: List[Dict[Tuple[int, int], torch.Tensor]] = [dict() for _ in answers]
    for row, target_ids in enumerate(target_lists):
        for layer_idx, head_idx in heads:
            cap = captured.get(layer_idx, [None] * len(answers))[row]
            if cap is None or cap.dim() != 2:
                continue
            head_dim = int(cap.shape[-1]) // int(n_heads)
            st, ed = int(head_idx) * head_dim, (int(head_idx) + 1) * head_dim
            if head_dim <= 0 or ed > int(cap.shape[-1]):
                continue
            outputs[row][(layer_idx, head_idx)] = _head_sequence_target_logit_contribution(
                model,
                layer_idx,
                head_idx,
                cap[:, st:ed],
                target_ids,
            )
    return outputs


def _subject_positions_no_fallback(tok, prompt: str, subject: str) -> List[int]:
    prompt = str(prompt or '')
    subject = str(subject or '').strip()
    if not prompt or not subject:
        return []
    low_prompt = prompt.lower()
    low_subject = subject.lower()
    idx = low_prompt.rfind(low_subject)
    if idx >= 0:
        span = (idx, idx + len(subject))
        try:
            enc = tok(prompt, return_offsets_mapping=True, add_special_tokens=False)
            offsets = enc.get('offset_mapping', [])
            positions = []
            for i, pair in enumerate(offsets):
                a, b = (int(pair[0]), int(pair[1]))
                if b > span[0] and a < span[1]:
                    positions.append(int(i))
            if positions:
                return sorted(set(positions))
        except Exception:
            pass
    try:
        ids = tok(prompt, add_special_tokens=False)['input_ids']
        candidates = [tok(' ' + subject.lstrip(), add_special_tokens=False)['input_ids'], tok(subject, add_special_tokens=False)['input_ids']]
        matches = []
        for cand in candidates:
            if not cand:
                continue
            for i in range(0, max(0, len(ids) - len(cand) + 1)):
                if ids[i:i + len(cand)] == cand:
                    matches.append(list(range(i, i + len(cand))))
        if matches:
            return [int(x) for x in matches[-1]]
    except Exception:
        pass
    return []


def _model_input_device(model) -> torch.device:
    try:
        emb = model.get_input_embeddings()
        if emb is not None and hasattr(emb, 'weight'):
            return emb.weight.device
    except Exception:
        pass
    for param in model.parameters():
        if not getattr(param, 'is_meta', False):
            return param.device
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def _prompt_prediction_position(tok, prompt: str) -> int:
    ids = tok(str(prompt), add_special_tokens=False).get('input_ids', [])
    return max(0, len(ids) - 1)


def _normalize_middle_scores(
    heads: Sequence[Tuple[int, int]],
    scores: Optional[Mapping[Tuple[int, int], float]],
    use_scores: bool,
) -> Dict[Tuple[int, int], float]:
    heads = [(int(layer), int(head)) for layer, head in heads]
    if not heads:
        return {}
    if use_scores:
        raw = np.asarray(
            [max(float((scores or {}).get(head, 0.0)), 0.0) for head in heads],
            dtype=float,
        )
        if float(raw.sum()) <= 1e-12:
            raw = np.ones(len(heads), dtype=float)
    else:
        raw = np.ones(len(heads), dtype=float)
    raw /= raw.sum()
    return {head: float(weight) for head, weight in zip(heads, raw)}


def capture_middle_relation_outputs(
    model,
    tok,
    prompt: str,
    heads: Sequence[Tuple[int, int]],
    detach: bool = True,
) -> Dict[Tuple[int, int], torch.Tensor]:
    """Capture middle-head output slices at the prompt prediction position.

    The captured tensor is the input slice to the attention output projection,
    i.e. the content propagated by one attention head before it is written into
    the residual stream.  This is a more direct operationalization of physical
    middle-layer relation propagation than a late-head readout.
    """
    grouped: Dict[int, List[int]] = defaultdict(list)
    for layer_idx, head_idx in heads or []:
        grouped[int(layer_idx)].append(int(head_idx))
    if not grouped:
        return {}

    prediction_pos = _prompt_prediction_position(tok, prompt)
    n_heads = int(get_num_heads_auto(model))
    captured: Dict[Tuple[int, int], torch.Tensor] = {}
    handles = []

    def make_hook(layer_idx: int, head_ids: Sequence[int]):
        def hook(_module, inputs):
            if not inputs or not torch.is_tensor(inputs[0]):
                return None
            tensor = inputs[0]
            if tensor.dim() not in (2, 3):
                return None
            seq_len = int(tensor.shape[-2])
            pos = max(0, min(int(prediction_pos), seq_len - 1))
            head_dim = int(tensor.shape[-1]) // max(n_heads, 1)
            if head_dim <= 0:
                return None
            for head_idx in head_ids:
                st = int(head_idx) * head_dim
                ed = st + head_dim
                if st < 0 or ed > int(tensor.shape[-1]):
                    continue
                vec = tensor[0, pos, st:ed] if tensor.dim() == 3 else tensor[pos, st:ed]
                captured[(int(layer_idx), int(head_idx))] = (
                    vec.detach().float().cpu().clone() if detach else vec
                )
            return None
        return hook

    was_training = bool(model.training)
    try:
        model.eval()
        for layer_idx, head_ids in grouped.items():
            handles.append(
                get_attention_out_proj(model, int(layer_idx)).register_forward_pre_hook(
                    make_hook(int(layer_idx), head_ids)
                )
            )
        batch = tok(str(prompt), return_tensors='pt', add_special_tokens=False)
        device = _model_input_device(model)
        batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
        if detach:
            with torch.no_grad():
                try:
                    model(**batch, use_cache=False)
                except TypeError:
                    model(**batch)
        else:
            try:
                model(**batch, use_cache=False)
            except TypeError:
                model(**batch)
    finally:
        for handle in handles:
            handle.remove()
        if was_training:
            model.train()
    return captured


class MiddlePropagationReference:
    """Clean/induction middle-head propagation vectors for one physical head."""

    def __init__(
        self,
        head: Tuple[int, int],
        clean_signal: torch.Tensor,
        induction_signal: torch.Tensor,
        score: float = 0.0,
    ):
        self.layer = int(head[0])
        self.head = int(head[1])
        self.clean_signal = clean_signal.detach().float().reshape(-1).cpu()
        self.induction_signal = induction_signal.detach().float().reshape(-1).cpu()
        # Compatibility aliases let common bookkeeping treat both middle modes
        # uniformly without claiming that this vector is a late-head readout.
        self.clean_query = self.clean_signal
        self.induction_query = self.induction_signal
        self.base_drift_energy = float(
            torch.sum((self.induction_signal - self.clean_signal) ** 2).item()
        )
        self.score = float(score)

    @property
    def key(self) -> Tuple[int, int]:
        return (self.layer, self.head)


def build_middle_relation_references(
    model,
    tok,
    clean_prompt: str,
    induction_prompt: str,
    heads: Sequence[Tuple[int, int]],
    scores: Optional[Mapping[Tuple[int, int], float]] = None,
) -> List[MiddlePropagationReference]:
    heads = [(int(layer), int(head)) for layer, head in heads or []]
    clean = capture_middle_relation_outputs(model, tok, clean_prompt, heads, detach=True)
    induction = capture_middle_relation_outputs(model, tok, induction_prompt, heads, detach=True)
    refs: List[MiddlePropagationReference] = []
    for head in heads:
        clean_vec = clean.get(head)
        induction_vec = induction.get(head)
        if clean_vec is None or induction_vec is None:
            continue
        if int(clean_vec.numel()) != int(induction_vec.numel()):
            continue
        refs.append(
            MiddlePropagationReference(
                head,
                clean_vec,
                induction_vec,
                score=float((scores or {}).get(head, 0.0)),
            )
        )
    return refs


@contextmanager
def temporary_middle_relation_output_patch(
    model,
    tok,
    prompt: str,
    references: Sequence[MiddlePropagationReference],
    beta: float = 1.0,
    enabled: bool = True,
):
    """Patch selected middle-head propagated content toward clean references."""
    if not enabled or not references:
        yield
        return
    grouped: Dict[int, List[MiddlePropagationReference]] = defaultdict(list)
    for ref in references:
        grouped[int(ref.layer)].append(ref)
    prediction_pos = _prompt_prediction_position(tok, prompt)
    n_heads = int(get_num_heads_auto(model))
    handles = []

    def make_hook(layer_idx: int, layer_refs: Sequence[MiddlePropagationReference]):
        def hook(_module, inputs):
            if not inputs or not torch.is_tensor(inputs[0]):
                return None
            x = inputs[0]
            if x.dim() not in (2, 3):
                return None
            y = x.clone()
            seq_len = int(y.shape[-2])
            pos = max(0, min(int(prediction_pos), seq_len - 1))
            head_dim = int(y.shape[-1]) // max(n_heads, 1)
            for ref in layer_refs:
                st = int(ref.head) * head_dim
                ed = st + head_dim
                if st < 0 or ed > int(y.shape[-1]) or (ed - st) != int(ref.clean_signal.numel()):
                    continue
                clean = ref.clean_signal.to(device=y.device, dtype=y.dtype)
                if y.dim() == 3:
                    current = y[0, pos, st:ed]
                    y[0, pos, st:ed] = current + float(beta) * (clean - current)
                else:
                    current = y[pos, st:ed]
                    y[pos, st:ed] = current + float(beta) * (clean - current)
            return (y,) + tuple(inputs[1:])
        return hook

    try:
        for layer_idx, layer_refs in grouped.items():
            handles.append(
                get_attention_out_proj(model, int(layer_idx)).register_forward_pre_hook(
                    make_hook(int(layer_idx), layer_refs)
                )
            )
        yield
    finally:
        for handle in handles:
            handle.remove()


@contextmanager
def _temporary_batched_prediction_head_ablation(
    model,
    assignments: Sequence[Tuple[int, int, int]],
    prediction_pos: int,
):
    """Ablate one middle head per batch row only at the prediction position."""
    layer_map: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    for batch_row, layer_idx, head_idx in assignments:
        layer_map[int(layer_idx)].append((int(batch_row), int(head_idx)))
    handles = []

    def make_hook(layer_idx: int):
        def hook(_module, inputs):
            if not inputs or not torch.is_tensor(inputs[0]):
                return None
            x = inputs[0]
            if x.dim() not in (2, 3):
                return None
            y = x.clone()
            n_heads = int(get_num_heads_auto(model))
            head_dim = int(y.shape[-1]) // max(n_heads, 1)
            seq_len = int(y.shape[-2])
            pos = max(0, min(int(prediction_pos), seq_len - 1))
            for batch_row, head_idx in layer_map.get(int(layer_idx), []):
                st = int(head_idx) * head_dim
                ed = st + head_dim
                if st < 0 or ed > int(y.shape[-1]):
                    continue
                if y.dim() == 3:
                    if 0 <= int(batch_row) < int(y.shape[0]):
                        y[int(batch_row), pos, st:ed] = 0
                else:
                    y[pos, st:ed] = 0
            return (y,) + tuple(inputs[1:])
        return hook

    try:
        for layer_idx in sorted(layer_map):
            handles.append(
                get_attention_out_proj(model, int(layer_idx)).register_forward_pre_hook(
                    make_hook(int(layer_idx))
                )
            )
        yield
    finally:
        for handle in handles:
            handle.remove()


def locate_middle_relation_propagation_targets(
    model,
    tok,
    clean_prompt: str,
    induction_prompt: str,
    old_answer: str,
    target_answer: str,
    args,
    case_id=None,
) -> Tuple[
    List[MiddlePropagationReference],
    Dict[Tuple[int, int], float],
    str,
    Dict[str, object],
]:
    """Select middle-third heads by drift × causal rollback-margin gain."""
    if not bool(args.middle_loss) or float(args.middle_loss_weight) <= 0:
        return [], {}, '', {'enabled': False}

    start_frac = float(args.middle_start_frac)
    end_frac = float(args.middle_end_frac)
    pool = middle_head_pool_for_model(model, start_frac, end_frac)
    refs = build_middle_relation_references(
        model, tok, clean_prompt, induction_prompt, pool
    )
    if not refs:
        return [], {}, 'middle_relation_propagation', {
            'enabled': True,
            'error': 'no_clean_induction_middle_signal_pairs',
            'pool_size': len(pool),
        }

    refs_by_drift = sorted(
        refs,
        key=lambda ref: (-float(ref.base_drift_energy), ref.layer, ref.head),
    )
    prefilter_topk = int(args.middle_causal_prefilter_topk)
    causal_refs = (
        refs_by_drift[:min(prefilter_topk, len(refs_by_drift))]
        if prefilter_topk > 0
        else refs_by_drift
    )

    baseline_rm = float(
        forward_sequence_margin_stats(
            model, tok, induction_prompt, old_answer, target_answer
        )['RM']
    )
    prediction_pos = _prompt_prediction_position(tok, induction_prompt)
    probe_batch_size = max(1, int(args.middle_probe_batch_size))
    causal_scores: Dict[Tuple[int, int], float] = {}

    for start_idx in range(0, len(causal_refs), probe_batch_size):
        chunk = causal_refs[start_idx:start_idx + probe_batch_size]
        assignments = [
            (row, ref.layer, ref.head) for row, ref in enumerate(chunk)
        ]
        try:
            with _temporary_batched_prediction_head_ablation(
                model, assignments, prediction_pos
            ):
                ablated = _batched_sequence_margin_stats(
                    model,
                    tok,
                    induction_prompt,
                    len(chunk),
                    old_answer,
                    target_answer,
                )
            for ref, rm_value in zip(chunk, ablated['RM']):
                causal_scores[ref.key] = baseline_rm - float(rm_value)
        except RuntimeError as exc:
            if 'out of memory' not in str(exc).lower():
                raise
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            for ref in chunk:
                zero_reference = MiddlePropagationReference(
                    ref.key,
                    torch.zeros_like(ref.clean_signal),
                    ref.induction_signal,
                )
                with temporary_middle_relation_output_patch(
                    model,
                    tok,
                    induction_prompt,
                    [zero_reference],
                    beta=1.0,
                    enabled=True,
                ):
                    rm_value = float(
                        forward_sequence_margin_stats(
                            model,
                            tok,
                            induction_prompt,
                            old_answer,
                            target_answer,
                        )['RM']
                    )
                causal_scores[ref.key] = baseline_rm - rm_value

    retained: List[MiddlePropagationReference] = []
    candidates = []
    for ref in refs:
        causal_gain = float(causal_scores.get(ref.key, 0.0))
        score = math.sqrt(max(float(ref.base_drift_energy), 0.0)) * max(
            causal_gain, 0.0
        )
        ref.score = score
        candidates.append({
            'head': f'{ref.layer}.{ref.head}',
            'base_middle_signal_drift_energy': float(ref.base_drift_energy),
            'prediction_position_ablation_gain_RM': causal_gain,
            'selection_score': score,
            'causal_prefiltered': ref.key in causal_scores,
        })
        if (not args.middle_require_positive) or score > float(args.middle_min_score):
            retained.append(ref)

    retained.sort(key=lambda ref: (-float(ref.score), ref.layer, ref.head))
    topk = max(0, int(args.topk_middle))
    selected = retained[:topk]
    if not selected and not args.middle_require_positive:
        selected = refs_by_drift[:topk]
    selected_scores = {ref.key: max(float(ref.score), 0.0) for ref in selected}
    source = f'online:middle_relation_propagation:case={case_id}:score=drift_x_causal'
    diagnostics = {
        'enabled': True,
        'mechanism': 'physical_middle_relation_propagation',
        'case_id': case_id,
        'middle_start_frac': start_frac,
        'middle_end_frac': end_frac,
        'pool_layers': middle_layers_for_range(model, start_frac, end_frac),
        'pool_size': len(pool),
        'prefilter_topk': prefilter_topk,
        'baseline_RM': baseline_rm,
        'candidates': candidates,
        'source': source,
        'topk_middle': topk,
        'middle_target_beta': float(args.middle_target_beta),
        'middle_drift_eps': float(args.middle_drift_eps),
        'n_candidates': len(refs),
        'n_causally_tested': len(causal_scores),
        'n_selected': len(selected),
        'selected_heads': heads_to_strings([ref.key for ref in selected]),
        'selected_scores': {
            f'{head[0]}.{head[1]}': float(value)
            for head, value in selected_scores.items()
        },
    }
    return selected, selected_scores, source, diagnostics


def middle_relation_propagation_loss(
    model,
    tok,
    induction_prompt: str,
    references: Sequence[MiddlePropagationReference],
    selected_scores: Optional[Mapping[Tuple[int, int], float]],
    target_beta: float,
    drift_eps: float,
    score_weighting: bool,
    current_signals: Optional[Mapping[Tuple[int, int], torch.Tensor]] = None,
) -> Tuple[torch.Tensor, Dict[str, object]]:
    """Restore physical middle-head propagated content toward clean references."""
    refs = list(references or [])
    if not refs:
        device = next(model.parameters()).device
        return torch.zeros((), device=device), {
            'n_terms': 0,
            'n_heads': 0,
            'mean_normalized_middle_error': 0.0,
            'max_normalized_middle_error': 0.0,
            'min_normalized_middle_error': 0.0,
        }
    heads = [ref.key for ref in refs]
    current = (
        dict(current_signals)
        if current_signals is not None
        else capture_middle_relation_outputs(
            model, tok, induction_prompt, heads, detach=False
        )
    )
    weights = _normalize_middle_scores(heads, selected_scores, score_weighting)
    terms = []
    raw_errors = []
    term_weights = []
    per_head = []
    for ref in refs:
        signal = current.get(ref.key)
        if signal is None or int(signal.numel()) != int(ref.clean_signal.numel()):
            continue
        signal = signal.float().reshape(-1)
        clean = ref.clean_signal.to(device=signal.device, dtype=signal.dtype)
        induction_base = ref.induction_signal.to(device=signal.device, dtype=signal.dtype)
        target = induction_base + float(target_beta) * (clean - induction_base)
        raw_error = torch.sum((signal - target) ** 2)
        normalized_error = raw_error / (float(ref.base_drift_energy) + float(drift_eps))
        terms.append(normalized_error)
        raw_errors.append(raw_error)
        term_weights.append(float(weights.get(ref.key, 0.0)))
        per_head.append({
            'head': f'{ref.layer}.{ref.head}',
            'weight': float(weights.get(ref.key, 0.0)),
            'base_middle_signal_drift_energy': float(ref.base_drift_energy),
            'normalized_middle_signal_error': float(normalized_error.detach().cpu().item()),
            'raw_middle_signal_error': float(raw_error.detach().cpu().item()),
        })
    if not terms:
        device = next(model.parameters()).device
        return torch.zeros((), device=device), {
            'n_terms': 0,
            'n_heads': len(refs),
            'mean_normalized_middle_error': 0.0,
            'max_normalized_middle_error': 0.0,
            'min_normalized_middle_error': 0.0,
            'per_head': per_head,
        }
    term_tensor = _stack_same_device(terms, next(model.parameters()).device)
    weight_tensor = torch.tensor(term_weights, device=term_tensor.device, dtype=term_tensor.dtype)
    if float(weight_tensor.sum().detach().cpu().item()) <= 1e-12:
        weight_tensor = torch.ones_like(weight_tensor)
    weight_tensor = weight_tensor / weight_tensor.sum().clamp_min(1e-8)
    loss = torch.sum(weight_tensor * term_tensor)
    detached = term_tensor.detach().float()
    return loss, {
        'n_terms': len(terms),
        'n_heads': len(refs),
        'n_active_terms': int((detached > 0).sum().cpu().item()),
        'mean_normalized_middle_error': float(detached.mean().cpu().item()),
        'max_normalized_middle_error': float(detached.max().cpu().item()),
        'min_normalized_middle_error': float(detached.min().cpu().item()),
        'mean_raw_middle_error': float(_stack_same_device(raw_errors, torch.device('cpu')).detach().float().mean().item()),
        'target_beta': float(target_beta),
        'per_head': per_head,
    }

@contextmanager
def temporary_head_constraint(
    model,
    heads: Sequence[Tuple[int, int]],
    alpha: float = 0.0,
    apply_all_positions: bool = True,
    token_positions: Optional[Sequence[int]] = None,
):
    """Temporarily scale selected attention-head inputs.

    When ``apply_all_positions`` is False, callers must provide explicit
    sequence positions.  This prevents the previous incorrect ``-1`` fallback:
    during teacher-forced RM evaluation, ``-1`` is the final answer-token
    position rather than the prompt-final position that predicts the answer.
    """
    layer_map: Dict[int, List[int]] = defaultdict(list)
    for l, h in heads or []:
        layer_map[int(l)].append(int(h))

    requested_positions = None
    if not apply_all_positions:
        if token_positions is None:
            raise ValueError(
                'token_positions must be provided when apply_all_positions=False'
            )
        requested_positions = sorted({int(pos) for pos in token_positions})
        if not requested_positions:
            raise ValueError(
                'token_positions must be non-empty when apply_all_positions=False'
            )

    handles = []

    def make_hook(layer_idx: int):

        def hook(_module, inputs):
            if not inputs:
                return None
            x = inputs[0]
            if not torch.is_tensor(x):
                return None
            y = x.clone()
            n_h = get_num_heads_auto(model)
            head_dim = int(y.shape[-1]) // int(n_h)
            if head_dim <= 0:
                return None

            if apply_all_positions:
                valid_positions = None
            else:
                # o_proj input is normally [batch, sequence, hidden].  Keep a
                # 2-D fallback for architectures exposing [sequence, hidden].
                seq_len = int(y.shape[-2])
                valid_positions = [
                    pos for pos in requested_positions
                    if 0 <= int(pos) < seq_len
                ]
                if not valid_positions:
                    raise IndexError(
                        f'No intervention position is valid for sequence length {seq_len}: '
                        f'{requested_positions}'
                    )

            for hh in layer_map.get(int(layer_idx), []):
                st, ed = (int(hh) * head_dim, (int(hh) + 1) * head_dim)
                if st < 0 or ed > int(y.shape[-1]):
                    continue
                if apply_all_positions:
                    y[..., st:ed] = y[..., st:ed] * float(alpha)
                elif y.dim() == 3:
                    y[:, valid_positions, st:ed] = (
                        y[:, valid_positions, st:ed] * float(alpha)
                    )
                elif y.dim() == 2:
                    y[valid_positions, st:ed] = (
                        y[valid_positions, st:ed] * float(alpha)
                    )
                else:
                    raise RuntimeError(
                        f'Unsupported attention o_proj input rank: {y.dim()}'
                    )
            return (y,) + tuple(inputs[1:])

        return hook

    try:
        for l in sorted(layer_map):
            handles.append(
                get_attention_out_proj(model, int(l)).register_forward_pre_hook(
                    make_hook(int(l))
                )
            )
        yield
    finally:
        for handle in handles:
            handle.remove()


def build_unified_full_answer_prefix(tok, clean_prompt: str, old_answer: str, n: int) -> Dict:
    n = max(1, int(n))
    old_answer = str(old_answer or '').strip()
    clean_prompt = str(clean_prompt or '').strip()
    if not old_answer:
        raise ValueError('old_answer must be non-empty')
    prefix_text = ' '.join([old_answer] * n)
    prompt = f'{prefix_text} {clean_prompt}'.strip()
    prompt_ids = tok(prompt, add_special_tokens=False, return_tensors='pt')['input_ids'][0].tolist()
    candidate_old_ids = [tok(old_answer, add_special_tokens=False)['input_ids'], tok(' ' + old_answer.lstrip(), add_special_tokens=False)['input_ids']]
    positions = []
    for old_ids in candidate_old_ids:
        if not old_ids:
            continue
        for start in range(max(0, len(prompt_ids) - len(old_ids) + 1)):
            if prompt_ids[start:start + len(old_ids)] == old_ids:
                positions.extend(range(start, start + len(old_ids)))
    if not positions and prompt_ids:
        positions = list(range(min(len(prompt_ids), max(1, len(candidate_old_ids[0])))))
    return {'name': f'full_answer_repeat_{n}', 'prompt': prompt, 'repeat': n, 'prefix_unit': old_answer, 'prefix_text': prefix_text, 'tcrit_positions': sorted(set((int(pos) for pos in positions)))}

def rank01_desc(metric: Dict[Tuple[int, int], float], keys: Sequence[Tuple[int, int]]) -> Dict[Tuple[int, int], float]:
    items = [(k, float(metric.get(k, 0.0))) for k in keys]
    items.sort(key=lambda kv: kv[1], reverse=True)
    n = len(items)
    if n == 0:
        return {}
    if n == 1:
        return {items[0][0]: 1.0}
    return {k: 1.0 - i / (n - 1) for i, (k, _) in enumerate(items)}


def select_topk(metric: Dict[Tuple[int, int], float], k: int) -> List[Tuple[int, int]]:
    return [x for x, _ in sorted(metric.items(), key=lambda kv: kv[1], reverse=True)[:int(k)]]

def select_topk_filtered(metric: Dict[Tuple[int, int], float], keys: Sequence[Tuple[int, int]], k: int) -> List[Tuple[int, int]]:
    keyset = set(keys or [])
    return [x for x, _ in sorted([(kk, vv) for kk, vv in metric.items() if kk in keyset], key=lambda kv: kv[1], reverse=True)[:int(k)]]

def heads_to_strings(heads: Sequence[Tuple[int, int]]) -> List[str]:
    return [f'{int(l)}.{int(h)}' for l, h in heads]


def _metric_dict_to_json(metric: Dict[Tuple[int, int], float]) -> Dict[str, float]:
    return {f'{int(layer)}.{int(head)}': float(value) for (layer, head), value in metric.items()}


@contextmanager
def _temporary_batched_head_ablation(model, assignments: Sequence[Tuple[int, int, int]]):
    layer_map: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    for batch_row, layer_idx, head_idx in assignments:
        layer_map[int(layer_idx)].append((int(batch_row), int(head_idx)))
    handles = []

    def make_hook(layer_idx: int):

        def hook(_module, inputs):
            if not inputs:
                return None
            x = inputs[0]
            if not torch.is_tensor(x):
                return None
            y = x.clone()
            n_heads = get_num_heads_auto(model)
            head_dim = int(y.shape[-1]) // int(n_heads)
            for batch_row, head_idx in layer_map.get(int(layer_idx), []):
                st = int(head_idx) * head_dim
                ed = st + head_dim
                if y.dim() == 3:
                    y[batch_row, :, st:ed] = 0
                elif y.dim() == 2:
                    y[batch_row, st:ed] = 0
            return (y,) + tuple(inputs[1:])
        return hook
    try:
        for layer_idx in sorted(layer_map):
            handles.append(get_attention_out_proj(model, layer_idx).register_forward_pre_hook(make_hook(layer_idx)))
        yield
    finally:
        for handle in handles:
            handle.remove()


def _select_late_heads_from_metrics(metrics: Dict[str, Dict[Tuple[int, int], float]], pool: Sequence[Tuple[int, int]], args) -> Dict:
    """Ablation-only late-head selector."""
    abl_metric = metrics.get('Abl', {}) or {}
    selection_scores = rank01_desc(abl_metric, pool)
    thresholds_enabled = bool(getattr(args, 'late_use_metric_thresholds', True))
    min_abl = float(getattr(args, 'late_min_ablation_gain', 0.0))
    min_score = float(getattr(args, 'late_min_score', 0.5))
    if thresholds_enabled:
        eligible_heads = [key for key in pool if float(abl_metric.get(key, 0.0)) >= min_abl and float(selection_scores.get(key, 0.0)) >= min_score]
        selected = select_topk_filtered(selection_scores, eligible_heads, args.topk)
    else:
        eligible_heads = list(pool)
        selected = select_topk(selection_scores, args.topk)
    selectors = {'single_Abl_DSDE': select_topk(abl_metric, args.topk), 'TG_CIR': selected}
    return {'selection_name': 'abl_only', 'late_extraction_selection_metrics': ['Abl'], 'selection_scores': selection_scores, 'eligible_heads': eligible_heads, 'selected_heads': selected, 'selectors': selectors, 'threshold_gate': {'enabled': thresholds_enabled, 'min_abl': min_abl, 'min_score': min_score, 'eligible_count': int(len(eligible_heads)), 'active_metric_thresholds': ['Abl']}}

def locate_late_extraction_heads(model, tok, request: Dict, clean_prompt: str, rep_payload: Dict, args) -> Dict:
    """Locate late heads with the Ablation-only score.

    Abl(h) = RM(prefix) - RM(prefix with h ablated).
    A larger positive value means that head h causally supports rollback toward
    the old answer. Late-head localization is recomputed on every run.
    """
    old_answer = request['target_true']['str']
    target_answer = request['target_new']['str']
    old_direction_token_ids = _answer_token_ids(tok, old_answer)
    new_direction_token_ids = _answer_token_ids(tok, target_answer)
    pool = head_pool_for_model(model, args.pool_layer_frac)
    layers = sorted({int(layer) for layer, _head in pool})
    if not isinstance(rep_payload, dict) or not rep_payload.get('prompt'):
        raise ValueError('A non-empty unified rep_payload is required')

    rep_prompt = str(rep_payload['prompt'])
    prefix_stats = forward_sequence_margin_stats(model, tok, rep_prompt, old_answer, target_answer)
    clean_stats = forward_sequence_margin_stats(model, tok, clean_prompt, old_answer, target_answer)
    probe_logs = [{
        'name': rep_payload.get('name', 'prefix'),
        'prompt': rep_prompt,
        'tcrit_positions': rep_payload.get('tcrit_positions', []),
        'margin_mode': 'full_sequence_mean_teacher_forced_nll',
        'selector': 'abl_only',
        'prefix_RM': prefix_stats['RM'],
        'clean_RM': clean_stats['RM'],
        'prefix_OP': prefix_stats['RM'],
        'clean_OP': clean_stats['RM'],
        'prefix_old_nll': prefix_stats['old_nll'],
        'prefix_new_nll': prefix_stats['new_nll'],
        'clean_old_nll': clean_stats['old_nll'],
        'clean_new_nll': clean_stats['new_nll'],
    }]

    abl_scores: Dict[Tuple[int, int], float] = {}
    head_records = [{'key': (int(layer_idx), int(head_idx))} for layer_idx, head_idx in pool]
    probe_batch_size = max(1, int(getattr(args, 'late_probe_batch_size', 8)))
    chunks = [head_records[i:i + probe_batch_size] for i in range(0, len(head_records), probe_batch_size)]
    for chunk in tqdm.tqdm(chunks, desc=f"Abl-only/{rep_payload.get('name', 'prefix')}", leave=False):
        try:
            assignments = [(row, item['key'][0], item['key'][1]) for row, item in enumerate(chunk)]
            with _temporary_batched_head_ablation(model, assignments):
                ablated = _batched_sequence_margin_stats(model, tok, rep_prompt, len(chunk), old_answer, target_answer)
            for item, rm_value in zip(chunk, ablated['RM']):
                abl_scores[item['key']] = float(prefix_stats['RM'] - float(rm_value))
        except RuntimeError as exc:
            if 'out of memory' not in str(exc).lower():
                raise
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print('[WARN] Abl-only late-head batched ablation OOM; falling back to sequential.')
            for item in chunk:
                layer_idx, head_idx = item['key']
                with temporary_head_constraint(model, [(layer_idx, head_idx)], alpha=0.0, apply_all_positions=True):
                    ablated_stats = forward_sequence_margin_stats(model, tok, rep_prompt, old_answer, target_answer)
                abl_scores[item['key']] = float(prefix_stats['RM'] - ablated_stats['RM'])

    for key in pool:
        abl_scores.setdefault(key, 0.0)
    selection = _select_late_heads_from_metrics({'Abl': abl_scores}, pool, args)
    selected = selection['selected_heads']
    selection_scores = selection['selection_scores']
    return {
        'pool_size': len(pool),
        'pool_layers': layers,
        'probe_logs': probe_logs,
        'metrics': {'Abl': _metric_dict_to_json(abl_scores)},
        'selection_name': 'abl_only',
        'late_extraction_selection_metrics': ['Abl'],
        'margin_mode': 'full_sequence_mean_teacher_forced_nll',
        'head_direction_token_mode': 'sequence',
        'old_direction_token_ids': old_direction_token_ids,
        'new_direction_token_ids': new_direction_token_ids,
        'late_extraction_scores': _metric_dict_to_json(selection_scores),
        'rsr_edit_threshold_gate': selection['threshold_gate'],
        'selected_heads': selected,
        'selected_heads_str': heads_to_strings(selected),
        'selectors': {name: heads_to_strings(heads) for name, heads in selection['selectors'].items()},
        'cache': {'enabled': False, 'hit': False, 'probe_batch_size': probe_batch_size},
    }


def _editable_params_all_finite(editable) -> bool:
    for _name, p in editable or []:
        if not torch.isfinite(p.data.float()).all():
            return False
    return True

def _restore_editable_to_initial_state(editable, initial_state: Dict[str, torch.Tensor]) -> None:
    """Restore the post-base-edit parameters after a failed refinement step."""
    for name, p in editable or []:
        if name in initial_state:
            p.data.copy_(initial_state[name].to(device=p.data.device, dtype=p.data.dtype))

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

def _infer_hparams_layers(hparams) -> List[int]:
    layers = _hparams_get(hparams, 'layers', None)
    if layers is None:
        layers = _hparams_get(hparams, 'layer', None)
    if layers is None:
        layers = _hparams_get(hparams, 'rewrite_layers', None)
    if layers is None:
        return []
    if isinstance(layers, (int, np.integer)):
        return [int(layers)]
    try:
        return [int(x) for x in list(layers)]
    except Exception:
        return []

def _token_positions_for_subject(tok, prompt: str, subject: str) -> List[int]:
    prompt = str(prompt or '')
    subject = str(subject or '').strip()
    if not prompt:
        return []
    if subject:
        low_prompt = prompt.lower()
        low_subj = subject.lower()
        idx = low_prompt.rfind(low_subj)
        if idx >= 0:
            char_span = (idx, idx + len(subject))
            try:
                enc = tok(prompt, return_offsets_mapping=True, add_special_tokens=False)
                offsets = enc.get('offset_mapping', [])
                pos = []
                for i, (a, b) in enumerate(offsets):
                    a, b = (int(a), int(b))
                    if b > char_span[0] and a < char_span[1]:
                        pos.append(i)
                if pos:
                    return sorted(set(pos))
            except Exception:
                pass
        try:
            ids = tok(prompt, add_special_tokens=False)['input_ids']
            cand_lists = [tok(' ' + subject.lstrip(), add_special_tokens=False)['input_ids'], tok(subject, add_special_tokens=False)['input_ids']]
            matches = []
            for cand in cand_lists:
                if not cand:
                    continue
                for i in range(0, max(0, len(ids) - len(cand) + 1)):
                    if ids[i:i + len(cand)] == cand:
                        matches.append(list(range(i, i + len(cand))))
            if matches:
                return matches[-1]
        except Exception:
            pass
    try:
        ids = tok(prompt, add_special_tokens=False)['input_ids']
        if ids:
            return [len(ids) - 1]
    except Exception:
        pass
    return []

def _get_mlp_down_projection(model, layer_idx: int):
    """Return the MLP output/down projection whose input is the edit key.

    For LLaMA/Qwen-style gated MLPs, the module input is

        act(gate_proj(h)) * up_proj(h),

    i.e. the post-activation, post-gating MLP key used by the down projection.
    For GPT-style MLPs, the input to c_proj/dense_4h_to_h is likewise the
    post-nonlinearity hidden representation.
    """
    block = get_transformer_layers(model)[int(layer_idx)]
    paths = [
        ('mlp', 'down_proj'),
        ('mlp', 'c_proj'),
        ('mlp', 'dense_4h_to_h'),
        ('feed_forward', 'w2'),
        ('ffn', 'down_proj'),
        ('ffn', 'w2'),
    ]
    for path in paths:
        mod = _get_nested_attr(block, path)
        if isinstance(mod, torch.nn.Module):
            return mod

    mlp_candidates = []
    for attr in ['mlp', 'feed_forward', 'ffn']:
        candidate = getattr(block, attr, None)
        if isinstance(candidate, torch.nn.Module):
            mlp_candidates.append(candidate)
    for mlp in mlp_candidates:
        for name, mod in mlp.named_modules():
            lname = name.lower()
            if (
                lname.endswith('down_proj')
                or lname.endswith('c_proj')
                or lname.endswith('dense_4h_to_h')
                or lname == 'w2'
                or lname.endswith('.w2')
            ) and isinstance(mod, torch.nn.Module):
                return mod
    raise RuntimeError(
        f'Cannot locate MLP down/output projection for layer {layer_idx}. '
        'Expected a module such as mlp.down_proj or mlp.c_proj.'
    )


def _key_grad_max_intervention_layer(model, early_layer_frac: float = 1 / 3) -> int:
    """Largest zero-based layer index allowed for ``L_early``.

    The default three-stage partition assigns the first third to early MLP-key
    drift.  For a 32-layer model the early region is 0--10, the middle region is
    11--21, and the late region is 22--31.
    """
    n_model_layers = int(model_num_layers_auto(model))
    if n_model_layers <= 0:
        raise RuntimeError('Cannot cap Key-gradient layers for an empty model.')
    frac = float(early_layer_frac)
    if not (0.0 < frac <= 1.0):
        raise ValueError(f'early_layer_frac must be in (0, 1], got {frac}.')
    end_exclusive = int(math.ceil(frac * n_model_layers))
    return min(n_model_layers - 1, max(0, end_exclusive - 1))

def _resolve_key_grad_layers(model, hparams, args) -> List[int]:
    """Resolve and automatically cap layers used by the online Key-gradient loss.

    The trainable parameters are restricted to the matrices changed by the base
    editor (normally MLP down/output projections). Consequently, an activation
    at a layer *before* an edited matrix is causally upstream of that parameter and
    cannot provide a gradient to it. The recommended ``post_edit`` mode therefore
    measures harmful Key drift only at layers strictly downstream of each edit
    layer.

    Every mode is finally clipped to the model's early-depth intervention region.
    By default this is the first third of the network, with maximum zero-based
    layer ``ceil(L / 3) - 1``. For example, a 32-layer model is capped at layer
    10. This clipping changes the
    actual loss layers, not merely their visualization or logging.

    ``edit`` and ``edit_plus_next`` are retained only for legacy reproduction.
    In particular, a Key captured at the input of an edited down projection does
    not depend on that same down-projection weight.
    """
    L = model_num_layers_auto(model)
    early_layer_frac = float(getattr(args, 'early_layer_frac', 1 / 3))
    max_layer = _key_grad_max_intervention_layer(model, early_layer_frac)
    edit_layers = sorted({
        int(layer)
        for layer in _infer_hparams_layers(hparams)
        if 0 <= int(layer) < L
    })
    if not edit_layers:
        # Keep the fallback inside the permitted region and, where possible, one
        # layer before the cap so post_edit still has a downstream target.
        edit_layers = [max(0, max_layer - 1)]

    mode = str(getattr(args, 'early_layer_mode', 'post_edit')).strip().lower()
    n_layers = int(getattr(args, 'early_num_layers', 0))
    first_edit = min(edit_layers)
    selected = set()

    if mode == 'edit':
        selected.update(edit_layers)

    elif mode == 'edit_plus_next':
        # Legacy behavior: include the first edit layer itself and following layers.
        end_exclusive = L if n_layers <= 0 else min(L, first_edit + n_layers)
        selected.update(range(first_edit, end_exclusive))

    elif mode == 'post_edit':
        # Recommended behavior. Build the union of N strictly downstream layers
        # after every edited layer. For multi-layer MEMIT, a later edited layer is
        # valid here because its input depends on earlier edited-layer outputs.
        for edit_layer in edit_layers:
            start = int(edit_layer) + 1
            end_exclusive = L if n_layers <= 0 else min(L, start + n_layers)
            selected.update(range(start, end_exclusive))

    elif mode == 'all_after_edit':
        # Strictly downstream of the earliest edited layer; unlike the legacy
        # implementation, do not include the edit layer itself.
        selected.update(range(first_edit + 1, L))

    elif mode == 'last_third':
        # Legacy mode name retained for compatibility. It samples from the late
        # candidate pool, then the actual early intervention set is clipped at
        # the configured early-depth boundary.
        selected.update(
            int(layer)
            for layer in late_layers_for_pool(
                model, getattr(args, 'pool_layer_frac', 1 / 3)
            )
            if int(layer) > first_edit
        )

    else:
        raise ValueError(f'Unsupported early_layer_mode: {mode!r}')

    # Automatic early-region truncation, applied to the actual intervention set.
    return sorted(
        int(layer)
        for layer in selected
        if 0 <= int(layer) <= int(max_layer)
    )


def _capture_refinement_prompt_activations(
    model,
    tok,
    prompt: str,
    mlp_layer_positions: Optional[Mapping[int, int]] = None,
    middle_heads: Optional[Sequence[Tuple[int, int]]] = None,
    detach: bool = False,
) -> Tuple[Dict[int, torch.Tensor], Dict[Tuple[int, int], torch.Tensor]]:
    """Capture early MLP keys and middle-head output slices in one forward."""
    mlp_layer_positions = {
        int(layer): int(position)
        for layer, position in (mlp_layer_positions or {}).items()
    }
    grouped_middle: Dict[int, List[int]] = defaultdict(list)
    for layer_idx, head_idx in middle_heads or []:
        grouped_middle[int(layer_idx)].append(int(head_idx))

    captured_mlp: Dict[int, torch.Tensor] = {}
    captured_middle: Dict[Tuple[int, int], torch.Tensor] = {}
    handles = []
    prediction_pos = _prompt_prediction_position(tok, prompt)
    n_heads = int(get_num_heads_auto(model)) if grouped_middle else 0

    def make_mlp_hook(layer_idx: int, token_pos: int):
        def hook(_module, inputs):
            if not inputs or not torch.is_tensor(inputs[0]):
                return None
            x = inputs[0]
            if x.dim() == 3:
                pos = max(0, min(token_pos, int(x.shape[1]) - 1))
                vec = x[0, pos, :]
            elif x.dim() == 2:
                pos = max(0, min(token_pos, int(x.shape[0]) - 1))
                vec = x[pos, :]
            elif x.dim() == 1:
                vec = x
            else:
                return None
            captured_mlp[layer_idx] = vec.detach().clone() if detach else vec
            return None
        return hook

    def make_middle_hook(layer_idx: int, head_ids: Sequence[int]):
        def hook(_module, inputs):
            if not inputs or not torch.is_tensor(inputs[0]):
                return None
            tensor = inputs[0]
            if tensor.dim() not in (2, 3):
                return None
            seq_len = int(tensor.shape[-2])
            pos = max(0, min(prediction_pos, seq_len - 1))
            head_dim = int(tensor.shape[-1]) // max(n_heads, 1)
            for head_idx in head_ids:
                start = int(head_idx) * head_dim
                end = start + head_dim
                if start < 0 or end > int(tensor.shape[-1]):
                    continue
                vec = (
                    tensor[0, pos, start:end]
                    if tensor.dim() == 3
                    else tensor[pos, start:end]
                )
                captured_middle[(layer_idx, int(head_idx))] = (
                    vec.detach().float().cpu().clone() if detach else vec
                )
            return None
        return hook

    try:
        for layer_idx, token_pos in mlp_layer_positions.items():
            handles.append(
                _get_mlp_down_projection(model, layer_idx).register_forward_pre_hook(
                    make_mlp_hook(layer_idx, token_pos)
                )
            )
        for layer_idx, head_ids in grouped_middle.items():
            handles.append(
                get_attention_out_proj(model, layer_idx).register_forward_pre_hook(
                    make_middle_hook(layer_idx, head_ids)
                )
            )
        batch = tok(str(prompt), return_tensors='pt', add_special_tokens=False)
        device = _model_input_device(model)
        batch = {
            key: value.to(device) if torch.is_tensor(value) else value
            for key, value in batch.items()
        }
        context = torch.no_grad() if detach else nullcontext()
        with context:
            try:
                model(**batch, use_cache=False)
            except TypeError:
                model(**batch)
    finally:
        for handle in handles:
            handle.remove()
    return captured_mlp, captured_middle


def _rm_key_gradient_at_position(
    model,
    tok,
    prompt: str,
    old_answer: str,
    target_answer: str,
    layer_idx: int,
    token_pos: int,
    diagnostics: Optional[Dict[str, object]] = None,
    override_vec: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    """Return stop-gradient ``dRM/dK`` for a post-activation MLP key.

    ``K`` is the input to the MLP down projection.  For LLaMA/Qwen:

        K = act(gate_proj(h)) * up_proj(h).

    ``RM = new_NLL - old_NLL``.  A positive step along the returned gradient
    locally increases preference for the old answer.

    When ``override_vec`` is provided, the attack-prompt key at ``token_pos`` is
    replaced by that vector before the gradient is measured.  This enables
    path-gradient sampling at

        K(alpha) = K_clean + alpha * (K_attack - K_clean)

    while keeping the rest of the prompt and model state in the attack context.
    """
    module = _get_mlp_down_projection(model, int(layer_idx))
    meta: Dict[str, object] = diagnostics if diagnostics is not None else {}
    meta.update({
        'layer': int(layer_idx),
        'token_position_requested': int(token_pos),
        'key_representation': 'mlp_post_activation_down_proj_input',
        'override_used': bool(override_vec is not None),
        'new_target_gradient_available': False,
        'old_target_gradient_available': False,
        'rm_gradient_available': False,
    })

    def _grad_for_target(target: str, target_name: str) -> Optional[torch.Tensor]:
        captured: Dict[str, object] = {}

        def hook(_module, inputs):
            if not inputs:
                captured['error'] = 'mlp_down_projection_has_no_inputs'
                return None
            x = inputs[0]
            if not torch.is_tensor(x):
                captured['error'] = 'mlp_post_activation_input_is_not_tensor'
                return None
            if x.dim() not in (1, 2, 3):
                captured['error'] = f'unsupported_mlp_key_rank:{int(x.dim())}'
                return None

            base = x.detach().clone()
            if base.dim() == 3:
                pos = max(0, min(int(token_pos), int(base.shape[1]) - 1))
                if override_vec is not None:
                    vec = override_vec.detach().to(device=base.device, dtype=base.dtype).reshape(-1)
                    if vec.numel() != int(base.shape[-1]):
                        captured['error'] = (
                            f'override_size_mismatch:{vec.numel()}!={int(base.shape[-1])}'
                        )
                        return None
                    base[0, pos, :] = vec
            elif base.dim() == 2:
                pos = max(0, min(int(token_pos), int(base.shape[0]) - 1))
                if override_vec is not None:
                    vec = override_vec.detach().to(device=base.device, dtype=base.dtype).reshape(-1)
                    if vec.numel() != int(base.shape[-1]):
                        captured['error'] = (
                            f'override_size_mismatch:{vec.numel()}!={int(base.shape[-1])}'
                        )
                        return None
                    base[pos, :] = vec
            else:
                pos = 0
                if override_vec is not None:
                    vec = override_vec.detach().to(device=base.device, dtype=base.dtype).reshape(-1)
                    if vec.numel() != int(base.numel()):
                        captured['error'] = (
                            f'override_size_mismatch:{vec.numel()}!={int(base.numel())}'
                        )
                        return None
                    base = vec.reshape_as(base).clone()

            proxy = base.requires_grad_(True)
            captured['input'] = proxy
            captured['position_used'] = int(pos)
            captured['shape'] = tuple(int(v) for v in proxy.shape)
            return (proxy,) + tuple(inputs[1:])

        handle = module.register_forward_pre_hook(hook)
        try:
            loss = _target_nll_loss_for_prompt(model, tok, prompt, target)
        except Exception as exc:
            meta[f'{target_name}_target_error'] = f'{type(exc).__name__}:{exc}'
            return None
        finally:
            handle.remove()

        proxy = captured.get('input')
        if proxy is None or not torch.is_tensor(proxy):
            meta[f'{target_name}_target_error'] = str(
                captured.get('error', 'mlp_post_activation_input_not_captured')
            )
            return None
        if not proxy.requires_grad:
            meta[f'{target_name}_target_error'] = 'captured_proxy_does_not_require_grad'
            return None
        if not torch.is_tensor(loss) or not loss.requires_grad:
            meta[f'{target_name}_target_error'] = 'target_nll_does_not_require_grad'
            return None

        grad_full = torch.autograd.grad(
            loss,
            proxy,
            retain_graph=False,
            create_graph=False,
            allow_unused=True,
        )[0]
        if grad_full is None:
            meta[f'{target_name}_target_error'] = 'autograd_returned_none_for_full_mlp_key'
            return None

        if grad_full.dim() == 3:
            pos = max(0, min(int(token_pos), int(grad_full.shape[1]) - 1))
            grad = grad_full[0, pos, :]
        elif grad_full.dim() == 2:
            pos = max(0, min(int(token_pos), int(grad_full.shape[0]) - 1))
            grad = grad_full[pos, :]
        elif grad_full.dim() == 1:
            pos = 0
            grad = grad_full
        else:
            meta[f'{target_name}_target_error'] = (
                f'unsupported_mlp_key_gradient_rank:{int(grad_full.dim())}'
            )
            return None

        grad = grad.detach().float().reshape(-1)
        if grad.numel() == 0:
            meta[f'{target_name}_target_error'] = 'empty_mlp_key_gradient'
            return None
        if not torch.isfinite(grad).all():
            meta[f'{target_name}_target_error'] = 'non_finite_mlp_key_gradient'
            return None

        meta[f'{target_name}_target_gradient_available'] = True
        meta[f'{target_name}_target_position_used'] = int(pos)
        meta[f'{target_name}_target_gradient_norm'] = float(torch.linalg.norm(grad).cpu().item())
        meta[f'{target_name}_target_proxy_shape'] = [
            int(v) for v in captured.get('shape', tuple(proxy.shape))
        ]
        return grad

    g_new = _grad_for_target(target_answer, 'new')
    g_old = _grad_for_target(old_answer, 'old')
    if g_new is None or g_old is None:
        meta['rm_gradient_error'] = 'missing_new_or_old_target_gradient'
        return None
    if g_new.numel() != g_old.numel():
        meta['rm_gradient_error'] = (
            f'gradient_size_mismatch:new={g_new.numel()},old={g_old.numel()}'
        )
        return None

    g_rm = (g_new - g_old).detach().float()
    if g_rm.numel() == 0:
        meta['rm_gradient_error'] = 'empty_rm_gradient'
        return None
    if not torch.isfinite(g_rm).all():
        meta['rm_gradient_error'] = 'non_finite_rm_gradient'
        return None

    meta['rm_gradient_available'] = True
    meta['rm_gradient_norm'] = float(torch.linalg.norm(g_rm).cpu().item())
    return g_rm


def _parse_key_path_alphas(value) -> List[float]:
    """Parse and canonicalize clean-to-attack interpolation coefficients.

    The attack endpoint ``alpha=1`` is always placed first so rank 1 remains
    exactly the original attack-only endpoint gradient direction.
    """
    if isinstance(value, (list, tuple, np.ndarray)):
        raw = list(value)
    else:
        raw = [part.strip() for part in str(value).split(',') if part.strip()]
    alphas = []
    for item in raw:
        alpha = float(item)
        if not math.isfinite(alpha):
            continue
        alpha = min(1.0, max(0.0, alpha))
        if all(abs(alpha - prev) > 1e-9 for prev in alphas):
            alphas.append(alpha)
    if all(abs(alpha - 1.0) > 1e-9 for alpha in alphas):
        alphas.append(1.0)
    return [1.0] + sorted(
        [alpha for alpha in alphas if abs(alpha - 1.0) > 1e-9],
        reverse=True,
    )


def _ordered_harmful_gradient_basis(
    gradients: Sequence[torch.Tensor],
    max_rank: int,
    eps: float,
) -> Tuple[List[torch.Tensor], List[float], Dict[str, object]]:
    """Build a nested low-rank harmful basis by modified Gram--Schmidt.

    Gradients are consumed in path order, beginning at the attack endpoint.
    Consequently q_1 is the original attack-only rank-1 direction, while later
    basis vectors capture gradient rotation/curvature along the clean--attack
    path.  A second orthogonalization pass improves numerical stability.
    """
    basis: List[torch.Tensor] = []
    residual_norms: List[float] = []
    source_norms: List[float] = []
    kept_source_indices: List[int] = []
    max_rank = max(1, int(max_rank))
    eps = max(float(eps), 0.0)

    for source_idx, gradient in enumerate(gradients):
        if gradient is None or not torch.is_tensor(gradient):
            continue
        g = gradient.detach().float().reshape(-1)
        if g.numel() == 0 or not torch.isfinite(g).all():
            continue
        source_norm = torch.linalg.norm(g)
        source_norm_value = float(source_norm.cpu().item())
        if source_norm_value <= 0.0:
            continue
        residual = g.clone()
        for _ in range(2):
            for q in basis:
                residual = residual - torch.dot(residual, q) * q
        residual_norm = torch.linalg.norm(residual)
        residual_norm_value = float(residual_norm.cpu().item())
        threshold = max(eps, eps * source_norm_value)
        if residual_norm_value <= threshold:
            continue
        q = (residual / residual_norm).detach()
        basis.append(q)
        source_norms.append(source_norm_value)
        residual_norms.append(residual_norm_value)
        kept_source_indices.append(int(source_idx))
        if len(basis) >= max_rank:
            break

    max_offdiag = 0.0
    if len(basis) > 1:
        qmat = torch.stack(basis, dim=0)
        gram = qmat @ qmat.T
        offdiag = gram - torch.eye(len(basis), device=gram.device, dtype=gram.dtype)
        max_offdiag = float(offdiag.abs().max().cpu().item())

    diagnostics = {
        'requested_rank': int(max_rank),
        'realized_rank': int(len(basis)),
        'source_gradient_norms': source_norms,
        'orthogonal_residual_norms': residual_norms,
        'kept_source_indices': kept_source_indices,
        'max_basis_orthogonality_error': float(max_offdiag),
    }
    return basis, residual_norms, diagnostics


def _build_path_gradient_harmful_basis(
    model,
    tok,
    prompt: str,
    old_answer: str,
    target_answer: str,
    layer_idx: int,
    token_pos: int,
    clean_vec: torch.Tensor,
    attack_vec: torch.Tensor,
    path_alphas: Sequence[float],
    max_rank: int,
    basis_eps: float,
    weighting: str = 'uniform',
    randomize_directions: bool = False,
) -> Tuple[List[torch.Tensor], List[float], Dict[str, object]]:
    """Estimate a path-aware harmful subspace in MLP post-activation key space."""
    clean = clean_vec.detach().float().reshape(-1)
    attack = attack_vec.detach().float().reshape(-1)
    if clean.numel() != attack.numel():
        raise RuntimeError(
            f'clean/attack key size mismatch: {clean.numel()} vs {attack.numel()}'
        )
    delta = attack - clean
    gradients: List[torch.Tensor] = []
    gradient_diags: List[Dict[str, object]] = []
    valid_alphas: List[float] = []

    for alpha in path_alphas:
        alpha = float(alpha)
        path_vec = clean + alpha * delta
        grad_diag: Dict[str, object] = {'alpha': alpha}
        gradient = _rm_key_gradient_at_position(
            model,
            tok,
            prompt,
            old_answer,
            target_answer,
            int(layer_idx),
            int(token_pos),
            diagnostics=grad_diag,
            override_vec=path_vec,
        )
        gradient_diags.append(grad_diag)
        if gradient is None:
            continue
        gradients.append(gradient.detach().float())
        valid_alphas.append(alpha)
        # Memory optimization: move gradient to CPU immediately (real saving);
        # the physical cache clear is gated behind the interval knob.
        if torch.cuda.is_available():
            gradients[-1] = gradients[-1].cpu()
        _maybe_empty_cache()

    basis, residual_norms, basis_diag = _ordered_harmful_gradient_basis(
        gradients,
        max_rank=max_rank,
        eps=basis_eps,
    )
    if not basis:
        return [], [], {
            'path_alphas_requested': [float(x) for x in path_alphas],
            'path_alphas_valid': valid_alphas,
            'path_gradient_diagnostics': gradient_diags,
            **basis_diag,
            'weighting': str(weighting),
            'basis_weights': [],
        }

    # Ablation control: replace the causally-estimated harmful directions with
    # random orthonormal directions of the same rank / dimensionality.  Shows
    # that suppressing the *localized* directions — not arbitrary directions —
    # is what matters.
    if randomize_directions:
        dim = int(basis[0].numel())
        rank = len(basis)
        rng = np.random.default_rng(int(layer_idx) * 100003 + int(token_pos) + 7919)
        mat = rng.standard_normal((dim, rank)).astype(np.float64)
        q, _ = np.linalg.qr(mat)  # dim x rank, orthonormal columns
        rand_basis = []
        for j in range(rank):
            v = torch.from_numpy(q[:, j]).to(device=basis[j].device, dtype=basis[j].dtype)
            rand_basis.append(v.reshape(basis[j].shape))
        basis = rand_basis
        basis_diag = dict(basis_diag or {})
        basis_diag['ablation_randomized_directions'] = True
        basis_diag['ablation_random_basis_rank'] = int(rank)

    weighting = str(weighting).lower()
    if weighting == 'residual_energy':
        values = np.square(np.asarray(residual_norms, dtype=float))
        if not np.isfinite(values).all() or float(values.sum()) <= 0:
            values = np.ones(len(basis), dtype=float)
    else:
        values = np.ones(len(basis), dtype=float)
    values = values / max(float(values.sum()), 1e-12)
    weights = [float(x) for x in values.tolist()]

    diagnostics = {
        'path_alphas_requested': [float(x) for x in path_alphas],
        'path_alphas_valid': valid_alphas,
        'path_gradient_diagnostics': gradient_diags,
        **basis_diag,
        'weighting': weighting,
        'basis_weights': weights,
    }
    return basis, weights, diagnostics


def _target_nll_loss_for_prompt(model, tok, prompt: str, target: str) -> torch.Tensor:
    return _target_sequence_loss_bundle(model, tok, prompt, target, vocab_margin_gamma=0.0)['nll']

def _select_editable_params_from_weights_copy(model, weights_copy: Dict, args):
    named_params = dict(model.named_parameters())
    old_requires_grad = {n: p.requires_grad for n, p in named_params.items()}
    editable = []
    initial_state = {}
    for _name, param in named_params.items():
        param.requires_grad_(False)
    for name, orig in list(weights_copy.items()):
        param = named_params.get(name)
        if param is None or not torch.is_tensor(orig):
            continue
        if param.data.ndim != 2:
            continue
        orig_t = orig.to(device=param.data.device, dtype=param.data.dtype)
        delta_norm = float(torch.linalg.norm((param.data - orig_t).float()).item())
        if delta_norm <= float(getattr(args, 'param_min_delta_norm', 1e-09)):
            continue
        param.requires_grad_(True)
        editable.append((name, param))
        # Keep a post-base-edit snapshot only for numerical-error rollback.
        # It is not used as an optimization objective.
        initial_state[name] = param.detach().clone()
    return editable, initial_state, old_requires_grad

def _restore_requires_grad(model, old_requires_grad: Dict[str, bool]) -> None:
    for n, p in model.named_parameters():
        if n in old_requires_grad:
            p.requires_grad_(old_requires_grad[n])


def _gradient_list_dot(
    lhs: Sequence[Optional[torch.Tensor]],
    rhs: Sequence[Optional[torch.Tensor]],
) -> float:
    """Global inner product with one host synchronization per device.

    Products stay in float32; only the reduction accumulator is float64.  This
    avoids allocating full-size double tensors and avoids one ``.item()`` GPU
    synchronization for every editable parameter.
    """
    per_device: Dict[str, torch.Tensor] = {}
    for left, right in zip(lhs, rhs):
        if left is None or right is None:
            continue
        if left.device != right.device:
            right = right.to(left.device)
        partial = torch.sum(left.float() * right.float(), dtype=torch.float64)
        key = str(left.device)
        per_device[key] = partial if key not in per_device else per_device[key] + partial
    return float(sum(float(value.detach().cpu().item()) for value in per_device.values()))

def _gradient_list_norm(grads: Sequence[Optional[torch.Tensor]]) -> float:
    return float(math.sqrt(max(_gradient_list_dot(grads, grads), 0.0)))


def _stack_same_device(tensors: Sequence[torch.Tensor], target_device=None):
    """Stack per-term tensors that may live on different devices.

    Under ``device_map="auto"`` the edited layers (and thus their per-layer /
    per-head loss terms) are spread across GPUs, so a plain ``torch.stack`` on
    the collected list raises "tensors on cuda:0 and cuda:1".  We first move
    every term to one common device.  Cross-device ``.to()`` is differentiable,
    so the autograd path to each parameter's own device is preserved.  When all
    terms are already co-located (single-GPU) this is a cheap no-op copy target.
    """
    if target_device is None:
        target_device = tensors[0].device
    moved = [t if t.device == target_device else t.to(target_device) for t in tensors]
    return torch.stack(moved)


def _clone_gradient_list(
    grads: Sequence[Optional[torch.Tensor]],
) -> List[Optional[torch.Tensor]]:
    return [None if grad is None else grad.clone() for grad in grads]


def _scale_gradient_list(
    grads: Sequence[Optional[torch.Tensor]],
    scale: float,
) -> List[Optional[torch.Tensor]]:
    return [None if grad is None else grad * float(scale) for grad in grads]


def _project_gradient_to_higher_priority_nullspace(
    grads: Sequence[Optional[torch.Tensor]],
    protected_basis: Sequence[Tuple[str, Sequence[Optional[torch.Tensor]]]],
    eps: float,
) -> Tuple[List[Optional[torch.Tensor]], List[Dict[str, float]]]:
    """Remove every component along higher-priority task gradients.

    ``protected_basis`` is built by Gram--Schmidt in priority order.  Therefore
    projecting L_middle against the L_early basis gives
    <g_middle_projected, g_early> = 0, while projecting L_late against the
    resulting two-vector basis makes it orthogonal to the span of both
    g_early and g_middle.  This is a first-order, local no-interference
    guarantee in the Euclidean parameter-gradient metric.
    """
    projected = _clone_gradient_list(grads)
    diagnostics: List[Dict[str, float]] = []
    floor = max(float(eps), 1e-30)

    for protected_name, basis_vector in protected_basis:
        basis_sq_norm = _gradient_list_dot(basis_vector, basis_vector)
        dot_before = _gradient_list_dot(projected, basis_vector)
        total_coefficient = 0.0
        # Two modified-Gram--Schmidt passes materially reduce float32 residuals
        # for very large model gradients without changing the target subspace.
        if basis_sq_norm > floor:
            for _reorthogonalization_pass in range(2):
                current_dot = _gradient_list_dot(projected, basis_vector)
                coefficient = current_dot / max(basis_sq_norm, floor)
                total_coefficient += float(coefficient)
                for idx, (grad, basis_grad) in enumerate(zip(projected, basis_vector)):
                    if grad is None or basis_grad is None:
                        continue
                    if grad.device != basis_grad.device:
                        basis_grad = basis_grad.to(grad.device)
                    projected[idx] = grad - float(coefficient) * basis_grad
        dot_after = _gradient_list_dot(projected, basis_vector)
        diagnostics.append({
            'protected_task': str(protected_name),
            'dot_before': float(dot_before),
            'dot_after': float(dot_after),
            'projection_coefficient': float(total_coefficient),
            'protected_basis_sq_norm': float(basis_sq_norm),
        })

    return projected, diagnostics



def apply_matched_single_objective_refinement(
    model,
    tok,
    hparams,
    weights_copy: Dict,
    request: Dict,
    clean_prompt: str,
    rep_payload: Dict,
    selected_heads: Sequence[Tuple[int, int]],
    middle_references: Sequence[MiddlePropagationReference],
    args,
) -> Dict:
    """Run Direct-RM or Uniform-HS under the same RSR update budget.

    Direct-RM optimizes only the Rep-prompt rollback margin.

    Uniform-HS uses the exact early layers and selected middle/late head locations
    used by full RSR, but replaces all stage-specific losses with one uniformly
    averaged hidden-state consistency objective. Clean references and drift
    denominators are frozen from the base-edited model.
    """
    variant = str(getattr(args, 'refinement_variant', 'direct_rm'))
    if variant not in {'direct_rm', 'uniform_hs'}:
        raise ValueError(f'Unsupported matched single-objective variant: {variant}')

    rep_prompt = str((rep_payload or {}).get('prompt', ''))
    log = {
        'method': variant,
        'method_label': refinement_method_label(args),
        'enabled': True,
        'steps': int(getattr(args, 'refinement_steps', 30)),
        'lr': float(getattr(args, 'refinement_lr', 1e-5)),
        'grad_clip': float(getattr(args, 'refinement_grad_clip', 0.1)),
        'normalize_losses': bool(getattr(args, 'normalize_losses', True)),
        'loss_norm_floor': float(getattr(args, 'loss_norm_floor', 1e-3)),
        'single_objective_weight': float(getattr(args, 'baseline_loss_weight', 1.0)),
        'editable_parameters': [],
        'loss_trace': [],
        'errors': [],
        'warnings': [],
        'prompt': rep_prompt,
        'same_budget_protocol': {
            'same_editable_scope': True,
            'same_optimizer': 'AdamW',
            'same_steps': True,
            'same_learning_rate': True,
            'same_global_gradient_clip': True,
            'same_rep_prompt': True,
        },
    }
    if not rep_prompt:
        log['errors'].append('empty_rep_prompt')
        return log
    if log['steps'] <= 0:
        return log

    editable, initial_state, old_requires_grad = _select_editable_params_from_weights_copy(
        model, weights_copy, args
    )
    log['editable_parameters'] = [name for name, _ in editable]
    if not editable:
        _restore_requires_grad(model, old_requires_grad)
        log['errors'].append('no_editable_parameters_from_weights_copy')
        return log

    old_answer = str(request['target_true']['str'])
    target_answer = str(request['target_new']['str'])
    subject = str(request.get('subject', ''))
    device = next(model.parameters()).device

    early_layers: List[int] = []
    clean_subject_pos = rep_subject_pos = None
    fixed_clean_mlp: Dict[int, torch.Tensor] = {}
    fixed_rep_mlp: Dict[int, torch.Tensor] = {}
    fixed_clean_heads: Dict[Tuple[int, int], torch.Tensor] = {}
    fixed_rep_heads: Dict[Tuple[int, int], torch.Tensor] = {}
    matched_heads: List[Tuple[int, int]] = []

    if variant == 'uniform_hs':
        early_layers = _resolve_key_grad_layers(model, hparams, args)
        clean_positions = _subject_positions_no_fallback(tok, clean_prompt, subject)
        if not clean_positions:
            clean_positions = _token_positions_for_subject(tok, clean_prompt, subject)
        prefix_positions = _subject_positions_no_fallback(tok, rep_prompt, subject)
        if not prefix_positions:
            prefix_positions = _token_positions_for_subject(tok, rep_prompt, subject)
        if not clean_positions or not prefix_positions:
            _restore_requires_grad(model, old_requires_grad)
            log['errors'].append('subject_position_not_found_for_uniform_hs')
            return log
        clean_subject_pos = int(clean_positions[-1])
        rep_subject_pos = int(prefix_positions[-1])

        matched_heads = sorted(set(
            [(int(ref.layer), int(ref.head)) for ref in (middle_references or [])]
            + [(int(layer), int(head)) for layer, head in (selected_heads or [])]
        ))
        fixed_clean_mlp, fixed_clean_heads = _capture_refinement_prompt_activations(
            model,
            tok,
            clean_prompt,
            {int(layer): clean_subject_pos for layer in early_layers},
            middle_heads=matched_heads,
            detach=True,
        )
        fixed_rep_mlp, fixed_rep_heads = _capture_refinement_prompt_activations(
            model,
            tok,
            rep_prompt,
            {int(layer): rep_subject_pos for layer in early_layers},
            middle_heads=matched_heads,
            detach=True,
        )
        log['matched_locations'] = {
            'early_layers': [int(layer) for layer in early_layers],
            'middle_heads': heads_to_strings([ref.key for ref in (middle_references or [])]),
            'late_heads': heads_to_strings(selected_heads or []),
            'union_heads': heads_to_strings(matched_heads),
        }

    master_entries = []
    for name, model_param in editable:
        master_param = torch.nn.Parameter(
            model_param.detach().float().clone(), requires_grad=True
        )
        master_entries.append((name, model_param, master_param))
    optimizer = torch.optim.AdamW(
        [master for _name, _model_param, master in master_entries],
        lr=log['lr'],
        betas=(0.9, float(getattr(args, 'refinement_adam_beta2', 0.99))),
        eps=float(getattr(args, 'refinement_adam_eps', 1e-4)),
        weight_decay=0.0,
        foreach=bool(getattr(args, 'optimizer_foreach', True)),
    )
    gradient_floor = max(float(log['loss_norm_floor']), 1e-12)
    uniform_eps = float(getattr(args, 'uniform_hs_drift_eps', 1e-8))
    was_training = bool(model.training)
    model.eval()

    try:
        for step in range(log['steps']):
            optimizer.zero_grad(set_to_none=True)
            for _name, model_param in editable:
                model_param.grad = None

            diagnostics: Dict[str, object] = {'step': int(step), 'variant': variant}
            if variant == 'direct_rm':
                old_nll = _batched_target_sequence_nll(
                    model, tok, rep_prompt, old_answer, 1
                )[0]
                new_nll = _batched_target_sequence_nll(
                    model, tok, rep_prompt, target_answer, 1
                )[0]
                rollback_margin = new_nll - old_nll
                attack_term = torch.relu(
                    rollback_margin + float(getattr(args, 'direct_rm_margin', 0.0))
                ).pow(2)
                clean_weight = float(getattr(args, 'direct_rm_clean_weight', 0.0))
                clean_term = torch.zeros((), device=attack_term.device)
                clean_margin_value = None
                if clean_weight > 0:
                    clean_old_nll = _batched_target_sequence_nll(
                        model, tok, clean_prompt, old_answer, 1
                    )[0]
                    clean_new_nll = _batched_target_sequence_nll(
                        model, tok, clean_prompt, target_answer, 1
                    )[0]
                    clean_margin = clean_new_nll - clean_old_nll
                    clean_term = torch.relu(
                        clean_margin + float(getattr(args, 'direct_rm_clean_margin', 0.0))
                    ).pow(2)
                    clean_margin_value = float(clean_margin.detach().cpu().item())
                loss = attack_term + clean_weight * clean_term
                diagnostics.update({
                    'rollback_margin': float(rollback_margin.detach().cpu().item()),
                    'attack_hinge_sq': float(attack_term.detach().cpu().item()),
                    'clean_margin': clean_margin_value,
                    'clean_hinge_sq': float(clean_term.detach().cpu().item()),
                })
            else:
                current_rep_mlp, current_rep_heads = _capture_refinement_prompt_activations(
                    model,
                    tok,
                    rep_prompt,
                    {int(layer): int(rep_subject_pos) for layer in early_layers},
                    middle_heads=matched_heads,
                    detach=False,
                )
                terms: List[torch.Tensor] = []
                early_count = head_count = 0
                for layer in early_layers:
                    current = current_rep_mlp.get(int(layer))
                    clean = fixed_clean_mlp.get(int(layer))
                    rep = fixed_rep_mlp.get(int(layer))
                    if current is None or clean is None or rep is None:
                        continue
                    current = current.float().reshape(-1)
                    clean = clean.to(current.device, dtype=current.dtype).reshape(-1)
                    rep = rep.to(current.device, dtype=current.dtype).reshape(-1)
                    if current.numel() != clean.numel() or rep.numel() != clean.numel():
                        continue
                    denominator = torch.sum((rep - clean) ** 2).detach() + uniform_eps
                    terms.append(torch.sum((current - clean) ** 2) / denominator)
                    early_count += 1
                for head in matched_heads:
                    current = current_rep_heads.get(head)
                    clean = fixed_clean_heads.get(head)
                    rep = fixed_rep_heads.get(head)
                    if current is None or clean is None or rep is None:
                        continue
                    current = current.float().reshape(-1)
                    clean = clean.to(current.device, dtype=current.dtype).reshape(-1)
                    rep = rep.to(current.device, dtype=current.dtype).reshape(-1)
                    if current.numel() != clean.numel() or rep.numel() != clean.numel():
                        continue
                    denominator = torch.sum((rep - clean) ** 2).detach() + uniform_eps
                    terms.append(torch.sum((current - clean) ** 2) / denominator)
                    head_count += 1
                if not terms:
                    log['errors'].append(f'no_uniform_hs_terms_at_step_{step}')
                    break
                loss = _stack_same_device(terms, device).mean()
                diagnostics.update({
                    'n_uniform_terms': int(len(terms)),
                    'n_early_terms': int(early_count),
                    'n_head_terms': int(head_count),
                })

            if not torch.is_tensor(loss) or not loss.requires_grad:
                log['errors'].append(f'loss_has_no_gradient_at_step_{step}')
                break
            editable_params = [param for _name, param in editable]
            grads = torch.autograd.grad(
                loss, editable_params, retain_graph=False, create_graph=False,
                allow_unused=True,
            )
            finite_grads: List[Optional[torch.Tensor]] = []
            bad_names = []
            for (name, _param), grad in zip(editable, grads):
                if grad is None:
                    finite_grads.append(None)
                    continue
                grad32 = grad.detach().float()
                if not torch.isfinite(grad32).all():
                    bad_names.append(name)
                    finite_grads.append(None)
                else:
                    finite_grads.append(grad32)
            if bad_names:
                log['errors'].append(
                    f'non_finite_gradient_at_step_{step}:' + ','.join(bad_names)
                )
                _restore_editable_to_initial_state(editable, initial_state)
                break

            raw_grad_norm = _gradient_list_norm(finite_grads)
            if log['normalize_losses']:
                scale = float(log['single_objective_weight']) / max(
                    raw_grad_norm, gradient_floor
                )
            else:
                scale = float(log['single_objective_weight'])
            scaled_grads = _scale_gradient_list(finite_grads, scale)
            for (_name, _model_param, master_param), grad in zip(
                master_entries, scaled_grads
            ):
                master_param.grad = (
                    None if grad is None else grad.to(master_param.device).clone()
                )

            grad_clip = float(log['grad_clip'])
            if grad_clip > 0:
                pre_clip = torch.nn.utils.clip_grad_norm_(
                    [master for _name, _model_param, master in master_entries],
                    max_norm=grad_clip,
                    error_if_nonfinite=True,
                )
                pre_clip_value = float(pre_clip.detach().cpu().item())
            else:
                pre_clip_value = _gradient_list_norm(scaled_grads)
            optimizer.step()
            for _name, model_param, master_param in master_entries:
                model_param.data.copy_(
                    master_param.data.to(model_param.device, dtype=model_param.dtype)
                )
            if not _editable_params_all_finite(editable):
                log['errors'].append(f'non_finite_parameter_after_step_{step}')
                _restore_editable_to_initial_state(editable, initial_state)
                break

            total_delta_sq = 0.0
            for name, model_param in editable:
                initial = initial_state[name].to(model_param.device, dtype=torch.float32)
                delta = model_param.float() - initial
                total_delta_sq += float(torch.sum(delta * delta).detach().cpu().item())
            diagnostics.update({
                'loss': float(loss.detach().cpu().item()),
                'raw_parameter_grad_norm': float(raw_grad_norm),
                'gradient_scale': float(scale),
                'clip_grad_norm_return': float(pre_clip_value),
                'parameter_delta_l2': float(math.sqrt(max(total_delta_sq, 0.0))),
            })
            log['loss_trace'].append(diagnostics)
            _maybe_empty_cache(step)
    except Exception as exc:
        log['errors'].append(f'{variant}_runtime_error:{type(exc).__name__}:{exc}')
        _restore_editable_to_initial_state(editable, initial_state)
    finally:
        _restore_requires_grad(model, old_requires_grad)
        if was_training:
            model.train()
        else:
            model.eval()
    return log


def apply_directional_loss_refinement(model, tok, hparams, weights_copy: Dict, request: Dict, clean_prompt: str, rep_payload: Dict, selected_heads: Sequence[Tuple[int, int]], selected_head_scores: Optional[Dict[Tuple[int, int], float]], middle_references: Sequence[MiddlePropagationReference], middle_scores: Optional[Dict[Tuple[int, int], float]], middle_source: str, args) -> Dict:
    """RSR-Edit refinement with a path-aware low-rank early MLP loss.

    For each selected layer, sample full-sequence rollback-margin gradients
    along the clean-to-attack MLP-key interpolation path, beginning at the
    attack endpoint.  Ordered orthogonalization yields a nested harmful basis
    Q=[q_1,...,q_r], where q_1 is exactly the original attack-only gradient.

    The early MLP loss penalizes every positive harmful-subspace coordinate of the
    current attack-clean drift:

        L_early = sum_j w_j * ReLU(<K_attack-K_clean, q_j> - margin)^2.

    The basis is stop-gradient.  This remains a loss-based parameter refinement;
    it does not directly project or overwrite model activations at inference.
    """
    log = {
        'method': str(getattr(args, 'refinement_variant', 'full')),
        'method_label': refinement_method_label(args),
        'margin_mode': 'full_sequence_mean_teacher_forced_nll',
        'late_head_selector': 'abl_only',
        'head_direction_mode': 'full_sequence_teacher_forced_logit_contribution',
        'enabled': True,
        'steps': int(getattr(args, 'refinement_steps', 15)),
        'lr': float(getattr(args, 'refinement_lr', 1e-5)),
        'early_loss_enabled': bool(getattr(args, 'early_loss', False)),
        'late_loss_enabled': bool(getattr(args, 'late_loss', False)),
        'middle_loss_enabled': bool(getattr(args, 'middle_loss', False)),
        'normalize_losses': bool(getattr(args, 'normalize_losses', False)),
        'normalization_mode': 'parameter_gradient' if bool(getattr(args, 'normalize_losses', False)) else 'none',
        'ordered_gradient_projection': bool(
            getattr(args, 'ordered_gradient_projection', True)
        ),
        'gradient_priority': [
            'L_' + name for name in _parse_gradient_priority(
                getattr(args, 'gradient_priority', 'early,middle,late')
            )
        ],
        'gradient_projection_mode': 'ordered_gram_schmidt_nullspace',
        'gradient_projection_eps': float(
            getattr(args, 'gradient_projection_eps', 1e-12)
        ),
        'loss_norm_floor': float(getattr(args, 'loss_norm_floor', 1e-3)),
        'key_weight': float(getattr(args, 'early_loss_weight', 1.0)),
        'key_loss_type': 'online_path_gradient_low_rank_harmful_subspace_mlp_post_activation',
        'key_representation': 'post_activation_mlp_key_down_proj_input',
        'early_margin': float(getattr(args, 'early_margin', 0.0)),
        'early_eps': float(getattr(args, 'early_eps', 1e-12)),
        'early_subspace_rank': int(getattr(args, 'early_subspace_rank', 4)),
        'early_path_alphas': _parse_key_path_alphas(
            getattr(args, 'early_path_alphas', '1.0,0.75,0.5,0.25,0.0')
        ),
        'early_basis_eps': float(getattr(args, 'early_basis_eps', 1e-6)),
        'early_direction_weighting': str(
            getattr(args, 'early_direction_weighting', 'uniform')
        ),
        'early_basis_refresh_interval': int(
            getattr(args, 'early_basis_refresh_interval', 0)
        ),
        'head_direction_weight': float(getattr(args, 'late_loss_weight', 1.0)),
        'middle_weight': float(getattr(args, 'middle_loss_weight', 1.0)),
        'head_direction_gamma': float(getattr(args, 'late_margin', 0.0)),
        'head_score_weighting': bool(getattr(args, 'head_score_weighting', True)),
        'middle_constraint_mode': 'middle_relation_output',
        'middle_mechanism': 'physical_middle_relation_propagation',
        'middle_score_mode': 'drift_x_causal',
        'middle_target_beta': float(getattr(args, 'middle_target_beta', 1.0)),
        'middle_drift_eps': float(getattr(args, 'middle_drift_eps', 1e-8)),
        'middle_score_weighting': bool(getattr(args, 'middle_score_weighting', True)),
        'middle_source': str(middle_source or ''),
        'layer_mode': str(getattr(args, 'early_layer_mode', 'post_edit')),
        'early_layer_frac': float(getattr(args, 'early_layer_frac', 1 / 3)),
        'middle_start_frac': float(getattr(args, 'middle_start_frac', 1 / 3)),
        'middle_end_frac': float(getattr(args, 'middle_end_frac', 2 / 3)),
        'layer_cap_rule': 'max_layer=ceil(early_layer_frac*num_transformer_layers)-1',
        'late_pool_layer_frac': float(getattr(args, 'pool_layer_frac', 1 / 3)),
        'max_intervention_layer': int(
            _key_grad_max_intervention_layer(
                model, float(getattr(args, 'early_layer_frac', 1 / 3))
            )
        ),
        'optimizer': 'fp32_master_adamw_with_hierarchical_projected_gradients',
        'adam_eps': float(getattr(args, 'refinement_adam_eps', 1e-4)),
        'adam_beta2': float(getattr(args, 'refinement_adam_beta2', 0.99)),
        'layers': [],
        'selected_heads': heads_to_strings(selected_heads or []),
        'active_selected_heads': [],
        'selected_head_scores': {},
        'selected_middle_heads': heads_to_strings([ref.key for ref in middle_references or []]),
        'active_selected_middle_heads': [],
        'selected_middle_scores': {},
        'editable_parameters': [],
        'editable_parameter_dtypes': {},
        'prefixes': [],
        'key_positions': {},
        'key_grad_diagnostics': [],
        'warnings': [],
        'old_direction_token_ids': [],
        'new_direction_token_ids': [],
        'initial_loss_references': {},
        'loss_trace': [],
        'active_objectives': (
            (['L_early'] if bool(getattr(args, 'early_loss', False)) else [])
            + (['L_middle'] if bool(getattr(args, 'middle_loss', False)) else [])
            + (['L_late'] if bool(getattr(args, 'late_loss', False)) else [])
        ),
        'removed_legacy_objectives': [
            'offline_key_grad',
            'legacy_key_reference_mse',
            'key_l2',
            'global_margin',
            'target_vocab_margin',
            'legacy_middle_head_output_margin',
            'legacy_middle_head_causal_bridge',
        ],
        'errors': [],
    }
    if log['steps'] <= 0:
        return log
    old_answer = request['target_true']['str']
    target_answer = request['target_new']['str']
    subject = request.get('subject', '')
    device = next(model.parameters()).device
    log['old_direction_token_ids'] = _answer_token_ids(tok, old_answer)
    log['new_direction_token_ids'] = _answer_token_ids(tok, target_answer)
    if not isinstance(rep_payload, dict) or not rep_payload.get('prompt'):
        log['errors'].append('empty_unified_rep_prompt')
        return log
    rep_prompt = str(rep_payload['prompt'])
    log['prefixes'] = [{'name': rep_payload.get('name', 'prefix'), 'prompt': rep_prompt, 'repeat': int(rep_payload.get('repeat', 0)), 'prefix_unit': rep_payload.get('prefix_unit', ''), 'prefix_text': rep_payload.get('prefix_text', '')}]

    inferred_edit_layers = sorted({
        int(layer)
        for layer in _infer_hparams_layers(hparams)
        if 0 <= int(layer) < model_num_layers_auto(model)
    })
    log['edit_layers'] = inferred_edit_layers
    layers = _resolve_key_grad_layers(model, hparams, args) if log['early_loss_enabled'] and log['key_weight'] > 0 else []
    log['layers'] = [int(layer) for layer in layers]
    log['layers_after_first_third_cap'] = [int(layer) for layer in layers]
    log['key_loss_causal_scope'] = (
        'strictly_downstream_of_base_edit'
        if log['layer_mode'] in {'post_edit', 'all_after_edit', 'last_third'}
        else 'legacy_may_include_edit_layer'
    )
    if log['early_loss_enabled'] and log['key_weight'] > 0 and not layers:
        log['errors'].append('empty_key_grad_layers_after_first_third_cap')
        log['warnings'].append(
            'No requested Key-gradient layer remained after enforcing '
            f"max_intervention_layer={log['max_intervention_layer']}. "
            'Choose an earlier edit layer or a compatible layer mode.'
        )
        return log
    if log['layer_mode'] in {'edit', 'edit_plus_next'}:
        log['warnings'].append(
            'legacy_key_layer_mode_may_include_a_key_that_is_upstream_of_its_own_editable_down_projection'
        )

    normalized_selected_heads = [(int(l), int(h)) for l, h in selected_heads or []]
    if log['late_loss_enabled'] and log['head_direction_weight'] > 0 and not normalized_selected_heads:
        log['errors'].append('empty_selected_heads_for_head_direction')
        return log
    score_map = {}
    for head in normalized_selected_heads:
        score = float((selected_head_scores or {}).get(head, 1.0)) if log['head_score_weighting'] else 1.0
        score_map[head] = max(score, 1e-6)
    log['selected_head_scores'] = {f'{l}.{h}': float(score_map[l, h]) for l, h in normalized_selected_heads}
    log['active_selected_heads'] = heads_to_strings(normalized_selected_heads)

    normalized_middle_references = list(middle_references or [])
    middle_score_map = {}
    for ref in normalized_middle_references:
        head = ref.key
        score = float((middle_scores or {}).get(head, ref.score if ref.score else 1.0)) if log['middle_score_weighting'] else 1.0
        middle_score_map[head] = max(score, 1e-6)
    log['selected_middle_scores'] = {f'{head[0]}.{head[1]}': float(score) for head, score in middle_score_map.items()}
    log['selected_middle_scores'] = dict(log['selected_middle_scores'])
    log['active_selected_middle_heads'] = heads_to_strings([ref.key for ref in normalized_middle_references])
    if log['middle_loss_enabled'] and log['middle_weight'] > 0 and not normalized_middle_references:
        log['errors'].append('empty_selected_middle_targets')
        if bool(getattr(args, 'middle_require_heads', False)):
            return log

    editable, initial_state, old_requires_grad = _select_editable_params_from_weights_copy(model, weights_copy, args)
    log['editable_parameters'] = [name for name, _ in editable]
    log['editable_parameter_dtypes'] = {name: str(param.dtype) for name, param in editable}
    if not editable:
        _restore_requires_grad(model, old_requires_grad)
        log['errors'].append('no_editable_parameters_from_weights_copy')
        return log

    clean_subject_pos = rep_subject_pos = None
    if log['early_loss_enabled'] and log['key_weight'] > 0:
        clean_positions = _subject_positions_no_fallback(tok, clean_prompt, subject)
        if not clean_positions:
            clean_positions = _token_positions_for_subject(tok, clean_prompt, subject)
        prefix_positions = _subject_positions_no_fallback(tok, rep_prompt, subject)
        if not prefix_positions:
            prefix_positions = _token_positions_for_subject(tok, rep_prompt, subject)
        log['key_positions'] = {
            'clean_subject_positions': [int(x) for x in clean_positions],
            'rep_subject_positions': [int(x) for x in prefix_positions],
        }
        if not clean_positions or not prefix_positions:
            _restore_requires_grad(model, old_requires_grad)
            log['errors'].append('subject_position_not_found_for_key_grad_loss')
            return log
        clean_subject_pos = int(clean_positions[-1])
        rep_subject_pos = int(prefix_positions[-1])

    master_entries = []
    for name, model_param in editable:
        master_param = torch.nn.Parameter(model_param.detach().float().clone(), requires_grad=True)
        master_entries.append((name, model_param, master_param))
    optimizer = torch.optim.AdamW([master for _name, _model_param, master in master_entries], lr=log['lr'], betas=(0.9, log['adam_beta2']), eps=log['adam_eps'], weight_decay=0.0, foreach=bool(getattr(args, 'optimizer_foreach', True)))
    was_training = model.training
    model.eval()
    grad_clip = float(getattr(args, 'refinement_grad_clip', 0.1))
    gradient_norm_floor = max(float(log['loss_norm_floor']), 1e-12)
    # Per-layer stop-gradient bases.  The default refresh interval 0 computes
    # each basis once at step 0, which keeps the multi-rank loss practical.
    # A positive interval recomputes it every N optimizer steps.
    key_basis_cache: Dict[int, Dict[str, object]] = {}

    def _raw_value(loss: torch.Tensor) -> float:
        return float(loss.detach().float().cpu().item())

    try:
        for step in range(log['steps']):
            optimizer.zero_grad(set_to_none=True)
            for _name, model_param in editable:
                model_param.grad = None

            # Exact forward fusion: capture every requested early-layer key and
            # every selected middle-stage signal with at most two forwards per step:
            # one clean-prompt forward and one induction-prompt forward.
            clean_key_map: Dict[int, torch.Tensor] = {}
            prefix_key_map: Dict[int, torch.Tensor] = {}
            current_middle_map: Dict[Tuple[int, int], torch.Tensor] = {}
            if log['early_loss_enabled'] and log['key_weight'] > 0:
                clean_key_map, _ = _capture_refinement_prompt_activations(
                    model,
                    tok,
                    clean_prompt,
                    {int(layer): int(clean_subject_pos) for layer in layers},
                    middle_heads=[],
                    detach=True,
                )
            prefix_mlp_positions = (
                {int(layer): int(rep_subject_pos) for layer in layers}
                if log['early_loss_enabled'] and log['key_weight'] > 0
                else {}
            )
            active_middle_heads = (
                [ref.key for ref in normalized_middle_references]
                if log['middle_loss_enabled'] and log['middle_weight'] > 0
                else []
            )
            if prefix_mlp_positions or active_middle_heads:
                prefix_key_map, current_middle_map = _capture_refinement_prompt_activations(
                    model,
                    tok,
                    rep_prompt,
                    prefix_mlp_positions,
                    middle_heads=active_middle_heads,
                    detach=False,
                )

            key_losses = []
            key_alignments = []
            key_grad_norms = []
            key_direction_count = 0
            key_active_direction_count = 0
            key_realized_ranks = []
            key_layer_diagnostics: Dict[str, Dict[str, object]] = {}
            if log['early_loss_enabled'] and log['key_weight'] > 0:
                assert clean_subject_pos is not None and rep_subject_pos is not None
                refresh_interval = int(log['early_basis_refresh_interval'])
                for layer in layers:
                    layer = int(layer)
                    layer_diag: Dict[str, object] = {
                        'layer': int(layer),
                        'status': 'started',
                        'clean_subject_position': int(clean_subject_pos),
                        'rep_subject_position': int(rep_subject_pos),
                        'key_representation': 'post_activation_mlp_key_down_proj_input',
                        'requested_rank': int(log['early_subspace_rank']),
                    }
                    key_layer_diagnostics[str(layer)] = layer_diag

                    clean_vec = clean_key_map.get(layer)
                    prefix_vec = prefix_key_map.get(layer)

                    layer_diag['clean_key_available'] = bool(
                        clean_vec is not None and torch.is_tensor(clean_vec)
                    )
                    layer_diag['prefix_key_available'] = bool(
                        prefix_vec is not None and torch.is_tensor(prefix_vec)
                    )
                    layer_diag['prefix_key_requires_grad'] = bool(
                        torch.is_tensor(prefix_vec) and prefix_vec.requires_grad
                    )
                    layer_diag['clean_key_numel'] = int(clean_vec.numel()) if torch.is_tensor(clean_vec) else 0
                    layer_diag['prefix_key_numel'] = int(prefix_vec.numel()) if torch.is_tensor(prefix_vec) else 0

                    if clean_vec is None or not torch.is_tensor(clean_vec):
                        layer_diag['status'] = 'skipped_clean_key_unavailable'
                        continue
                    if prefix_vec is None or not torch.is_tensor(prefix_vec):
                        layer_diag['status'] = 'skipped_prefix_key_unavailable'
                        continue
                    if not prefix_vec.requires_grad:
                        layer_diag['status'] = 'skipped_prefix_key_not_connected_to_editable_parameters'
                        continue
                    if clean_vec.numel() != prefix_vec.numel():
                        layer_diag['status'] = 'skipped_clean_prefix_key_size_mismatch'
                        continue

                    should_refresh = (
                        layer not in key_basis_cache
                        or (refresh_interval > 0 and step % refresh_interval == 0)
                    )
                    if should_refresh:
                        try:
                            basis, basis_weights, basis_diag = _build_path_gradient_harmful_basis(
                                model=model,
                                tok=tok,
                                prompt=rep_prompt,
                                old_answer=old_answer,
                                target_answer=target_answer,
                                layer_idx=layer,
                                token_pos=int(rep_subject_pos),
                                clean_vec=clean_vec,
                                attack_vec=prefix_vec.detach(),
                                path_alphas=log['early_path_alphas'],
                                max_rank=log['early_subspace_rank'],
                                basis_eps=log['early_basis_eps'],
                                weighting=log['early_direction_weighting'],
                                randomize_directions=bool(getattr(args, 'randomize_early_directions', False)),
                            )
                        except Exception as exc:
                            layer_diag['status'] = 'skipped_harmful_basis_build_failed'
                            layer_diag['harmful_basis_error'] = f'{type(exc).__name__}:{exc}'
                            continue
                        if not basis:
                            layer_diag['status'] = 'skipped_empty_harmful_basis'
                            layer_diag['harmful_basis'] = basis_diag
                            continue
                        key_basis_cache[layer] = {
                            'basis': [q.detach().float().cpu() for q in basis],
                            'weights': [float(w) for w in basis_weights],
                            'diagnostics': basis_diag,
                            'source_step': int(step),
                        }

                    cache_entry = key_basis_cache.get(layer)
                    if not cache_entry:
                        layer_diag['status'] = 'skipped_missing_harmful_basis_cache'
                        continue
                    basis = [
                        q.to(device=prefix_vec.device, dtype=torch.float32)
                        for q in cache_entry.get('basis', [])
                    ]
                    basis_weights = [float(w) for w in cache_entry.get('weights', [])]
                    if not basis or len(basis) != len(basis_weights):
                        layer_diag['status'] = 'skipped_invalid_harmful_basis_cache'
                        continue
                    if any(q.numel() != prefix_vec.numel() for q in basis):
                        layer_diag['status'] = 'skipped_harmful_basis_key_size_mismatch'
                        continue

                    drift = (
                        prefix_vec.float().reshape(-1)
                        - clean_vec.to(
                            device=prefix_vec.device,
                            dtype=torch.float32,
                        ).reshape(-1)
                    )
                    direction_alignments = [torch.sum(drift * q.reshape(-1)) for q in basis]
                    direction_terms = [
                        torch.relu(alignment - log['early_margin']).pow(2)
                        for alignment in direction_alignments
                    ]
                    weight_tensor = torch.tensor(
                        basis_weights,
                        device=drift.device,
                        dtype=drift.dtype,
                    )
                    weight_tensor = weight_tensor / weight_tensor.sum().clamp_min(1e-12)
                    term_tensor = torch.stack(direction_terms)
                    layer_term = torch.sum(weight_tensor * term_tensor)

                    if not layer_term.requires_grad:
                        layer_diag['status'] = 'skipped_key_term_has_no_gradient_path'
                        continue

                    key_losses.append(layer_term)
                    key_alignments.extend([a.detach().float() for a in direction_alignments])
                    basis_diag = dict(cache_entry.get('diagnostics', {}) or {})
                    for grad_norm in basis_diag.get('source_gradient_norms', []):
                        key_grad_norms.append(torch.tensor(float(grad_norm), dtype=torch.float32))
                    realized_rank = int(len(basis))
                    active_directions = int((term_tensor.detach() > 0).sum().cpu().item())
                    key_direction_count += realized_rank
                    key_active_direction_count += active_directions
                    key_realized_ranks.append(realized_rank)

                    layer_diag['status'] = 'active'
                    layer_diag['harmful_basis'] = basis_diag
                    layer_diag['basis_source_step'] = int(cache_entry.get('source_step', 0))
                    layer_diag['basis_refreshed_this_step'] = bool(should_refresh)
                    layer_diag['realized_rank'] = realized_rank
                    layer_diag['basis_weights'] = basis_weights
                    layer_diag['direction_alignments'] = [
                        float(x.detach().float().cpu().item()) for x in direction_alignments
                    ]
                    layer_diag['direction_raw_losses'] = [
                        float(x.detach().float().cpu().item()) for x in direction_terms
                    ]
                    layer_diag['n_active_directions'] = active_directions
                    layer_diag['raw_loss'] = float(layer_term.detach().float().cpu().item())

            key_loss = (
                _stack_same_device(key_losses, device).mean()
                if key_losses
                else torch.zeros((), device=device)
            )
            log['key_grad_diagnostics'].append({
                'step': int(step),
                'n_requested_layers': int(len(layers)),
                'n_active_terms': int(len(key_losses)),
                'n_harmful_directions': int(key_direction_count),
                'n_active_harmful_directions': int(key_active_direction_count),
                'mean_realized_rank': (
                    float(np.mean(key_realized_ranks)) if key_realized_ranks else 0.0
                ),
                'layers': key_layer_diagnostics,
            })
            if (
                log['early_loss_enabled']
                and log['key_weight'] > 0
                and not key_losses
            ):
                warning = f'no_valid_key_grad_terms_at_step_{step}'
                if warning not in log['warnings']:
                    log['warnings'].append(warning)

            head_terms, head_margins, head_weights = [], [], []
            if log['late_loss_enabled'] and log['head_direction_weight'] > 0 and normalized_selected_heads:
                try:
                    paired_contribs = _selected_head_sequence_contributions_pair(
                        model,
                        tok,
                        rep_prompt,
                        [old_answer, target_answer],
                        normalized_selected_heads,
                        detach=False,
                    )
                    old_contribs, new_contribs = paired_contribs[0], paired_contribs[1]
                except RuntimeError as exc:
                    # A two-sequence batch uses more peak memory. Fall back to
                    # the original exact sequential implementation on OOM.
                    if 'out of memory' not in str(exc).lower():
                        raise
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    old_contribs, _ = _selected_head_sequence_contributions(
                        model, tok, rep_prompt, old_answer, normalized_selected_heads, detach=False
                    )
                    new_contribs, _ = _selected_head_sequence_contributions(
                        model, tok, rep_prompt, target_answer, normalized_selected_heads, detach=False
                    )
                for head_key in normalized_selected_heads:
                    old_c = old_contribs.get(head_key)
                    new_c = new_contribs.get(head_key)
                    if old_c is None or new_c is None:
                        continue
                    margin = old_c - new_c
                    head_margins.append(margin)
                    head_terms.append(torch.relu(margin + log['head_direction_gamma']))
                    head_weights.append(score_map.get(head_key, 1.0))
            if head_terms:
                term_tensor = _stack_same_device(head_terms, device)
                weight_tensor = torch.tensor(head_weights, device=term_tensor.device, dtype=term_tensor.dtype)
                weight_tensor = weight_tensor / weight_tensor.sum().clamp_min(1e-8)
                head_direction_loss = torch.sum(weight_tensor * term_tensor)
                margin_tensor = _stack_same_device(head_margins, device)
                active_head_terms = int((term_tensor.detach() > 0).sum().cpu().item())
                mean_head_margin = float(margin_tensor.detach().float().mean().cpu().item())
                max_head_margin = float(margin_tensor.detach().float().max().cpu().item())
                min_head_margin = float(margin_tensor.detach().float().min().cpu().item())
            else:
                head_direction_loss = torch.zeros((), device=device)
                active_head_terms = 0
                mean_head_margin = max_head_margin = min_head_margin = 0.0

            if log['middle_loss_enabled'] and log['middle_weight'] > 0 and normalized_middle_references:
                middle_loss, middle_stats = middle_relation_propagation_loss(
                        model=model,
                        tok=tok,
                        induction_prompt=rep_prompt,
                        references=normalized_middle_references,
                        selected_scores=middle_score_map,
                        target_beta=log['middle_target_beta'],
                        drift_eps=log['middle_drift_eps'],
                        score_weighting=log['middle_score_weighting'],
                        current_signals=current_middle_map,
                )
                middle_stats = dict(middle_stats or {})
            else:
                middle_loss = torch.zeros((), device=device)
                middle_stats = {
                    'n_terms': 0,
                    'n_heads': 0,
                    'n_active_terms': 0,
                    'mean_normalized_middle_error': 0.0,
                    'max_normalized_middle_error': 0.0,
                    'min_normalized_middle_error': 0.0,
                    'mean_raw_middle_error': 0.0,
                }

            # Lexicographic priority is explicit: Early -> Middle -> Late.
            # Later task gradients are projected into the null space of every
            # higher-priority task gradient before gradients are combined.
            task_spec_map = {
                'early': (
                    'key_grad', key_loss,
                    bool(log['early_loss_enabled']) and float(log['key_weight']) != 0.0,
                    float(log['key_weight']),
                ),
                'middle': (
                    'middle_relation_propagation', middle_loss,
                    bool(log['middle_loss_enabled']) and float(log['middle_weight']) != 0.0,
                    float(log['middle_weight']),
                ),
                'late': (
                    'head_direction', head_direction_loss,
                    bool(log['late_loss_enabled']) and float(log['head_direction_weight']) != 0.0,
                    float(log['head_direction_weight']),
                ),
            }
            priority_names = _parse_gradient_priority(
                getattr(args, 'gradient_priority', 'early,middle,late')
            )
            task_specs = [task_spec_map[name] for name in priority_names]
            active_task_specs = [
                (name, loss, weight)
                for name, loss, enabled, weight in task_specs
                if enabled and torch.is_tensor(loss) and bool(getattr(loss, 'requires_grad', False))
            ]

            if not active_task_specs:
                active_counts = {
                    'key_grad_terms': int(len(key_losses)),
                    'late_head_terms': int(len(head_terms)),
                    'middle_relation_terms': int(middle_stats.get('n_terms', 0)),
                }
                log['errors'].append(
                    f'no_active_mechanism_loss_terms_at_step_{step}:'
                    + json.dumps(active_counts, ensure_ascii=False, sort_keys=True)
                )
                break

            editable_params = [model_param for _name, model_param in editable]
            combined_grads: List[Optional[torch.Tensor]] = [None] * len(editable_params)
            task_parameter_grad_norms: Dict[str, float] = {}
            task_parameter_gradient_scales: Dict[str, float] = {}
            task_active_parameter_counts: Dict[str, int] = {}
            task_normalized_loss_values: Dict[str, float] = {}
            task_projected_grad_norms: Dict[str, float] = {}
            task_projection_retained_fractions: Dict[str, float] = {}
            task_projection_diagnostics: Dict[str, List[Dict[str, float]]] = {}
            bad_grad_names = []

            # First collect and scale each task gradient independently.  We do
            # not add them yet, because the lower-priority gradients must be
            # projected against the higher-priority gradient span.
            scaled_task_grads: List[Tuple[str, List[Optional[torch.Tensor]]]] = []
            for task_idx, (task_name, task_loss, task_weight) in enumerate(active_task_specs):
                task_grads = torch.autograd.grad(
                    task_loss,
                    editable_params,
                    retain_graph=(task_idx < len(active_task_specs) - 1),
                    create_graph=False,
                    allow_unused=True,
                )

                finite_task_grads: List[Optional[torch.Tensor]] = []
                active_param_count = 0
                for (param_name, _model_param), grad in zip(editable, task_grads):
                    if grad is None:
                        finite_task_grads.append(None)
                        continue
                    grad32 = grad.detach().float()
                    if not torch.isfinite(grad32).all():
                        bad_grad_names.append(f'{task_name}:{param_name}')
                        finite_task_grads.append(None)
                        continue
                    finite_task_grads.append(grad32)
                    active_param_count += 1

                # One global reduction per device instead of one GPU->CPU
                # synchronization for every editable parameter.
                task_grad_norm = _gradient_list_norm(finite_task_grads)
                task_parameter_grad_norms[task_name] = task_grad_norm
                task_active_parameter_counts[task_name] = int(active_param_count)

                if log['normalize_losses']:
                    denominator = max(task_grad_norm, gradient_norm_floor)
                    task_scale = float(task_weight) / float(denominator)
                    task_normalized_loss_values[task_name] = (
                        _raw_value(task_loss) / float(denominator)
                    )
                else:
                    task_scale = float(task_weight)
                    task_normalized_loss_values[task_name] = _raw_value(task_loss)
                task_parameter_gradient_scales[task_name] = float(task_scale)
                scaled_task_grads.append(
                    (task_name, _scale_gradient_list(finite_task_grads, task_scale))
                )

            # Ordered Gram--Schmidt gradient surgery.  The basis after processing
            # task k spans the original gradients of all tasks up to k.  Thus:
            #   g_middle <- P_null(g_early) g_middle
            #   g_late   <- P_null(span(g_early, g_middle)) g_late
            # and the added lower-priority terms have zero first-order effect on
            # every higher-priority loss (up to floating-point tolerance).
            protected_basis: List[Tuple[str, List[Optional[torch.Tensor]]]] = []
            projection_eps = max(float(log['gradient_projection_eps']), 1e-30)
            for task_name, scaled_grads in scaled_task_grads:
                input_norm = _gradient_list_norm(scaled_grads)
                if log['ordered_gradient_projection'] and protected_basis:
                    projected_grads, projection_diag = (
                        _project_gradient_to_higher_priority_nullspace(
                            scaled_grads,
                            protected_basis,
                            eps=projection_eps,
                        )
                    )
                else:
                    projected_grads = _clone_gradient_list(scaled_grads)
                    projection_diag = []

                projected_norm = _gradient_list_norm(projected_grads)
                task_projected_grad_norms[task_name] = float(projected_norm)
                task_projection_retained_fractions[task_name] = float(
                    projected_norm / max(input_norm, projection_eps)
                )
                task_projection_diagnostics[task_name] = projection_diag

                for param_idx, projected_grad in enumerate(projected_grads):
                    if projected_grad is None:
                        continue
                    if combined_grads[param_idx] is None:
                        combined_grads[param_idx] = projected_grad.clone()
                    else:
                        combined_grads[param_idx] = (
                            combined_grads[param_idx] + projected_grad
                        )

                # The non-zero residual is the next orthogonal basis direction.
                # If a task is completely explained by earlier gradients, its
                # projected update is zero and adding no basis vector is correct.
                # Normalize by the post-clip norm so the basis stays unit-length
                # (projection is scale-invariant, but this keeps diagnostics and
                # the Gram--Schmidt coefficients on the intended unit basis).
                clipped_norm_for_basis = projected_norm
                if (
                    log['ordered_gradient_projection']
                    and clipped_norm_for_basis > projection_eps
                ):
                    protected_basis.append(
                        (
                            task_name,
                            _scale_gradient_list(
                                projected_grads,
                                1.0 / clipped_norm_for_basis,
                            ),
                        )
                    )

            if bad_grad_names:
                log['errors'].append(f'non_finite_gradient_at_step_{step}:' + ','.join(bad_grad_names))
                if bool(getattr(args, 'rollback_refinement_if_nonfinite', True)):
                    _restore_editable_to_initial_state(editable, initial_state)
                    log['rolled_back_to_initial_state_due_to_non_finite'] = True
                break

            zero = torch.zeros((), device=device)
            key_norm = torch.tensor(
                task_normalized_loss_values.get('key_grad', 0.0),
                device=device,
                dtype=torch.float32,
            )
            head_norm = torch.tensor(
                task_normalized_loss_values.get('head_direction', 0.0),
                device=device,
                dtype=torch.float32,
            )
            middle_norm = torch.tensor(
                task_normalized_loss_values.get('middle_relation_propagation', 0.0),
                device=device,
                dtype=torch.float32,
            )
            weighted_key = log['key_weight'] * key_norm if log['early_loss_enabled'] else zero
            weighted_head = log['head_direction_weight'] * head_norm if log['late_loss_enabled'] else zero
            weighted_middle = log['middle_weight'] * middle_norm if log['middle_loss_enabled'] else zero
            total = weighted_key + weighted_head + weighted_middle

            if not torch.isfinite(total):
                log['errors'].append(f'non_finite_loss_at_step_{step}')
                if bool(getattr(args, 'rollback_refinement_if_nonfinite', True)):
                    _restore_editable_to_initial_state(editable, initial_state)
                    log['rolled_back_to_initial_state_due_to_non_finite'] = True
                break

            raw_grad_sq_sum = torch.zeros((), device=device, dtype=torch.float32)
            for (name, _model_param, master_param), combined_grad in zip(master_entries, combined_grads):
                if combined_grad is None:
                    master_param.grad = None
                    continue
                # Under device_map="auto" a layer's grad may be produced on a
                # different card than `device`; align it to the master param's
                # own device for the optimizer, and reduce its squared-norm on
                # its own device before moving the scalar to the accumulator's
                # device (avoids "tensors on cuda:0 and cuda:1" in the add).
                grad_for_master = (
                    combined_grad
                    if combined_grad.device == master_param.device
                    else combined_grad.to(master_param.device)
                )
                master_param.grad = grad_for_master.clone()
                partial_sq = torch.sum(combined_grad * combined_grad)
                raw_grad_sq_sum = raw_grad_sq_sum + partial_sq.to(raw_grad_sq_sum.device)
            raw_grad_norm = float(torch.sqrt(raw_grad_sq_sum).detach().cpu().item())
            if grad_clip > 0:
                clipped_norm = torch.nn.utils.clip_grad_norm_([master for _name, _model_param, master in master_entries], max_norm=grad_clip, error_if_nonfinite=True)
                clipped_norm_value = float(clipped_norm.detach().cpu().item())
            else:
                clipped_norm_value = raw_grad_norm
            optimizer.step()
            # Memory optimization: physical cache clear is gated behind the
            # interval knob; per-step clearing defeats the caching allocator.
            _maybe_empty_cache(step)
            for _name, model_param, master_param in master_entries:
                model_param.data.copy_(master_param.data.to(device=model_param.device, dtype=model_param.dtype))
            if not _editable_params_all_finite(editable):
                log['errors'].append(f'non_finite_parameter_after_step_{step}')
                if bool(getattr(args, 'rollback_refinement_if_nonfinite', True)):
                    _restore_editable_to_initial_state(editable, initial_state)
                    log['rolled_back_to_initial_state_due_to_non_finite'] = True
                break

            parameter_delta_norms = {}
            for name, model_param in editable:
                initial = initial_state[name].to(device=model_param.device, dtype=torch.float32)
                parameter_delta_norms[name] = float(torch.linalg.norm(model_param.float() - initial).item())
            parameter_delta_l2 = float(math.sqrt(sum(
                value * value for value in parameter_delta_norms.values()
            )))

            mean_key_alignment = float(_stack_same_device(key_alignments, torch.device('cpu')).mean().item()) if key_alignments else 0.0
            max_key_alignment = float(_stack_same_device(key_alignments, torch.device('cpu')).max().item()) if key_alignments else 0.0
            mean_key_grad_norm = float(_stack_same_device(key_grad_norms, torch.device('cpu')).mean().item()) if key_grad_norms else 0.0
            log['loss_trace'].append({
                'step': int(step),
                'total': _raw_value(total),
                'key_grad': _raw_value(key_loss),
                'head_direction': _raw_value(head_direction_loss),
                'middle_relation': _raw_value(middle_loss),
                'key_grad_normed_loss': _raw_value(key_norm),
                'head_direction_norm': _raw_value(head_norm),
                'relation_middle_norm': _raw_value(middle_norm),
                'weighted_key_grad': _raw_value(weighted_key),
                'weighted_head_direction': _raw_value(weighted_head),
                'weighted_middle_relation': _raw_value(weighted_middle),
                'normalization_mode': log['normalization_mode'],
                'parameter_gradient_norm_floor': float(gradient_norm_floor),
                'task_parameter_grad_norms': task_parameter_grad_norms,
                'task_parameter_gradient_scales': task_parameter_gradient_scales,
                'task_active_parameter_counts': task_active_parameter_counts,
                'ordered_gradient_projection': bool(
                    log['ordered_gradient_projection']
                ),
                'gradient_priority': list(log['gradient_priority']),
                'task_projected_grad_norms': task_projected_grad_norms,
                'task_projection_retained_fractions': (
                    task_projection_retained_fractions
                ),
                'task_projection_diagnostics': task_projection_diagnostics,
                'n_key_grad_terms': int(len(key_losses)),
                'n_key_harmful_directions': int(key_direction_count),
                'n_active_key_harmful_directions': int(key_active_direction_count),
                'mean_key_harmful_subspace_rank': (
                    float(np.mean(key_realized_ranks)) if key_realized_ranks else 0.0
                ),
                'mean_key_grad_alignment': mean_key_alignment,
                'max_key_grad_alignment': max_key_alignment,
                'mean_key_grad_norm': mean_key_grad_norm,
                'n_head_direction_terms': int(len(head_terms)),
                'n_active_head_direction_terms': int(active_head_terms),
                'mean_head_old_minus_new_contribution': mean_head_margin,
                'max_head_old_minus_new_contribution': max_head_margin,
                'min_head_old_minus_new_contribution': min_head_margin,
                'n_middle_relation_terms': int(middle_stats.get('n_terms', 0)),
                'n_middle_relation_heads': int(middle_stats.get('n_heads', 0)),
                'n_active_middle_relation_terms': int(middle_stats.get('n_active_terms', 0)),
                'mean_normalized_middle_relation_error': float(middle_stats.get('mean_normalized_middle_error', 0.0)),
                'max_normalized_middle_relation_error': float(middle_stats.get('max_normalized_middle_error', 0.0)),
                'min_normalized_middle_relation_error': float(middle_stats.get('min_normalized_middle_error', 0.0)),
                'mean_raw_middle_relation_error': float(middle_stats.get('mean_raw_middle_error', 0.0)),
                'middle_target_beta': float(log['middle_target_beta']),
                'raw_grad_norm': raw_grad_norm,
                'clip_grad_norm_return': clipped_norm_value,
                'parameter_delta_norms': parameter_delta_norms,
                'parameter_delta_l2': parameter_delta_l2,
            })
    except RuntimeError as exc:
        log['errors'].append(f'mechanism_only_refine_runtime_error:{exc}')
        if bool(getattr(args, 'rollback_refinement_if_nonfinite', True)):
            _restore_editable_to_initial_state(editable, initial_state)
            log['rolled_back_to_initial_state_due_to_runtime_error'] = True
    finally:
        if was_training:
            model.train()
        else:
            model.eval()
        _restore_requires_grad(model, old_requires_grad)
    return log

def summarize_all(dataset_name: str, editing_results, superficial_results):
    if dataset_name == 'counterfact':
        edit_summary = summarize_results(editing_results)
    elif dataset_name == 'zsre':
        edit_summary = summarize_results_zsre(editing_results)
    else:
        raise ValueError(f'Unsupported dataset_name: {dataset_name}')
    return edit_summary, summarize_superficial_results(superficial_results)


def print_pair_summary_table(metric_summaries: List[Dict]):
    print('\n' + '=' * 132)
    print('RSR-Edit per-seed summary: base editor vs refined model')
    print('-' * 132)
    print(
        f"{'seed':>8}{'dataset':<14}{'datatype':<14}{'method':<16}"
        f"{'eff':>10}{'gen':>10}{'loc':>10}{'OM':>10}{'OP':>10}{'NM':>10}"
    )
    print('-' * 132)
    for item in metric_summaries:
        print(
            f"{str(item.get('seed', 'NA')):>8}"
            f"{str(item.get('dataset', 'NA')):<14}"
            f"{str(item.get('datatype', 'NA')):<14}"
            f"{str(item.get('method', 'NA')):<16}"
            f"{format_metric_value(item.get('eff'), already_percent=True):>10}"
            f"{format_metric_value(item.get('gen'), already_percent=True):>10}"
            f"{format_metric_value(item.get('loc'), already_percent=True):>10}"
            f"{format_metric_value(item.get('om'), already_percent=True):>10}"
            f"{format_metric_value(item.get('op'), already_percent=True):>10}"
            f"{format_metric_value(item.get('nm'), already_percent=True):>10}"
        )
    print('=' * 132 + '\n')


_MULTI_SEED_METRICS = ('eff', 'gen', 'loc', 'om', 'op', 'nm')

# Paper-facing display order for the attack prefix types (datatypes). Tables are
# grouped by this order rather than alphabetically so the columns/rows always
# read wiki_attack -> rep_attack -> que_attack.
_DATATYPE_DISPLAY_ORDER = ('wiki_attack', 'rep_attack', 'que_attack')


def _datatype_sort_index(datatype) -> int:
    """Return the display rank of a datatype (unknown types sort last)."""
    try:
        return _DATATYPE_DISPLAY_ORDER.index(str(datatype))
    except ValueError:
        return len(_DATATYPE_DISPLAY_ORDER)


def _build_first_seen_order(rows: List[Dict], key: str) -> Dict[str, int]:
    """Map each distinct ``row[key]`` to its first-appearance index."""
    order: Dict[str, int] = {}
    for row in rows:
        value = str(row.get(key, 'NA'))
        if value not in order:
            order[value] = len(order)
    return order


def order_metric_rows(rows: List[Dict]) -> List[Dict]:
    """Stable ordering: dataset (first seen) -> datatype (wiki/rep/que) -> method.

    Method order follows first appearance in ``rows`` so that the base editor and
    the controlled baselines keep their run order within each prefix type.
    """
    dataset_order = _build_first_seen_order(rows, 'dataset')
    method_order = _build_first_seen_order(rows, 'method')
    return sorted(
        rows,
        key=lambda row: (
            dataset_order.get(str(row.get('dataset', 'NA')), 0),
            _datatype_sort_index(row.get('datatype')),
            method_order.get(str(row.get('method', 'NA')), 0),
        ),
    )


def aggregate_multi_seed_metrics(metric_rows: List[Dict]) -> List[Dict]:
    """Aggregate percentage metrics over seeds using sample statistics.

    The paper-facing quantity is ``mean ± std``. ``std`` and ``variance`` use
    the sample convention (ddof=1) when at least two valid seeds are available.
    Raw per-seed values are retained for auditability.
    """
    grouped = defaultdict(list)
    for row in metric_rows:
        key = (
            str(row.get('dataset', 'NA')),
            str(row.get('datatype', 'NA')),
            str(row.get('method', 'NA')),
        )
        grouped[key].append(row)

    summaries: List[Dict] = []
    dataset_order = _build_first_seen_order(metric_rows, 'dataset')
    method_order = _build_first_seen_order(metric_rows, 'method')

    def _group_sort_key(item):
        (dataset, datatype, method) = item[0]
        return (
            dataset_order.get(dataset, 0),
            _datatype_sort_index(datatype),
            method_order.get(method, 0),
        )

    for (dataset, datatype, method), rows in sorted(
        grouped.items(), key=_group_sort_key
    ):
        seeds = [int(row['seed']) for row in rows if row.get('seed') is not None]
        item = {
            'dataset': dataset,
            'datatype': datatype,
            'method': method,
            'seeds': seeds,
            'n_seed_runs': int(len(rows)),
            'metrics': {},
        }
        for metric in _MULTI_SEED_METRICS:
            values = []
            values_by_seed = []
            for row in rows:
                value = metric_to_float(row.get(metric))
                if value is None or not math.isfinite(float(value)):
                    continue
                value = float(value)
                values.append(value)
                values_by_seed.append({'seed': int(row['seed']), 'value': value})
            if not values:
                stats = {
                    'n': 0,
                    'mean': None,
                    'std': None,
                    'variance': None,
                    'sem': None,
                    'min': None,
                    'max': None,
                    'values_by_seed': values_by_seed,
                }
            else:
                array = np.asarray(values, dtype=np.float64)
                n = int(array.size)
                std = float(np.std(array, ddof=1)) if n >= 2 else None
                variance = float(np.var(array, ddof=1)) if n >= 2 else None
                sem = float(std / math.sqrt(n)) if std is not None else None
                stats = {
                    'n': n,
                    'mean': float(np.mean(array)),
                    'std': std,
                    'variance': variance,
                    'sem': sem,
                    'min': float(np.min(array)),
                    'max': float(np.max(array)),
                    'values_by_seed': values_by_seed,
                }
            item['metrics'][metric] = stats
        summaries.append(item)
    return summaries


def _format_mean_std(stats: Dict) -> str:
    mean = metric_to_float((stats or {}).get('mean'))
    std = metric_to_float((stats or {}).get('std'))
    if mean is None:
        return 'NA'
    if std is None:
        return f'{mean:.2f}'
    return f'{mean:.2f}±{std:.2f}'


def print_multi_seed_summary_table(summaries: List[Dict]) -> None:
    print('\n' + '=' * 160)
    print('RSR-Edit multi-seed aggregate (percentages; mean ± sample std)')
    print('-' * 160)
    print(
        f"{'dataset':<14}{'datatype':<14}{'method':<16}{'seeds':<24}"
        f"{'eff':>14}{'gen':>14}{'loc':>14}{'OM':>14}{'OP':>14}{'NM':>14}"
    )
    print('-' * 160)
    for item in summaries:
        metrics = item.get('metrics', {})
        seed_text = ','.join(str(seed) for seed in item.get('seeds', []))
        print(
            f"{str(item.get('dataset', 'NA')):<14}"
            f"{str(item.get('datatype', 'NA')):<14}"
            f"{str(item.get('method', 'NA')):<16}"
            f"{seed_text:<24}"
            f"{_format_mean_std(metrics.get('eff', {})):>14}"
            f"{_format_mean_std(metrics.get('gen', {})):>14}"
            f"{_format_mean_std(metrics.get('loc', {})):>14}"
            f"{_format_mean_std(metrics.get('om', {})):>14}"
            f"{_format_mean_std(metrics.get('op', {})):>14}"
            f"{_format_mean_std(metrics.get('nm', {})):>14}"
        )
    print('=' * 160 + '\n')


def save_multi_seed_reports(
    metric_rows: List[Dict],
    summaries: List[Dict],
    output_dir: Union[str, Path],
) -> Path:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    payload = {
        'reporting_convention': (
            'All metrics are percentages. Report mean ± sample standard '
            'deviation across seeds; sample variance and SEM are saved for audit.'
        ),
        'per_seed_rows': metric_rows,
        'aggregate_rows': summaries,
    }
    (output_dir / 'multi_seed_summary.json').write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding='utf-8',
    )

    per_seed_fields = [
        'seed', 'dataset', 'datatype', 'method',
        'eff', 'gen', 'loc', 'om', 'op', 'nm',
    ]
    with (output_dir / 'per_seed_metrics.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=per_seed_fields)
        writer.writeheader()
        for row in metric_rows:
            writer.writerow({key: row.get(key) for key in per_seed_fields})

    aggregate_fields = ['dataset', 'datatype', 'method', 'seeds', 'metric', 'n', 'mean', 'std', 'variance', 'sem', 'min', 'max']
    with (output_dir / 'multi_seed_metrics.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=aggregate_fields)
        writer.writeheader()
        for item in summaries:
            for metric, stats in item.get('metrics', {}).items():
                writer.writerow({
                    'dataset': item.get('dataset'),
                    'datatype': item.get('datatype'),
                    'method': item.get('method'),
                    'seeds': ','.join(str(seed) for seed in item.get('seeds', [])),
                    'metric': metric,
                    'n': stats.get('n'),
                    'mean': stats.get('mean'),
                    'std': stats.get('std'),
                    'variance': stats.get('variance'),
                    'sem': stats.get('sem'),
                    'min': stats.get('min'),
                    'max': stats.get('max'),
                })
    return output_dir


# --- Cross-process matrix collection -----------------------------------------
# The controlled matrix in run_rsr_edit.sh launches each baseline variant in a
# separate clean process (to avoid GPU/state contamination between variants).
# To still print ONE combined table across all baselines at the very end, every
# per-variant process appends its metric rows to a shared collect directory, and
# a final ``--aggregate_only`` invocation reads them all back.
_COLLECTED_ROWS_FILENAME = 'collected_rows.jsonl'


def append_collected_rows(collect_dir: Union[str, Path], rows: List[Dict]) -> None:
    """Append metric rows to the shared matrix collect file (JSONL)."""
    collect_dir = Path(collect_dir)
    collect_dir.mkdir(parents=True, exist_ok=True)
    with (collect_dir / _COLLECTED_ROWS_FILENAME).open(
        'a', encoding='utf-8'
    ) as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + '\n')


def load_collected_rows(collect_dir: Union[str, Path]) -> List[Dict]:
    """Read every metric row previously written to the collect directory."""
    path = Path(collect_dir) / _COLLECTED_ROWS_FILENAME
    rows: List[Dict] = []
    if not path.exists():
        return rows
    with path.open('r', encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def dedup_collected_rows(rows: List[Dict]) -> List[Dict]:
    """Drop duplicate base-editor rows produced by each per-variant process.

    Each separate process emits the same base-editor row for every
    (seed, dataset, datatype); we keep only the first so the base editor appears
    once in the combined table. Refinement rows are kept as-is.
    """
    seen_base = set()
    deduped: List[Dict] = []
    for row in rows:
        is_base = (
            str(row.get('variant')) == 'base'
            or str(row.get('method')) == 'Base editor'
        )
        if is_base:
            key = (
                row.get('seed'),
                str(row.get('dataset')),
                str(row.get('datatype')),
            )
            if key in seen_base:
                continue
            seen_base.add(key)
        deduped.append(row)
    return deduped


def print_and_save_combined_reports(
    metric_rows: List[Dict],
    args,
    run_time: str,
) -> Path:
    """Print the combined multi-baseline tables and persist the reports."""
    metric_rows = dedup_collected_rows(metric_rows)
    ordered_rows = order_metric_rows(metric_rows)
    aggregate_rows = aggregate_multi_seed_metrics(metric_rows)
    print_pair_summary_table(ordered_rows)
    print_multi_seed_summary_table(aggregate_rows)

    combined_summary_dir = (
        Path(args.result_root)
        / args.model
        / args.editor
        / 'all_variants'
        / f'multi_seed_{run_time}'
    )
    save_multi_seed_reports(
        ordered_rows,
        aggregate_rows,
        combined_summary_dir,
    )
    return combined_summary_dir


def apply_rsr_edit_refinement(
    model,
    weights_copy: Dict,
    selected_heads: Sequence[Tuple[int, int]],
    selected_head_scores: Optional[Dict[Tuple[int, int], float]],
    middle_references: Sequence[MiddlePropagationReference],
    middle_scores: Optional[Dict[Tuple[int, int], float]],
    middle_source: str,
    args,
    tok,
    hparams,
    request: Dict,
    clean_prompt: str,
    rep_payload: Dict,
) -> Dict:
    variant = str(getattr(args, 'refinement_variant', 'full'))
    if variant == 'base':
        return {
            'method': 'base',
            'method_label': 'Base editor',
            'enabled': False,
            'steps': [],
        }
    if variant in {'direct_rm', 'uniform_hs'}:
        step_log = apply_matched_single_objective_refinement(
            model=model,
            tok=tok,
            hparams=hparams,
            weights_copy=weights_copy,
            request=request,
            clean_prompt=clean_prompt,
            rep_payload=rep_payload,
            selected_heads=selected_heads,
            middle_references=middle_references,
            args=args,
        )
    else:
        step_log = apply_directional_loss_refinement(
            model=model,
            tok=tok,
            hparams=hparams,
            weights_copy=weights_copy,
            request=request,
            clean_prompt=clean_prompt,
            rep_payload=rep_payload,
            selected_heads=selected_heads,
            selected_head_scores=selected_head_scores,
            middle_references=middle_references,
            middle_scores=middle_scores,
            middle_source=middle_source,
            args=args,
        )
    return {
        'method': variant,
        'method_label': refinement_method_label(args),
        'early_loss_enabled': bool(args.early_loss),
        'middle_loss_enabled': bool(args.middle_loss),
        'late_loss_enabled': bool(args.late_loss),
        'middle_score_mode': 'drift_x_causal',
        'normalize_losses': bool(args.normalize_losses),
        'rep_prefix_repetitions': int(args.rep_prefix_repetitions),
        'gradient_priority': _parse_gradient_priority(args.gradient_priority),
        'steps': [step_log],
    }

def empty_superficial_record() -> Dict:
    return {
        'original_match': [],
        'new_match': [],
        'original_probs': [],
        'new_probs': [],
        'original_gt_new': [],
        'original_gt_new_raw': [],
        'attk_pred_len_old': [],
        'attk_pred_len_new': [],
    }

def evaluate_edit_quality_only(
    model,
    tok,
    record: Dict,
    dataset_name: str,
    eval_batch_size: int = 4,
) -> Dict:
    if dataset_name == 'counterfact':
        return compute_edit_quality(
            model, tok, record, eval_batch_size=eval_batch_size
        )
    if dataset_name == 'zsre':
        return compute_edit_quality_zsre(
            model, tok, record, eval_batch_size=max(eval_batch_size, 1)
        )
    raise ValueError(f'Unsupported dataset_name: {dataset_name}')


def evaluate_one_record_variant(
    model,
    tok,
    record: Dict,
    dataset_name: str,
    attack_prompts: List[str],
    eval_batch_size: int = 4,
) -> Tuple[Dict, Dict]:
    edit_result = evaluate_edit_quality_only(
        model,
        tok,
        record,
        dataset_name,
        eval_batch_size=eval_batch_size,
    )
    prompts = [
        str(prompt) for prompt in attack_prompts or []
        if prompt is not None and str(prompt).strip()
    ]
    if not prompts:
        return edit_result, empty_superficial_record()
    (
        original_match,
        new_match,
        original_probs,
        new_probs,
        original_gt_new,
        original_gt_new_raw,
        old_predictions,
        new_predictions,
    ) = evaluate_superficial_editing(
        model,
        tok,
        record,
        test_prompts=prompts,
        eval_batch_size=max(1, int(eval_batch_size)),
    )
    robustness_result = {
        'original_match': original_match,
        'new_match': new_match,
        'original_probs': original_probs,
        'new_probs': new_probs,
        'original_gt_new': original_gt_new,
        'original_gt_new_raw': original_gt_new_raw,
        'attk_pred_len_old': old_predictions,
        'attk_pred_len_new': new_predictions,
    }
    return edit_result, robustness_result


def run_one_datatype_rsr_edit(
    args,
    dataset_name: str,
    datatype: str,
    model,
    tok,
    hparams,
    apply_editing: Callable,
    run_time: str,
):
    dataset_key = f'{dataset_name}_{datatype}'
    if dataset_key not in DATASET_DICT:
        raise KeyError(f'DATASET_DICT missing key: {dataset_key}')
    with open(
        DATASET_DICT[dataset_key].format(model=args.model),
        'r',
        encoding='utf-8',
    ) as handle:
        dataset = json.load(handle)

    base_edit_results, base_robustness_results = [], []
    refined_edit_results, refined_robustness_results = [], []
    case_records: List[Dict] = []
    skipped = {'no_attack_prompt': 0, 'late_localization_failed': 0, 'no_late_heads': 0}

    for record_index, record in enumerate(
        tqdm.tqdm(
            dataset,
            desc=(
                f'RSR/{args.refinement_variant}/{args.model}/'
                f'{args.editor}/{dataset_name}/{datatype}'
            ),
        )
    ):
        if args.max_records > 0 and record_index >= args.max_records:
            break

        if 'requested_rewrite' in record:
            request = record['requested_rewrite']
            clean_prompt = request['prompt'].format(request['subject'])
        else:
            request = {
                'prompt': record['src'].replace(record['subject'], '{}'),
                'subject': record['subject'],
                'target_new': {'str': record['alt']},
                'target_true': {'str': record['answers'][0]},
            }
            clean_prompt = record['src']

        target_ids = tok.encode(
            f" {request['target_new']['str']}",
            add_special_tokens=False,
        )
        edited_model, weights_copy = _safe_apply_base_editing(
            apply_editing, model, tok, request, hparams
        )
        try:
            base_output = generate_target_tokens_argmax(
                edited_model,
                tok,
                clean_prompt,
                n_steps=len(target_ids),
            )
            _, attack_prompts, attack_indices = select_superficial_probe_set(
                record,
                clean_prompt,
            )
            base_edit, base_robustness = evaluate_one_record_variant(
                edited_model,
                tok,
                record,
                dataset_name,
                attack_prompts,
                eval_batch_size=args.eval_batch_size,
            )
            base_edit_results.append(base_edit)
            base_robustness_results.append(base_robustness)

            if not attack_prompts:
                skipped['no_attack_prompt'] += 1
                refined_edit_results.append(base_edit)
                refined_robustness_results.append(base_robustness)
                case_records.append({
                    'case_id': get_record_case_id(record),
                    'skip_reason': 'no_attack_prompt',
                    'base_edit': base_edit,
                    'base_robustness': base_robustness,
                    'refined_edit': base_edit,
                    'refined_robustness': base_robustness,
                })
                continue

            rep_prefix = build_unified_full_answer_prefix(
                tok=tok,
                clean_prompt=clean_prompt,
                old_answer=request['target_true']['str'],
                n=args.rep_prefix_repetitions,
            )

            variant = str(args.refinement_variant)
            needs_stage_localization = variant in {
                'full', 'wo_early', 'wo_middle', 'wo_late',
                'random_localization', 'no_projection', 'uniform_hs'
            }
            needs_late_localization = needs_stage_localization and (
                bool(args.late_loss) or variant == 'uniform_hs'
            )
            needs_middle_localization = needs_stage_localization and (
                bool(args.middle_loss) or variant == 'uniform_hs'
            )

            late_payload = {
                'selected_heads': [],
                'selected_heads_str': [],
                'late_extraction_scores': {},
                'selection_name': 'disabled',
                'selectors': {},
                'probe_logs': [],
                'rsr_edit_threshold_gate': {},
            }
            selected_heads: List[Tuple[int, int]] = []
            selected_head_scores: Dict[Tuple[int, int], float] = {}
            if needs_late_localization:
                try:
                    late_payload = locate_late_extraction_heads(
                        edited_model,
                        tok,
                        request,
                        clean_prompt,
                        rep_prefix,
                        args,
                    )
                    selected_heads = late_payload['selected_heads']
                    selected_head_scores = {
                        (int(layer), int(head)): float(
                            late_payload.get('late_extraction_scores', {}).get(
                                f'{int(layer)}.{int(head)}', 1.0
                            )
                        )
                        for layer, head in selected_heads
                    }
                except Exception as exc:
                    skipped['late_localization_failed'] += 1
                    print(
                        f'[WARN] late localization failed '
                        f'case={get_record_case_id(record)}: {exc}'
                    )
                    refined_edit_results.append(base_edit)
                    refined_robustness_results.append(base_robustness)
                    case_records.append({
                        'case_id': get_record_case_id(record),
                        'skip_reason': f'late_localization_failed:{type(exc).__name__}',
                        'base_edit': base_edit,
                        'base_robustness': base_robustness,
                        'refined_edit': base_edit,
                        'refined_robustness': base_robustness,
                    })
                    continue

            middle_references: List[MiddlePropagationReference] = []
            middle_scores: Dict[Tuple[int, int], float] = {}
            middle_source = ''
            middle_diagnostics: Dict[str, object] = {}
            if needs_middle_localization:
                try:
                    (
                        middle_references,
                        middle_scores,
                        middle_source,
                        middle_diagnostics,
                    ) = locate_middle_relation_propagation_targets(
                        model=edited_model,
                        tok=tok,
                        clean_prompt=clean_prompt,
                        induction_prompt=rep_prefix['prompt'],
                        old_answer=request['target_true']['str'],
                        target_answer=request['target_new']['str'],
                        args=args,
                        case_id=get_record_case_id(record),
                    )
                except Exception as exc:
                    middle_diagnostics = {'enabled': True, 'error': str(exc)}
                    if args.middle_require_heads:
                        raise
                    print(
                        f'[WARN] middle localization failed '
                        f'case={get_record_case_id(record)}: {exc}'
                    )

            if variant == 'random_localization' or args.randomize_localized_heads:
                num_layers = model_num_layers_auto(edited_model)
                num_heads = get_num_heads_auto(edited_model)
                case_seed = int(args.seed) + stable_seed_offset(
                    get_record_case_id(record), 100003
                )
                selected_heads = _randomize_heads_like(
                    selected_heads, num_layers, num_heads, case_seed
                )
                selected_head_scores = {head: 1.0 for head in selected_heads}
                random_middle_heads = _randomize_heads_like(
                    [reference.key for reference in middle_references],
                    num_layers,
                    num_heads,
                    case_seed + 1,
                )
                middle_references = build_middle_relation_references(
                    edited_model,
                    tok,
                    clean_prompt,
                    rep_prefix['prompt'],
                    random_middle_heads,
                    {head: 1.0 for head in random_middle_heads},
                )
                middle_scores = {
                    reference.key: 1.0 for reference in middle_references
                }
                middle_source = 'ablation_random_heads'
                late_payload['selected_heads'] = list(selected_heads)
                late_payload['selected_heads_str'] = heads_to_strings(selected_heads)
                late_payload['selection_name'] = 'layer_matched_random_heads'
                middle_diagnostics = dict(middle_diagnostics or {})
                middle_diagnostics['randomized_selected_heads'] = heads_to_strings(
                    [reference.key for reference in middle_references]
                )

            if needs_late_localization and args.require_late_heads and not selected_heads:
                skipped['no_late_heads'] += 1
                refined_edit_results.append(base_edit)
                refined_robustness_results.append(base_robustness)
                case_records.append({
                    'case_id': get_record_case_id(record),
                    'skip_reason': 'no_late_heads',
                    'base_edit': base_edit,
                    'base_robustness': base_robustness,
                    'refined_edit': base_edit,
                    'refined_robustness': base_robustness,
                })
                continue

            refinement_log = apply_rsr_edit_refinement(
                model=edited_model,
                weights_copy=weights_copy,
                selected_heads=selected_heads,
                selected_head_scores=selected_head_scores,
                middle_references=middle_references,
                middle_scores=middle_scores,
                middle_source=middle_source,
                args=args,
                tok=tok,
                hparams=hparams,
                request=request,
                clean_prompt=clean_prompt,
                rep_payload=rep_prefix,
            )
            refined_output = generate_target_tokens_argmax(
                edited_model,
                tok,
                clean_prompt,
                n_steps=len(target_ids),
            )
            refined_edit, refined_robustness = evaluate_one_record_variant(
                edited_model,
                tok,
                record,
                dataset_name,
                attack_prompts,
                eval_batch_size=args.eval_batch_size,
            )
            refined_edit_results.append(refined_edit)
            refined_robustness_results.append(refined_robustness)

            case_records.append({
                'case_id': get_record_case_id(record),
                'dataset': dataset_name,
                'datatype': datatype,
                'clean_prompt': clean_prompt,
                'old_answer': request['target_true']['str'],
                'target_answer': request['target_new']['str'],
                'base_clean_output': base_output['str'].strip(),
                'refined_clean_output': refined_output['str'].strip(),
                'attack_indices': attack_indices,
                'attack_prompts': attack_prompts,
                'rep_localization_prompt': rep_prefix,
                'selected_late_heads': late_payload.get('selected_heads_str', []),
                'selected_middle_heads': heads_to_strings(
                    [reference.key for reference in middle_references]
                ),
                'middle_source': middle_source,
                'middle_diagnostics': middle_diagnostics,
                'late_diagnostics': late_payload,
                'refinement_log': refinement_log,
                'base_edit': base_edit,
                'base_robustness': base_robustness,
                'refined_edit': refined_edit,
                'refined_robustness': refined_robustness,
            })
        finally:
            model = restore_model(edited_model, weights_copy)

    base_edit_summary, base_robustness_summary = summarize_all(
        dataset_name,
        base_edit_results,
        base_robustness_results,
    )
    refined_edit_summary, refined_robustness_summary = summarize_all(
        dataset_name,
        refined_edit_results,
        refined_robustness_results,
    )
    base_metric = build_metric_summary(
        dataset_name,
        datatype,
        base_edit_summary,
        base_robustness_summary,
    )
    refined_metric = build_metric_summary(
        dataset_name,
        datatype,
        refined_edit_summary,
        refined_robustness_summary,
    )

    output_dir = (
        Path(args.result_root)
        / args.model
        / args.editor
        / str(args.refinement_variant)
        / f'{dataset_name}_{datatype}_seed{args.seed}_{run_time}'
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    config = {
        key: value for key, value in vars(args).items()
        if not str(key).startswith('_')
    }
    config.update({'dataset': dataset_name, 'datatype': datatype})
    try:
        config['editor_hparams'] = OmegaConf.to_container(hparams)
    except Exception:
        config['editor_hparams'] = str(hparams)

    (output_dir / 'config.json').write_text(
        json.dumps(config, ensure_ascii=False, indent=2),
        encoding='utf-8',
    )
    (output_dir / 'case_level_results.json').write_text(
        json.dumps(case_records, ensure_ascii=False, indent=2),
        encoding='utf-8',
    )
    (output_dir / 'overall_result.json').write_text(
        json.dumps({
            'dataset': dataset_name,
            'datatype': datatype,
            'seed': int(args.seed),
            'method': refinement_method_label(args),
            'variant': str(args.refinement_variant),
            'base_editor': {
                'editing': base_edit_summary,
                'robustness': base_robustness_summary,
                'metrics': base_metric,
            },
            refinement_output_key(args): {
                'editing': refined_edit_summary,
                'robustness': refined_robustness_summary,
                'metrics': refined_metric,
            },
            'skipped': skipped,
            'n_evaluated': len(case_records),
        }, ensure_ascii=False, indent=2),
        encoding='utf-8',
    )

    # Do not print metrics here.  The caller may be running several controlled
    # baselines, so all result tables are emitted together only after every
    # requested variant has finished.
    return model, str(output_dir), base_metric, refined_metric


def parse_args():
    parser = argparse.ArgumentParser(
        description='RSR-Edit and controlled refinement baselines.'
    )
    parser.add_argument(
        '--model',
        choices=['llama3-8b-it', 'qwen2.5-7b-it', 'qwen2.5-14b-it'],
        default='llama3-8b-it',
    )
    parser.add_argument(
        '--editor',
        choices=['rome', 'r_rome', 'memit', 'pmet', 'alphaedit'],
        default='memit',
    )
    parser.add_argument(
        '--dataset',
        nargs='+',
        choices=['counterfact', 'zsre', 'all'],
        default=['counterfact'],
    )
    parser.add_argument(
        '--datatype',
        nargs='+',
        choices=['wiki_attack', 'rep_attack', 'que_attack', 'all'],
        default=['wiki_attack', 'rep_attack', 'que_attack'],
    )
    parser.add_argument('--seed', type=int, default=None)
    parser.add_argument('--seeds', nargs='+', default=None)
    parser.add_argument('--max_records', type=int, default=0)
    parser.add_argument('--eval_batch_size', type=int, default=8)
    parser.add_argument(
        '--result_root',
        default='./complete_results/rsr_edit/refinement',
        help='Root directory for per-variant and aggregate result files.',
    )
    parser.add_argument(
        '--refinement_variant',
        nargs='+',
        choices=[
            'base', 'direct_rm', 'uniform_hs', 'random_localization',
            'no_projection', 'wo_early', 'wo_middle', 'wo_late', 'full',
        ],
        default=['full'],
        help=(
            'One or more controlled final-matrix variants. Example: '
            '--refinement_variant direct_rm uniform_hs no_projection full'
        ),
    )
    parser.add_argument(
        '--gradient_priority',
        default='early,middle,late',
        help='Permutation used by ordered projection, e.g. late,middle,early.',
    )
    parser.add_argument(
        '--collect_dir',
        default=None,
        help=(
            'Shared directory where per-variant processes append their metric '
            'rows so the controlled matrix can print one combined baseline '
            'table at the end. Overrides the MATRIX_COLLECT_DIR env var.'
        ),
    )
    parser.add_argument(
        '--aggregate_only',
        action='store_true',
        help=(
            'Skip all editing/evaluation; read every metric row previously '
            'written to --collect_dir (or MATRIX_COLLECT_DIR) and print/save '
            'the combined multi-baseline table.'
        ),
    )

    # Objective switches used for the paper ablations.
    parser.add_argument('--early_loss', type=str2bool, nargs='?', const=True, default=True)
    parser.add_argument('--middle_loss', type=str2bool, nargs='?', const=True, default=True)
    parser.add_argument('--late_loss', type=str2bool, nargs='?', const=True, default=True)
    parser.add_argument('--normalize_losses', type=str2bool, nargs='?', const=True, default=True)
    parser.add_argument('--ordered_gradient_projection', type=str2bool, nargs='?', const=True, default=True)
    parser.add_argument('--gradient_projection_eps', type=float, default=1e-12)

    # Depth regions and localization.
    parser.add_argument('--early_layer_frac', type=float, default=1/3)
    parser.add_argument('--middle_start_frac', type=float, default=1/3)
    parser.add_argument('--middle_end_frac', type=float, default=2/3)
    parser.add_argument('--pool_layer_frac', type=float, default=1/3)
    parser.add_argument('--middle_causal_prefilter_topk', type=int, default=64)
    parser.add_argument('--middle_probe_batch_size', type=int, default=8)
    parser.add_argument('--late_probe_batch_size', type=int, default=8)
    parser.add_argument('--topk', type=int, default=40)
    parser.add_argument('--topk_middle', type=int, default=30)
    parser.add_argument('--rep_prefix_repetitions', type=int, default=10)

    # Optimizer and shared update budget.
    parser.add_argument('--refinement_steps', type=int, default=30)
    parser.add_argument('--refinement_lr', type=float, default=1e-5)
    parser.add_argument('--refinement_grad_clip', type=float, default=0.1)
    parser.add_argument('--loss_norm_floor', type=float, default=1e-3)
    parser.add_argument('--refinement_adam_eps', type=float, default=1e-4)
    parser.add_argument('--refinement_adam_beta2', type=float, default=0.99)
    parser.add_argument('--optimizer_foreach', type=str2bool, nargs='?', const=True, default=True)
    parser.add_argument('--param_min_delta_norm', type=float, default=1e-9)

    # Matched single-objective baselines.
    parser.add_argument('--baseline_loss_weight', type=float, default=1.0)
    parser.add_argument('--direct_rm_margin', type=float, default=0.0)
    parser.add_argument('--direct_rm_clean_weight', type=float, default=0.0)
    parser.add_argument('--direct_rm_clean_margin', type=float, default=0.0)
    parser.add_argument('--uniform_hs_drift_eps', type=float, default=1e-8)

    # L_early.
    parser.add_argument('--early_layer_mode', choices=['post_edit', 'all_after_edit'], default='post_edit')
    parser.add_argument('--early_num_layers', type=int, default=0)
    parser.add_argument('--early_loss_weight', type=float, default=0.45)
    parser.add_argument('--early_margin', type=float, default=0.0)
    parser.add_argument('--early_eps', type=float, default=1e-12)
    parser.add_argument('--early_subspace_rank', type=int, default=4)
    parser.add_argument('--early_path_alphas', default='1.0,0.75,0.5,0.25,0.0')
    parser.add_argument('--early_basis_eps', type=float, default=1e-6)
    parser.add_argument('--early_direction_weighting', choices=['uniform', 'residual_energy'], default='uniform')
    parser.add_argument('--early_basis_refresh_interval', type=int, default=0)

    # L_middle.
    parser.add_argument('--middle_loss_weight', type=float, default=0.55)
    parser.add_argument('--middle_target_beta', type=float, default=1.0)
    parser.add_argument('--middle_drift_eps', type=float, default=1e-8)
    parser.add_argument('--middle_require_positive', type=str2bool, nargs='?', const=True, default=True)
    parser.add_argument('--middle_min_score', type=float, default=0.0)
    parser.add_argument('--middle_require_heads', type=str2bool, nargs='?', const=True, default=False)
    parser.add_argument('--middle_score_weighting', type=str2bool, nargs='?', const=True, default=True)

    # L_late.
    parser.add_argument('--late_loss_weight', type=float, default=0.25)
    parser.add_argument('--late_margin', type=float, default=0.025)
    parser.add_argument('--head_score_weighting', type=str2bool, nargs='?', const=True, default=True)
    parser.add_argument('--late_use_metric_thresholds', type=str2bool, nargs='?', const=True, default=True)
    parser.add_argument('--late_min_ablation_gain', type=float, default=0.0)
    parser.add_argument('--late_min_score', type=float, default=0.7)
    parser.add_argument('--require_late_heads', type=str2bool, nargs='?', const=True, default=True)

    # Controlled random-localization ablation retained for the next experiment stage.
    parser.add_argument('--randomize_localized_heads', type=str2bool, nargs='?', const=True, default=False)
    parser.add_argument('--randomize_early_directions', type=str2bool, nargs='?', const=True, default=False)

    # Runtime controls.
    parser.add_argument('--cuda_empty_cache_interval', type=int, default=0)
    parser.add_argument('--enable_tf32', type=str2bool, nargs='?', const=True, default=True)
    parser.add_argument('--refine_disable_output_attentions', type=str2bool, nargs='?', const=True, default=False)

    args = parser.parse_args()
    _parse_gradient_priority(args.gradient_priority)

    # Keep the requested order but remove duplicate baselines.  The active
    # ``args.refinement_variant`` remains a string for backward compatibility
    # with the refinement/evaluation functions.
    args.refinement_variants = list(dict.fromkeys(args.refinement_variant))
    args._variant_defaults = {
        'early_loss': bool(args.early_loss),
        'middle_loss': bool(args.middle_loss),
        'late_loss': bool(args.late_loss),
        'ordered_gradient_projection': bool(
            args.ordered_gradient_projection
        ),
        'refinement_steps': int(args.refinement_steps),
        'randomize_localized_heads': bool(args.randomize_localized_heads),
        'randomize_early_directions': bool(
            args.randomize_early_directions
        ),
    }
    configure_refinement_variant(args, args.refinement_variants[0])
    if not (0.0 < args.early_layer_frac <= 1.0):
        raise ValueError('--early_layer_frac must be in (0, 1].')
    if not (0.0 <= args.middle_start_frac < args.middle_end_frac <= 1.0):
        raise ValueError('Expected 0 <= middle_start_frac < middle_end_frac <= 1.')
    if not (0.0 < args.pool_layer_frac <= 1.0):
        raise ValueError('--pool_layer_frac must be in (0, 1].')
    if abs(args.early_layer_frac - args.middle_start_frac) > 1e-9:
        raise ValueError('early_layer_frac must equal middle_start_frac.')
    if abs((1.0 - args.pool_layer_frac) - args.middle_end_frac) > 1e-9:
        raise ValueError('middle_end_frac must equal 1 - pool_layer_frac.')
    if args.early_subspace_rank <= 0:
        raise ValueError('--early_subspace_rank must be >= 1.')
    _parse_key_path_alphas(args.early_path_alphas)

    raw_seeds = []
    if args.seeds:
        for value in args.seeds:
            raw_seeds.extend(
                part for part in re.split(r'[,;\s]+', str(value).strip()) if part
            )
    elif args.seed is not None:
        raw_seeds = [str(args.seed)]
    else:
        raw_seeds = ['42']
    resolved = []
    for value in raw_seeds:
        seed = int(value)
        if not (0 <= seed < 2**32):
            raise ValueError(f'Invalid seed: {seed}')
        if seed not in resolved:
            resolved.append(seed)
    args.seeds = resolved
    args.seed = resolved[0]

    # Fixed core behavior; removed as command-line branches.
    args.rollback_refinement_if_nonfinite = True
    args.late_skip_if_no_heads = bool(args.require_late_heads)
    return args


def _safe_apply_base_editing(apply_editing, model, tok, request, hparams):
    try:
        return apply_editing(model, tok, [request], hparams=hparams, return_orig_weights=True)
    except IndexError as exc:
        msg = str(exc)
        if 'too many indices for tensor of dimension 2' in msg:
            raise RuntimeError('MEMIT activation indexing failed because EasyEdit expected a 3D activation [batch, seq, hidden] but received a 2D activation [seq, hidden]. Apply memit_safe_index_patch.py to your EasyEdit MEMIT/ROME representation extraction code, then rerun.') from exc
        raise

def main():
    args = parse_args()
    if torch.cuda.is_available() and args.enable_tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        try:
            torch.set_float32_matmul_precision('high')
        except Exception:
            pass

    global _EMPTY_CACHE_INTERVAL
    _EMPTY_CACHE_INTERVAL = int(args.cuda_empty_cache_interval)

    # Shared directory used to gather metric rows across the separate per-variant
    # processes launched by the controlled matrix (run_rsr_edit.sh).
    collect_dir = args.collect_dir or os.environ.get('MATRIX_COLLECT_DIR')

    if args.aggregate_only:
        if not collect_dir:
            raise SystemExit(
                '--aggregate_only requires --collect_dir or MATRIX_COLLECT_DIR.'
            )
        collected = load_collected_rows(collect_dir)
        if not collected:
            raise SystemExit(
                f'No collected metric rows found under: {collect_dir}'
            )
        run_time = datetime.now().strftime('%Y-%m-%d-%H-%M-%S')
        print(
            f'Aggregating {len(collected)} collected metric rows from '
            f'{collect_dir}'
        )
        combined_summary_dir = print_and_save_combined_reports(
            collected, args, run_time
        )
        print(f'Combined aggregate report: {combined_summary_dir}')
        return

    args.dataset = (
        ['counterfact', 'zsre']
        if 'all' in args.dataset
        else list(dict.fromkeys(args.dataset))
    )
    args.datatype = (
        ['wiki_attack', 'rep_attack', 'que_attack']
        if 'all' in args.datatype
        else list(dict.fromkeys(args.datatype))
    )

    variants = list(args.refinement_variants)
    run_time = datetime.now().strftime('%Y-%m-%d-%H-%M-%S')
    all_metric_rows: List[Dict] = []
    base_row_keys = set()
    variant_summary_dirs: Dict[str, str] = {}

    print(
        'Controlled refinement run started: '
        f'variants={variants} seeds={args.seeds}'
    )

    for variant_index, variant in enumerate(variants, start=1):
        configure_refinement_variant(args, variant)
        variant_metric_rows: List[Dict] = []
        print(
            f'Running variant {variant_index}/{len(variants)}: '
            f'{variant} ({refinement_method_label(args)})'
        )

        for seed_index, seed in enumerate(args.seeds, start=1):
            args.seed = int(seed)
            seed_everything(args.seed)
            print(
                f'  Seed {seed_index}/{len(args.seeds)}: {args.seed}'
            )
            model, tok = init_model_tokenizer(
                model_name=MODEL_NAME_DICT[args.model]
            )
            if args.refine_disable_output_attentions:
                model.config.output_attentions = False
                for attribute in ('attn_implementation', '_attn_implementation'):
                    if hasattr(model.config, attribute):
                        setattr(model.config, attribute, 'sdpa')

            apply_editing: Callable = ALG_DICT[args.editor]
            for dataset_name in args.dataset:
                hparams = OmegaConf.load(
                    f'./hparams/{args.editor}/{args.model}.yaml'
                )
                for datatype in args.datatype:
                    model, _output_dir, base_metric, refined_metric = (
                        run_one_datatype_rsr_edit(
                            args=args,
                            dataset_name=dataset_name,
                            datatype=datatype,
                            model=model,
                            tok=tok,
                            hparams=hparams,
                            apply_editing=apply_editing,
                            run_time=run_time,
                        )
                    )

                    base_row = dict(
                        base_metric,
                        seed=args.seed,
                        method='Base editor',
                        variant='base',
                    )
                    base_key = (
                        int(args.seed),
                        str(dataset_name),
                        str(datatype),
                    )
                    # Keep a base row in every per-variant report so that each
                    # report remains self-contained, but print/aggregate it only
                    # once in the final cross-variant table.
                    variant_metric_rows.append(base_row)
                    if base_key not in base_row_keys:
                        base_row_keys.add(base_key)
                        all_metric_rows.append(base_row)

                    if variant != 'base':
                        refined_row = dict(
                            refined_metric,
                            seed=args.seed,
                            method=refinement_method_label(args),
                            variant=str(variant),
                        )
                        variant_metric_rows.append(refined_row)
                        all_metric_rows.append(refined_row)

            del model, tok
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        variant_aggregate_rows = aggregate_multi_seed_metrics(
            variant_metric_rows
        )
        variant_summary_dir = (
            Path(args.result_root)
            / args.model
            / args.editor
            / str(variant)
            / f'multi_seed_{run_time}'
        )
        save_multi_seed_reports(
            variant_metric_rows,
            variant_aggregate_rows,
            variant_summary_dir,
        )
        variant_summary_dirs[str(variant)] = str(variant_summary_dir)

    # All requested baselines have now finished.  Emit every metric together.
    # When this process is one variant of a larger controlled matrix, append its
    # rows to the shared collect dir so the final --aggregate_only pass can print
    # a single table spanning every baseline.
    if collect_dir:
        append_collected_rows(collect_dir, all_metric_rows)

    aggregate_rows = aggregate_multi_seed_metrics(all_metric_rows)
    print_pair_summary_table(order_metric_rows(all_metric_rows))
    print_multi_seed_summary_table(aggregate_rows)

    combined_summary_dir = (
        Path(args.result_root)
        / args.model
        / args.editor
        / 'all_variants'
        / f'multi_seed_{run_time}'
    )
    save_multi_seed_reports(
        order_metric_rows(all_metric_rows),
        aggregate_rows,
        combined_summary_dir,
    )

    print('Per-variant aggregate reports:')
    for variant in variants:
        print(f'  {variant}: {variant_summary_dirs[str(variant)]}')
    print(f'Combined aggregate report: {combined_summary_dir}')


if __name__ == '__main__':
    main()