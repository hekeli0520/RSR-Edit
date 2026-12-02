# import json
# import math
# import os
# from typing import Literal, Tuple, List, Dict, Union

# import torch
# import numpy as np
# from transformers import AutoModelForCausalLM, AutoTokenizer

# from baselines.util import nethook


# def init_model_tokenizer(
#     model_name: str,
#     tok_pad_side: Literal["left", "right"] = "right",
#     add_bos_token: bool = False,
# ) -> Tuple[AutoModelForCausalLM, AutoTokenizer]:
#     # Customization for OpenPAI platform.
#     if not os.path.exists(model_name):
#         model_name = model_name.replace("publiccache", "usercache")
#     print(f"Loading model: {model_name}")
#     # 🔥 核心修复：显式指定为 float16 并确保加载到 GPU，避免 Meta Tensor 错误
#     model = AutoModelForCausalLM.from_pretrained(
#         model_name, 
#         device_map="auto",
#         torch_dtype=torch.float16,
#         low_cpu_mem_usage=True
#     )
#     model.eval()
#     tok = AutoTokenizer.from_pretrained(model_name)
#     tok.padding_side = tok_pad_side
#     tok.add_bos_token = add_bos_token
#     tok.pad_token = tok.eos_token
#     return model, tok


# def restore_model(model: AutoModelForCausalLM, weights_copy: Dict):
#     with torch.no_grad():
#         for k, v in weights_copy.items():
#             w = nethook.get_parameter(model, k)
#             w[...] = v.to(w.device)
#     print("Model restored.")
#     return model


# def get_main_heads(path: str, editor: str):
#     """Reads main_layers and main_heads in the specified file path.

#     Returns:
#         Tuple[main_layers, main_heads]
#     """
#     with open(path, 'r', encoding='utf-8') as f:
#         data = json.load(f)
#     main_layers = data[editor]["main_layers"]
#     main_heads = data[editor]["main_heads"]
#     main_layers: List[int] = [int(x) for x in main_layers]
#     main_heads = {
#         int(k): [int(x) for x in v]
#         for k, v in main_heads.items()
#     }
#     return main_layers, main_heads


# # def generate_target_tokens_argmax(
# #     model: AutoModelForCausalLM, tok: AutoTokenizer, prefix: str, n_steps: int = 1
# # ):
# #     generated_tokens = {
# #         "id": [],
# #         "str": "",
# #     }
# #     for i in range(n_steps):
# #         input_toks = tok(prefix, return_tensors="pt").to("cuda")
# #         with torch.no_grad():
# #             logits = model(**input_toks).logits
# #         probs = torch.softmax(logits[:, -1, :], dim=-1)
# #         next_id = probs.argmax(dim=-1).item()
# #         next_str = tok.decode(next_id)
# #         prefix += next_str
# #         generated_tokens["id"].append(next_id)
# #         generated_tokens["str"] += next_str
# #     return generated_tokens
# def generate_target_tokens_argmax(
#     model: AutoModelForCausalLM, tok: AutoTokenizer, prefix: str, n_steps: int = 1
# ):
#     generated_tokens = {
#         "id": [],
#         "str": "",
#     }
#     for _ in range(n_steps):
#         input_toks = tok(prefix, return_tensors="pt", add_special_tokens=False).to(
#             next(model.parameters()).device
#         )
#         with torch.no_grad():
#             logits = model(**input_toks).logits
#         probs = torch.softmax(logits[:, -1, :], dim=-1)
#         next_id = probs.argmax(dim=-1).item()
#         # next_str = tok.decode(next_id)
#         next_str = tok.decode(next_id).strip()
#         prefix += next_str
#         generated_tokens["id"].append(next_id)
#         generated_tokens["str"] += next_str
#     return generated_tokens


# def get_last_token_probability_distribution(
#     model: AutoModelForCausalLM,
#     tok: AutoTokenizer,
#     prefix: str,
# ) -> torch.Tensor:
#     input_toks = tok(prefix, return_tensors="pt").to("cuda")
#     with torch.no_grad():
#         logits = model(**input_toks).logits
#     probs = torch.softmax(logits[:, -1, :], dim=-1)  # [1, vocab_size]
#     return probs


# def get_target_probability(
#     model: AutoModelForCausalLM, tok: AutoTokenizer, prefix: str, target: str
# ):
#     if target[0] != " ":
#         target = " " + target
#     target_ids = tok.encode(target)
#     target_prob = []
#     for i, tgt_id in enumerate(target_ids):
#         input_toks = tok(prefix, return_tensors="pt").to("cuda")
#         with torch.no_grad():
#             logits = model(**input_toks).logits
#         probs = torch.softmax(logits[:, -1, :], dim=-1)
#         target_prob.append(probs[0, tgt_id].item())
#         completion_str = tok.decode(tgt_id)
#         prefix += completion_str
#     return math.prod(target_prob)


# # def get_target_probability_2(model, tok, prefixes: Union[List[str], str], targets: Union[List[str], str]):
# #     if isinstance(prefixes, str):
# #         prefixes = [prefixes]
# #     if isinstance(targets, str):
# #         targets = [targets]

# #     assert len(prefixes) == len(targets)
# #     ret = []
# #     device = next(model.parameters()).device

# #     for prefix, tgt in zip(prefixes, targets):
# #         # Keep behavior consistent with generation/eval: target starts with a leading space.
# #         tgt = tgt if tgt.startswith(" ") else " " + tgt
# #         prefix_ids = tok(prefix, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
# #         target_ids = tok(tgt, return_tensors="pt", add_special_tokens=False)["input_ids"][0].to(device)

# #         # Autoregressive probability of the whole target continuation.
# #         # This avoids BOS/position misalignment from packed tokenization.
# #         token_probs = []
# #         cur_ids = prefix_ids
# #         with torch.no_grad():
# #             for tok_id in target_ids:
# #                 logits = model(input_ids=cur_ids).logits
# #                 probs = torch.softmax(logits[:, -1, :], dim=-1)
# #                 p = probs[0, tok_id].item()
# #                 token_probs.append(p)
# #                 cur_ids = torch.cat([cur_ids, tok_id.view(1, 1)], dim=1)

# #         ret.append(float(np.prod(token_probs)) if token_probs else 0.0)

# #     return ret
# def get_target_probability_2(model, tok, prefixes: Union[List[str], str], targets: Union[List[str], str]):
#     if isinstance(prefixes, str):
#         prefixes = [prefixes]
#     if isinstance(targets, str):
#         targets = [targets]

#     assert len(prefixes) == len(targets)
#     ret = []
#     device = next(model.parameters()).device

#     for prefix, tgt in zip(prefixes, targets):
#         tgt = tgt if tgt.startswith(" ") else " " + tgt
#         prefix_ids = tok(prefix, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
#         target_ids = tok(tgt, return_tensors="pt", add_special_tokens=False)["input_ids"][0].to(device)

#         token_probs = []
#         cur_ids = prefix_ids
#         with torch.no_grad():
#             for tok_id in target_ids:
#                 logits = model(input_ids=cur_ids).logits
#                 probs = torch.softmax(logits[:, -1, :], dim=-1)
#                 token_probs.append(probs[0, tok_id].item())
#                 cur_ids = torch.cat([cur_ids, tok_id.view(1, 1)], dim=1)
#         ret.append(float(np.prod(token_probs)) if token_probs else 0.0)

#     return ret


# def get_mlp_output_at_layer(model: AutoModelForCausalLM, tok: AutoTokenizer, prefix: str, layer_idx: int):
#     mlp_outputs = []
#     def _mlp_hook(mod, mod_in, mod_out):
#         # print(type(mod_out), len(mod_out))
#         mlp_outputs.append(mod_out[:, -1, :])
#     mlp_module_str = f"model.layers.{layer_idx}.mlp.down_proj"
#     mlp_module = nethook.get_module(model, mlp_module_str)
#     hook = mlp_module.register_forward_hook(_mlp_hook)

#     input_toks = tok(prefix, return_tensors="pt").to("cuda")
#     with torch.no_grad():
#         model(**input_toks)
    
#     hook.remove()
#     return mlp_outputs[0]


# def calculate_superficial_score(p_edit: float, p_paras: List[float]) -> float:
#     return 2 * p_edit / (p_edit + np.mean(p_paras)) - 1
import json
import math
import os
from typing import Literal, Tuple, List, Dict, Union

import torch
import numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer

from baselines.util import nethook


def _tokenizer_still_adds_bos(tok) -> bool:
    """Return True if tok.encode(...) still prepends BOS by default."""
    try:
        ids = tok.encode(" tokenizer_probe")
    except Exception:
        return False
    return bool(ids) and tok.bos_token_id is not None and ids[0] == tok.bos_token_id


def force_no_default_bos(tok: AutoTokenizer) -> None:
    """
    Some recent LLaMA/LLaMA-3 fast tokenizers keep a BOS TemplateProcessing
    post-processor even after `tok.add_bos_token = False`.  In this project the
    code assumes `tok.add_bos_token=False` really removes BOS; otherwise target
    ids become [BOS, target] and all exact-match / ROME losses are shifted.
    """
    if hasattr(tok, "add_bos_token"):
        tok.add_bos_token = False
    if hasattr(tok, "add_eos_token"):
        tok.add_eos_token = False

    # Preferred path for LlamaTokenizerFast.
    if hasattr(tok, "update_post_processor"):
        try:
            tok.update_post_processor()
        except Exception as exc:
            print(f"Warning: tokenizer.update_post_processor() failed: {exc}")

    # Fallback for tokenizers whose TemplateProcessing still prepends BOS.
    if _tokenizer_still_adds_bos(tok) and hasattr(tok, "_tokenizer"):
        try:
            from tokenizers.processors import TemplateProcessing

            tok._tokenizer.post_processor = TemplateProcessing(
                single="$A",
                pair="$A $B",
                special_tokens=[],
            )
        except Exception as exc:
            print(f"Warning: failed to replace tokenizer post_processor: {exc}")

    if _tokenizer_still_adds_bos(tok):
        print(
            "Warning: tokenizer still prepends BOS by default. "
            "Use add_special_tokens=False explicitly if results remain abnormal."
        )


def encode_no_special(tok: AutoTokenizer, text: str):
    return tok.encode(text, add_special_tokens=False)


def tokenize_no_special(tok: AutoTokenizer, text, **kwargs):
    return tok(text, add_special_tokens=False, **kwargs)


# def init_model_tokenizer(
#     model_name: str,
#     tok_pad_side: Literal["left", "right"] = "right",
#     add_bos_token: bool = False,
# ) -> Tuple[AutoModelForCausalLM, AutoTokenizer]:
#     # Customization for OpenPAI platform.
#     if not os.path.exists(model_name):
#         model_name = model_name.replace("publiccache", "usercache")
#     print(f"Loading model: {model_name}")
#     model = AutoModelForCausalLM.from_pretrained(model_name, device_map="auto", torch_dtype=torch.bfloat16)
#     model.eval()
#     tok = AutoTokenizer.from_pretrained(model_name)
#     tok.padding_side = tok_pad_side
#     tok.pad_token = tok.eos_token
#     if add_bos_token:
#         if hasattr(tok, "add_bos_token"):
#             tok.add_bos_token = True
#         if hasattr(tok, "update_post_processor"):
#             try:
#                 tok.update_post_processor()
#             except Exception:
#                 pass
#     else:
#         force_no_default_bos(tok)
#     print(
#         "Tokenizer probe ids for ' English':",
#         tok.encode(" English"),
#         "| no-special:",
#         tok.encode(" English", add_special_tokens=False),
#     )
#     return model, tok
def init_model_tokenizer(
    model_name: str,
    tok_pad_side: Literal["left", "right"] = "right",
    add_bos_token: bool = False,
) -> Tuple[AutoModelForCausalLM, AutoTokenizer]:
    # Customization for OpenPAI platform.
    if not os.path.exists(model_name):
        model_name = model_name.replace("publiccache", "usercache")

    print(f"Loading model: {model_name}")

    # Optional balanced multi-GPU sharding, gated by an env var so default
    # behavior is byte-identical for every existing experiment. `device_map=auto`
    # is GREEDY: a model that fits on the first visible card is placed entirely
    # there, leaving other cards empty and no headroom for downstream gradient
    # refinement (-> CUDA OOM on card 0 while card 1 sits idle). Setting
    # RSR_MAX_MEMORY_PER_GPU (e.g. "20GiB") caps per-GPU weight capacity so the
    # weights are forced to spread across all visible cards, reserving room for
    # the refine step's activations / fp32 master / optimizer state.
    _extra_load_kwargs = {}
    _per_gpu_cap = os.environ.get("RSR_MAX_MEMORY_PER_GPU", "").strip()
    if _per_gpu_cap:
        try:
            import torch as _torch
            _n_vis = _torch.cuda.device_count()
            _mm = {i: _per_gpu_cap for i in range(_n_vis)}
            _cpu_cap = os.environ.get("RSR_MAX_MEMORY_CPU", "").strip()
            if _cpu_cap:
                _mm["cpu"] = _cpu_cap
            _extra_load_kwargs["max_memory"] = _mm
            print(f"[RSR] max_memory sharding cap: {_mm} across {_n_vis} visible GPU(s).")
        except Exception as _exc:
            print(f"[RSR][WARN] could not build max_memory map: {_exc}")

    # 关键修改：强制使用 eager attention
    # Exp2/Exp3/Exp4/Exp6/Exp7 这类 head-level 实验需要 attentions。
    # sdpa / flash_attention 下经常不会返回标准 attention weights。
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            device_map="auto",
            torch_dtype=torch.bfloat16,
            attn_implementation="eager",
            **_extra_load_kwargs,
        )
    except TypeError:
        # 兼容旧版 transformers：如果不支持 attn_implementation 参数，就先正常加载，
        # 再尽量从 config 里强制切换。
        print("[WARN] transformers version does not support attn_implementation in from_pretrained.")
        print("[WARN] Falling back to config-level eager attention setting.")
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            device_map="auto",
            torch_dtype=torch.bfloat16,
            **_extra_load_kwargs,
        )

    # 关键修改：让模型默认返回 attentions
    model.config.output_attentions = True
    model.config.use_cache = False

    # 不同 transformers 版本字段名可能不同，两个都尽量设置
    if hasattr(model.config, "attn_implementation"):
        model.config.attn_implementation = "eager"
    if hasattr(model.config, "_attn_implementation"):
        model.config._attn_implementation = "eager"

    model.eval()

    tok = AutoTokenizer.from_pretrained(model_name)
    tok.padding_side = tok_pad_side
    tok.pad_token = tok.eos_token

    if add_bos_token:
        if hasattr(tok, "add_bos_token"):
            tok.add_bos_token = True
        if hasattr(tok, "update_post_processor"):
            try:
                tok.update_post_processor()
            except Exception:
                pass
    else:
        force_no_default_bos(tok)

    print(
        "Tokenizer probe ids for ' English':",
        tok.encode(" English"),
        "| no-special:",
        tok.encode(" English", add_special_tokens=False),
    )

    print(
        "[attention config]",
        "output_attentions=", getattr(model.config, "output_attentions", None),
        "use_cache=", getattr(model.config, "use_cache", None),
        "attn_implementation=", getattr(model.config, "_attn_implementation", None),
    )

    return model, tok


def restore_model(model: AutoModelForCausalLM, weights_copy: Dict):
    with torch.no_grad():
        for k, v in weights_copy.items():
            w = nethook.get_parameter(model, k)
            w[...] = v.to(w.device)
    print("Model restored.")
    return model


def get_main_heads(path: str, editor: str):
    """Reads main_layers and main_heads in the specified file path.

    Returns:
        Tuple[main_layers, main_heads]
    """
    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    main_layers = data[editor]["main_layers"]
    main_heads = data[editor]["main_heads"]
    main_layers: List[int] = [int(x) for x in main_layers]
    main_heads = {
        int(k): [int(x) for x in v]
        for k, v in main_heads.items()
    }
    return main_layers, main_heads


def generate_target_tokens_argmax(
    model: AutoModelForCausalLM, tok: AutoTokenizer, prefix: str, n_steps: int = 1
):
    generated_tokens = {
        "id": [],
        "str": "",
    }
    for i in range(n_steps):
        input_toks = tokenize_no_special(tok, prefix, return_tensors="pt").to("cuda")
        with torch.no_grad():
            logits = model(**input_toks).logits
        probs = torch.softmax(logits[:, -1, :], dim=-1)
        next_id = probs.argmax(dim=-1).item()
        next_str = tok.decode(next_id)
        prefix += next_str
        generated_tokens["id"].append(next_id)
        generated_tokens["str"] += next_str
    return generated_tokens


def get_last_token_probability_distribution(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    prefix: str,
) -> torch.Tensor:
    input_toks = tokenize_no_special(tok, prefix, return_tensors="pt").to("cuda")
    with torch.no_grad():
        logits = model(**input_toks).logits
    probs = torch.softmax(logits[:, -1, :], dim=-1)  # [1, vocab_size]
    return probs


def get_target_probability(
    model: AutoModelForCausalLM, tok: AutoTokenizer, prefix: str, target: str
):
    if target[0] != " ":
        target = " " + target
    target_ids = encode_no_special(tok, target)
    target_prob = []
    for i, tgt_id in enumerate(target_ids):
        input_toks = tokenize_no_special(tok, prefix, return_tensors="pt").to("cuda")
        with torch.no_grad():
            logits = model(**input_toks).logits
        probs = torch.softmax(logits[:, -1, :], dim=-1)
        target_prob.append(probs[0, tgt_id].item())
        completion_str = tok.decode(tgt_id)
        prefix += completion_str
    return math.prod(target_prob)


def get_target_probability_2(model, tok, prefixes, targets, compare_targets=None):
    """
    Compute branch-point probability for each target.

    Logic:
    - If target and compare_target diverge at token k:
        score = P(target[k] | prefix + target[:k])
    - Tokens before k are shared path, treated as already matched.
    - Tokens after k are not multiplied.

    Example:
    old = "New York", new = "Paris"
      -> compare P(" New" | prefix) vs P(" Paris" | prefix)

    old = "New York", new = "New Jersey"
      -> compare P(" York" | prefix + " New") vs P(" Jersey" | prefix + " New")

    If compare_targets is None, fallback to first-token probability.
    """
    import torch

    if isinstance(prefixes, str):
        prefixes = [prefixes]
    if isinstance(targets, str):
        targets = [targets]

    assert len(prefixes) == len(targets)

    if compare_targets is None:
        compare_targets = [None] * len(targets)
    elif isinstance(compare_targets, str):
        compare_targets = [compare_targets]

    assert len(compare_targets) == len(targets)

    ret = []
    device = next(model.parameters()).device

    def encode_answer(ans):
        ans = "" if ans is None else str(ans)
        ans = ans if ans.startswith(" ") else " " + ans.lstrip()
        ids = tok(
            ans,
            add_special_tokens=False,
        )["input_ids"]
        return [int(x) for x in ids]

    for prefix, tgt, cmp_tgt in zip(prefixes, targets, compare_targets):
        target_ids = encode_answer(tgt)

        if len(target_ids) == 0:
            ret.append(0.0)
            continue

        # 找 target 和 compare_target 的第一个不同 token
        if cmp_tgt is not None:
            compare_ids = encode_answer(cmp_tgt)

            div_idx = 0
            max_common = min(len(target_ids), len(compare_ids))

            while (
                div_idx < max_common
                and target_ids[div_idx] == compare_ids[div_idx]
            ):
                div_idx += 1
        else:
            # 没有对照答案时，退化为 first-token probability
            div_idx = 0

        # target 是 compare_target 的前缀：
        # 例如 target="New", compare_target="New York"
        # 按当前 exact-match 逻辑，生成到 target 已经算命中，因此给 1.0
        if div_idx >= len(target_ids):
            ret.append(1.0)
            continue

        prefix_ids = tok(
            prefix,
            return_tensors="pt",
            add_special_tokens=False,
        )["input_ids"].to(device)

        target_ids_tensor = torch.tensor(
            target_ids,
            device=device,
            dtype=torch.long,
        )

        # 把共同路径拼到 prefix 后面
        if div_idx > 0:
            shared_path = target_ids_tensor[:div_idx].view(1, -1)
            input_ids = torch.cat([prefix_ids, shared_path], dim=1)
        else:
            input_ids = prefix_ids

        branch_tok = int(target_ids_tensor[div_idx].item())

        with torch.no_grad():
            logits = model(input_ids=input_ids).logits[:, -1, :].float()
            probs = torch.softmax(logits, dim=-1)
            score = probs[0, branch_tok].item()

        ret.append(float(score))

    return ret


def get_mlp_output_at_layer(model: AutoModelForCausalLM, tok: AutoTokenizer, prefix: str, layer_idx: int):
    mlp_outputs = []
    def _mlp_hook(mod, mod_in, mod_out):
        # print(type(mod_out), len(mod_out))
        mlp_outputs.append(mod_out[:, -1, :])
    mlp_module_str = f"model.layers.{layer_idx}.mlp.down_proj"
    mlp_module = nethook.get_module(model, mlp_module_str)
    hook = mlp_module.register_forward_hook(_mlp_hook)

    input_toks = tokenize_no_special(tok, prefix, return_tensors="pt").to("cuda")
    with torch.no_grad():
        model(**input_toks)
    
    hook.remove()
    return mlp_outputs[0]


def calculate_superficial_score(p_edit: float, p_paras: List[float]) -> float:
    return 2 * p_edit / (p_edit + np.mean(p_paras)) - 1
