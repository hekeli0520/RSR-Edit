# import os
# from copy import deepcopy
# from pathlib import Path
# from typing import Any, Dict, List, Optional, Tuple

# import numpy as np
# import torch
# from transformers import AutoModelForCausalLM, AutoTokenizer

# from ..rome.layer_stats import layer_stats
# from ..util import nethook
# from ..util.generate import generate_fast
# from ..util.globals import *

# from .compute_ks import compute_ks
# from .compute_z import compute_z, get_module_input_output_at_words, find_fact_lookup_idx
# from .alphaedit_hparams import AlphaEditHyperParams

# # Cache variable(s)
# CONTEXT_TEMPLATES_CACHE = None
# COV_CACHE = {}

# P_loaded = False
# cache_c_new = False


# def _alphaedit_device(hparams):
#     return torch.device(f"cuda:{hparams.device}")


# def _alphaedit_to_f32(x: torch.Tensor, hparams) -> torch.Tensor:
#     """Move tensor to the AlphaEdit device and cast to float32.

#     AlphaEdit's projection matrices/covariance cache are float32, while LLaMA/Qwen
#     activations may be bf16/fp16.  torch.matmul requires matching dtypes, so the
#     projection solve is performed in float32.
#     """
#     return x.to(device=_alphaedit_device(hparams), dtype=torch.float32)


# def _alphaedit_projection_solve(
#     P: torch.Tensor,
#     cache_c: torch.Tensor,
#     i: int,
#     layer_ks: torch.Tensor,
#     resid: torch.Tensor,
#     hparams,
# ) -> torch.Tensor:
#     """Compute the AlphaEdit update matrix with dtype-safe operands."""
#     P_i = _alphaedit_to_f32(P[i, :, :], hparams)
#     K = _alphaedit_to_f32(layer_ks, hparams)
#     R = _alphaedit_to_f32(resid, hparams)
#     cache_i = _alphaedit_to_f32(cache_c[i, :, :], hparams)

#     lhs = P_i @ (K @ K.T + cache_i)
#     if float(getattr(hparams, "L2", 0.0)) != 0.0:
#         lhs = lhs + float(hparams.L2) * torch.eye(
#             K.shape[0], dtype=torch.float32, device=K.device
#         )

#     rhs = P_i @ K @ R.T
#     return torch.linalg.solve(lhs, rhs)

# def apply_AlphaEdit_to_model(
#     model: AutoModelForCausalLM,
#     tok: AutoTokenizer,
#     requests: List[Dict],
#     hparams: AlphaEditHyperParams,
#     copy=False,
#     return_orig_weights=False,
#     cache_template: Optional[str] = None,
#     **kwargs
# ) -> Dict[str, Tuple[torch.Tensor]]:
#   #-> Tuple[AutoModelForCausalLM, Dict[str, Any]]:
#     """
#     Returns a model with the desired changes.
#     :param copy: If true, will preserve the original model while creating a new one to edit.
#         Note that you are responsible for deallocating the new model's memory to avoid leaks.
#     :return: (1) the updated model, (2) an original copy of the weights that changed
#     """

#     global P, P_loaded, cache_c, cache_c_new

#     weights_copy = {}
#     if copy:
#         model = deepcopy(model)
    
#     # Calculate the null-space projection matrix P
#     # Please ensure that you have downloaded "null_space_project.pt" to the easyedit folder beforehand, or get the P by following calculation
#     if not os.path.exists(hparams.P_loc):
#         print(f"The null-space projection matrix P does not exist and now calculate.")
#         W_out = nethook.get_parameter(model, f"{hparams.rewrite_module_tmp.format(hparams.layers[-1])}.weight")
#         if "llama" in hparams.model_name.lower() or "qwen" in hparams.model_name.lower():
#             P = torch.zeros((len(hparams.layers), W_out.shape[1], W_out.shape[1]), device="cuda")
#         else:
#             raise NotImplementedError
#         del W_out

#         for i, layer in enumerate(hparams.layers):
#             P[i,:,:] = get_project(model, tok, layer, hparams)
#         # torch.save(P, hparams.P_loc)

#         p_dir = os.path.dirname(hparams.P_loc)
#         if p_dir:
#             os.makedirs(p_dir, exist_ok=True)

#         torch.save(P, hparams.P_loc)
#         P_loaded = True
#         print(f"Projection matrix computed. Save it at {hparams.P_loc}")
#     elif P_loaded == False:
#         P = torch.load(hparams.P_loc)
#         P_loaded = True

#     # Maintain the global variable cache_c to avoid redundant computations.
#     # If this is the first calculation (i.e., cache_c_new == false), then initialize cache_c first
#     if not cache_c_new:
#         W_out = nethook.get_parameter(model, f"{hparams.rewrite_module_tmp.format(hparams.layers[-1])}.weight")
#         if "llama" in hparams.model_name.lower() or "qwen" in hparams.model_name.lower():
#             cache_c = torch.zeros((len(hparams.layers), W_out.shape[1], W_out.shape[1]), device="cpu")
#         else:
#             raise NotImplementedError
        
#         del W_out
#         cache_c_new = True
    
#     deltas = execute_AlphaEdit(model, tok, requests, hparams, cache_template=cache_template)

#     with torch.no_grad():
#         for w_name, upd_m in deltas.items():
#             upd_matrix = upd_m.to(f"cuda:{hparams.device}")
#             w = nethook.get_parameter(model, w_name)
#             upd_matrix = upd_matrix_match_shape(upd_matrix, w.shape)

#             if return_orig_weights and w_name not in weights_copy:
#                 weights_copy[w_name] = w.detach().clone()
#             w[...] += upd_matrix.to(device=w.device, dtype=w.dtype)

#     print(f"New weights successfully inserted into {list(deltas.keys())}")

#     return model, weights_copy


# def execute_AlphaEdit(
#     model: AutoModelForCausalLM,
#     tok: AutoTokenizer,
#     requests: List[Dict],
#     hparams: AlphaEditHyperParams,
#     cache_template: Optional[str] = None,
# ) -> Dict[str, Tuple[torch.Tensor]]:
#     """
#     Executes the AlphaEdit update algorithm for the specified update at the specified layer
#     Invariant: model at beginning of function == model at end of function
#     """

#     deltas = {}

#     # Update target and print info
#     requests = deepcopy(requests)
#     for i, request in enumerate(requests):
#         if request["target_new"]["str"][0] != " ":
#             # Space required for correct tokenization
#             requests[i]["target_new"]["str"] = " " + request["target_new"]["str"]
#         if '{}' not in request['prompt']:
#             assert request['subject'] in request['prompt'] or \
#                    print(f"Subject:{request['subject']} do not exist in prompt: {request['prompt']}")
#         requests[i]['prompt'] = requests[i]['prompt'].replace(requests[i]['subject'], '{}')
#         print(
#             f"Executing AlphaEdit algo for: "
#             f"[{request['prompt']}] -> [{request['target_new']['str']}]"
#         )

#     # Retrieve weights that user desires to change
#     weights = {
#         f"{hparams.rewrite_module_tmp.format(layer)}.weight": nethook.get_parameter(
#             model, f"{hparams.rewrite_module_tmp.format(layer)}.weight"
#         )
#         for layer in hparams.layers
#     }

#     # Save old weights for future restoration
#     weights_copy = {k: v.detach().clone() for k, v in weights.items()}

#     # Compute z for final layer
#     context_templates = get_context_templates(model, tok)
#     z_layer = hparams.layers[-1]
#     z_list = []

#     for request in requests:
#         # Retrieve k/v pair if already stored in cache
#         cache_fname = (
#             Path(
#                 str(cache_template).format(
#                     z_layer, hparams.clamp_norm_factor, request["case_id"]
#                 )
#             )
#             if cache_template is not None
#             else None
#         )
#         data_loaded = False
#         if (
#             cache_fname is not None  # Require cache template
#             and cache_fname.exists()  # Cache file must exist
#         ):
#             try:
#                 data = np.load(cache_fname)
#                 z_list.append(torch.from_numpy(data["v_star"]).to(f"cuda:{hparams.device}"))
#                 data_loaded = True
#             except Exception as e:
#                 print(f"Error reading cache file due to {e}. Recomputing...")

#         # Compute k/v pair if not loaded from cache
#         if not data_loaded:
#             cur_z = compute_z(
#                 model,
#                 tok,
#                 request,
#                 hparams,
#                 z_layer,
#                 context_templates,
#             )

#             z_list.append(cur_z)

#             if cache_fname is not None:
#                 cache_fname.parent.mkdir(exist_ok=True, parents=True)
#                 np.savez(
#                     cache_fname,
#                     **{
#                         "v_star": cur_z.detach().cpu().numpy(),
#                     },
#                 )
#                 print(f"Cached k/v pair at {cache_fname}")
#     zs = torch.stack(z_list, dim=1)

#     # Insert
#     for i, layer in enumerate(hparams.layers):
#         print(f"\n\nLAYER {layer}\n")

#         # Get current model activations
#         layer_ks = compute_ks(model, tok, requests, hparams, layer, context_templates).T
#         print(f"Writing {layer_ks.size(1)} key/value pair(s) into layer {layer}")

#         # Compute residual error
#         cur_zs = get_module_input_output_at_words(
#             model,
#             tok,
#             z_layer,
#             context_templates=[request["prompt"] for request in requests],
#             words=[request["subject"] for request in requests],
#             module_template=hparams.layer_module_tmp,
#             fact_token_strategy=hparams.fact_token,
#         )[1].T
#         targets = zs - cur_zs
#         print("z error", torch.linalg.norm(targets, dim=0).mean())

#         repeat_factor = (layer_ks.size(1) // targets.size(1))
#         targets = targets.repeat_interleave(repeat_factor, dim=1)
#         resid = targets / (len(hparams.layers) - i)  # Distribute residual across layers
#         upd_matrix = _alphaedit_projection_solve(
#             P=P,
#             cache_c=cache_c,
#             i=i,
#             layer_ks=layer_ks,
#             resid=resid,
#             hparams=hparams,
#         )

#         # Adjust update matrix shape
#         weight_name = f"{hparams.rewrite_module_tmp.format(layer)}.weight"
#         upd_matrix = upd_matrix_match_shape(upd_matrix, weights[weight_name].shape)

#         print("orig norm", torch.linalg.norm(weights[weight_name]))
#         print("upd norm", torch.linalg.norm(upd_matrix))

#         # Update model weights and record desired changes in `delta` variable
#         with torch.no_grad():
#             weights[weight_name][...] = weights[weight_name] + upd_matrix.to(device=weights[weight_name].device, dtype=weights[weight_name].dtype)
#             deltas[weight_name] = (
#                 upd_matrix.detach().cpu()
#             )
        
#         # Clear GPU memory
#         #del U,S,cov
#         for x in [layer_ks, cur_zs, targets]:
#             x.cpu()
#             del x
#         torch.cuda.empty_cache()
    
#     for i, layer in enumerate(hparams.layers):
#         layer_ks = compute_ks(model, tok, requests, hparams, layer, context_templates).T
#         cache_c[i,:,:] += layer_ks.cpu() @ layer_ks.cpu().T

#     # Restore state of original model
#     with torch.no_grad():
#         for k, v in weights.items():
#             v[...] = weights_copy[k]
    
#     print(f"Deltas successfully computed for {list(weights.keys())}")

#     return deltas


# def get_cov(
#     model: AutoModelForCausalLM,
#     tok: AutoTokenizer,
#     layer_name: str,
#     mom2_dataset: str,
#     mom2_n_samples: str,
#     mom2_dtype: str,
#     inv: bool = False,
#     force_recompute: bool = False,
#     hparams=None,
# ) -> torch.Tensor:
#     """
#     Retrieves covariance statistics, then computes the algebraic inverse.
#     Caches result for future use.
#     """

#     model_name = model.config._name_or_path.replace("/", "_")
#     key = (model_name, layer_name)

#     print(f"Retrieving covariance statistics for {model_name} @ {layer_name}.")
#     if key not in COV_CACHE or force_recompute:
#         stat = layer_stats(
#             model,
#             tok,
#             layer_name,
#             STATS_DIR,
#             mom2_dataset,
#             to_collect=["mom2"],
#             sample_size=mom2_n_samples,
#             precision=mom2_dtype,
#             force_recompute=force_recompute,
#         )
#         COV_CACHE[key] = stat.mom2.moment().float().to("cpu")

#     return (
#         torch.inverse(COV_CACHE[key].to(f"cuda:{hparams.device}")) if inv else COV_CACHE[key].to(f"cuda:{hparams.device}")
#     )


# def upd_matrix_match_shape(matrix: torch.Tensor, shape: torch.Size) -> torch.Tensor:
#     """
#     GPT-2 and GPT-J have transposed weight representations.
#     Returns a matrix that matches the desired shape, else raises a ValueError
#     """

#     if matrix.shape == shape:
#         return matrix
#     elif matrix.T.shape == shape:
#         return matrix.T
#     else:
#         raise ValueError(
#             "Update matrix computed by AlphaEdit does not match original weight shape. "
#             "Check for bugs in the code?"
#         )


# def get_context_templates(model, tok):
#     global CONTEXT_TEMPLATES_CACHE

#     if CONTEXT_TEMPLATES_CACHE is None:
#         CONTEXT_TEMPLATES_CACHE = [["{}"]] + [
#             [
#                 f.replace("{", " ").replace("}", " ") + ". {}"
#                 for f in generate_fast(
#                     model,
#                     tok,
#                     ["The", "Therefore", "Because", "I", "You"],
#                     n_gen_per_prompt=n_gen // 5,
#                     max_out_len=length,
#                 )
#             ]
#             for length, n_gen in [(10, 5)]  # Be careful about changing this.
#         ]
#         print(f"Cached context templates {CONTEXT_TEMPLATES_CACHE}")

#     return CONTEXT_TEMPLATES_CACHE

# def get_project(model, tok, layer, hparams):
#     force_recompute = False
#     cov = get_cov(
#         model,
#         tok,
#         hparams.rewrite_module_tmp.format(layer),
#         hparams.mom2_dataset,
#         hparams.mom2_n_samples
#         if not force_recompute
#         else hparams.mom2_n_samples // 10,
#         hparams.mom2_dtype,
#         force_recompute=force_recompute,
#         hparams=hparams
#     ).cuda()
#     U, S, _ = torch.linalg.svd(cov, full_matrices=False)
#     threshold = hparams.nullspace_threshold
#     small_singular_indices = (S < threshold).nonzero(as_tuple=True)[0]
#     print(len(small_singular_indices))
#     return U[:, small_singular_indices] @ U[:, small_singular_indices].T
import gc
import os
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from ..rome.layer_stats import layer_stats
from ..util import nethook
from ..util.generate import generate_fast
from ..util.globals import *

from .compute_ks import compute_ks
from .compute_z import compute_z, get_module_input_output_at_words, find_fact_lookup_idx
from .alphaedit_hparams import AlphaEditHyperParams

# Cache variable(s)
CONTEXT_TEMPLATES_CACHE = None
COV_CACHE = {}

P = None
cache_c = None
P_loaded = False
cache_c_new = False


def _alphaedit_device(hparams) -> torch.device:
    """Return the CUDA device on which the edited model is located."""
    return torch.device(f"cuda:{hparams.device}")


def _to_cpu_f32(x: torch.Tensor) -> torch.Tensor:
    """Detach a tensor and materialize a contiguous float32 copy on CPU."""
    return (
        x.detach()
        .to(device="cpu", dtype=torch.float32, non_blocking=False)
        .contiguous()
    )


def _clear_cuda_cache() -> None:
    """Release unreferenced CUDA blocks after large temporary tensors are deleted."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _alphaedit_projection_solve(
    P: torch.Tensor,
    cache_c: torch.Tensor,
    i: int,
    layer_ks: torch.Tensor,
    resid: torch.Tensor,
    hparams,
) -> torch.Tensor:
    """Compute the AlphaEdit projection solve entirely on CPU.

    This preserves the original linear system

        [P_i (K K^T + C_i) + lambda I] X = P_i K R^T

    while avoiding the dense CUDA solve that causes the Qwen2.5-14B OOM.
    The returned update remains on CPU and is copied to the model only when
    the corresponding weight is updated.
    """
    P_i = _to_cpu_f32(P[i])
    K = _to_cpu_f32(layer_ks)
    R = _to_cpu_f32(resid)
    cache_i = _to_cpu_f32(cache_c[i])

    gram = K @ K.T
    gram.add_(cache_i)
    del cache_i

    lhs = P_i @ gram
    del gram

    l2 = float(getattr(hparams, "L2", 0.0))
    if l2 != 0.0:
        lhs.diagonal().add_(l2)

    projected_keys = P_i @ K
    rhs = projected_keys @ R.T
    del projected_keys, P_i, K, R

    try:
        update = torch.linalg.solve(lhs, rhs)
    except torch.linalg.LinAlgError as exc:
        raise RuntimeError(
            "AlphaEdit CPU projection solve failed because the linear system "
            "is singular or ill-conditioned. Consider setting a positive L2 "
            "regularization value in the AlphaEdit hyperparameters."
        ) from exc
    finally:
        del lhs, rhs

    return update.contiguous()


def apply_AlphaEdit_to_model(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    requests: List[Dict],
    hparams: AlphaEditHyperParams,
    copy=False,
    return_orig_weights=False,
    cache_template: Optional[str] = None,
    **kwargs
) -> Dict[str, Tuple[torch.Tensor]]:
  #-> Tuple[AutoModelForCausalLM, Dict[str, Any]]:
    """
    Returns a model with the desired changes.
    :param copy: If true, will preserve the original model while creating a new one to edit.
        Note that you are responsible for deallocating the new model's memory to avoid leaks.
    :return: (1) the updated model, (2) an original copy of the weights that changed
    """

    global P, P_loaded, cache_c, cache_c_new

    weights_copy = {}
    if copy:
        model = deepcopy(model)
    
    # Calculate the null-space projection matrix P
    # Please ensure that you have downloaded "null_space_project.pt" to the easyedit folder beforehand, or get the P by following calculation
    if not os.path.exists(hparams.P_loc):
        print(f"The null-space projection matrix P does not exist and now calculate.")
        W_out = nethook.get_parameter(model, f"{hparams.rewrite_module_tmp.format(hparams.layers[-1])}.weight")
        if "llama" in hparams.model_name.lower() or "qwen" in hparams.model_name.lower():
            P = torch.zeros(
                (len(hparams.layers), W_out.shape[1], W_out.shape[1]),
                device="cpu",
                dtype=torch.float32,
            )
        else:
            raise NotImplementedError
        del W_out

        for i, layer in enumerate(hparams.layers):
            P[i, :, :].copy_(get_project(model, tok, layer, hparams))
        # torch.save(P, hparams.P_loc)

        p_dir = os.path.dirname(hparams.P_loc)
        if p_dir:
            os.makedirs(p_dir, exist_ok=True)

        torch.save(P.cpu(), hparams.P_loc)
        P_loaded = True
        print(f"Projection matrix computed. Save it at {hparams.P_loc}")
    elif P_loaded == False:
        P = torch.load(hparams.P_loc, map_location="cpu")
        if not torch.is_tensor(P):
            raise TypeError(f"Expected a tensor in {hparams.P_loc}, got {type(P)!r}.")
        P = P.detach().to(device="cpu", dtype=torch.float32).contiguous()
        P_loaded = True

    # Maintain the global variable cache_c to avoid redundant computations.
    # If this is the first calculation (i.e., cache_c_new == false), then initialize cache_c first
    if not cache_c_new:
        W_out = nethook.get_parameter(model, f"{hparams.rewrite_module_tmp.format(hparams.layers[-1])}.weight")
        if "llama" in hparams.model_name.lower() or "qwen" in hparams.model_name.lower():
            cache_c = torch.zeros((len(hparams.layers), W_out.shape[1], W_out.shape[1]), device="cpu")
        else:
            raise NotImplementedError
        
        del W_out
        cache_c_new = True
    
    deltas = execute_AlphaEdit(model, tok, requests, hparams, cache_template=cache_template)

    with torch.no_grad():
        for w_name, upd_m in deltas.items():
            upd_matrix = upd_m.detach().to(device="cpu")
            w = nethook.get_parameter(model, w_name)
            upd_matrix = upd_matrix_match_shape(upd_matrix, w.shape)

            if return_orig_weights and w_name not in weights_copy:
                weights_copy[w_name] = (
                    w.detach().to(device="cpu", dtype=w.dtype).clone()
                )
            w.add_(
                upd_matrix.to(
                    device=w.device,
                    dtype=w.dtype,
                    non_blocking=False,
                )
            )

    print(f"New weights successfully inserted into {list(deltas.keys())}")

    return model, weights_copy


def execute_AlphaEdit(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    requests: List[Dict],
    hparams: AlphaEditHyperParams,
    cache_template: Optional[str] = None,
) -> Dict[str, Tuple[torch.Tensor]]:
    """
    Executes the AlphaEdit update algorithm for the specified update at the specified layer
    Invariant: model at beginning of function == model at end of function
    """

    deltas = {}

    # Update target and print info
    requests = deepcopy(requests)
    for i, request in enumerate(requests):
        if request["target_new"]["str"][0] != " ":
            # Space required for correct tokenization
            requests[i]["target_new"]["str"] = " " + request["target_new"]["str"]
        if '{}' not in request['prompt']:
            assert request['subject'] in request['prompt'] or \
                   print(f"Subject:{request['subject']} do not exist in prompt: {request['prompt']}")
        requests[i]['prompt'] = requests[i]['prompt'].replace(requests[i]['subject'], '{}')
        print(
            f"Executing AlphaEdit algo for: "
            f"[{request['prompt']}] -> [{request['target_new']['str']}]"
        )

    # Retrieve weights that user desires to change
    weights = {
        f"{hparams.rewrite_module_tmp.format(layer)}.weight": nethook.get_parameter(
            model, f"{hparams.rewrite_module_tmp.format(layer)}.weight"
        )
        for layer in hparams.layers
    }

    # Save old weights for future restoration
    weights_copy = {
        name: weight.detach().to(device="cpu", dtype=weight.dtype).clone()
        for name, weight in weights.items()
    }

    # Compute z for final layer
    context_templates = get_context_templates(model, tok)
    z_layer = hparams.layers[-1]
    z_list = []

    for request in requests:
        # Retrieve k/v pair if already stored in cache
        cache_fname = (
            Path(
                str(cache_template).format(
                    z_layer, hparams.clamp_norm_factor, request["case_id"]
                )
            )
            if cache_template is not None
            else None
        )
        data_loaded = False
        if (
            cache_fname is not None  # Require cache template
            and cache_fname.exists()  # Cache file must exist
        ):
            try:
                data = np.load(cache_fname)
                z_list.append(torch.from_numpy(data["v_star"]).to(f"cuda:{hparams.device}"))
                data_loaded = True
            except Exception as e:
                print(f"Error reading cache file due to {e}. Recomputing...")

        # Compute k/v pair if not loaded from cache
        if not data_loaded:
            cur_z = compute_z(
                model,
                tok,
                request,
                hparams,
                z_layer,
                context_templates,
            )

            z_list.append(cur_z)

            if cache_fname is not None:
                cache_fname.parent.mkdir(exist_ok=True, parents=True)
                np.savez(
                    cache_fname,
                    **{
                        "v_star": cur_z.detach().cpu().numpy(),
                    },
                )
                print(f"Cached k/v pair at {cache_fname}")
    zs = torch.stack(z_list, dim=1)

    # Insert
    for i, layer in enumerate(hparams.layers):
        print(f"\n\nLAYER {layer}\n")

        # Get current model activations
        layer_ks = compute_ks(model, tok, requests, hparams, layer, context_templates).T
        print(f"Writing {layer_ks.size(1)} key/value pair(s) into layer {layer}")

        # Compute residual error
        cur_zs = get_module_input_output_at_words(
            model,
            tok,
            z_layer,
            context_templates=[request["prompt"] for request in requests],
            words=[request["subject"] for request in requests],
            module_template=hparams.layer_module_tmp,
            fact_token_strategy=hparams.fact_token,
        )[1].T
        targets = zs - cur_zs
        print("z error", torch.linalg.norm(targets, dim=0).mean())

        repeat_factor = layer_ks.size(1) // targets.size(1)
        targets = targets.repeat_interleave(repeat_factor, dim=1)
        resid = targets / (len(hparams.layers) - i)

        # All large dense projection matrices and the solve are on CPU.
        upd_matrix = _alphaedit_projection_solve(
            P=P,
            cache_c=cache_c,
            i=i,
            layer_ks=layer_ks,
            resid=resid,
            hparams=hparams,
        )

        weight_name = f"{hparams.rewrite_module_tmp.format(layer)}.weight"
        upd_matrix = upd_matrix_match_shape(
            upd_matrix,
            weights[weight_name].shape,
        )

        print("orig norm", torch.linalg.norm(weights[weight_name]))
        print("upd norm", torch.linalg.norm(upd_matrix))

        # Copy only the final update to CUDA in the model parameter dtype.
        with torch.no_grad():
            weights[weight_name].add_(
                upd_matrix.to(
                    device=weights[weight_name].device,
                    dtype=weights[weight_name].dtype,
                    non_blocking=False,
                )
            )
            deltas[weight_name] = upd_matrix.detach().cpu().contiguous()

        del layer_ks, cur_zs, targets, resid, upd_matrix
        _clear_cuda_cache()
    
    for i, layer in enumerate(hparams.layers):
        layer_ks = compute_ks(
            model,
            tok,
            requests,
            hparams,
            layer,
            context_templates,
        ).T
        layer_ks_cpu = _to_cpu_f32(layer_ks)
        cache_c[i].addmm_(layer_ks_cpu, layer_ks_cpu.T)
        del layer_ks, layer_ks_cpu
        _clear_cuda_cache()

    # Restore state of original model
    with torch.no_grad():
        for name, weight in weights.items():
            weight.copy_(weights_copy[name], non_blocking=False)
    
    print(f"Deltas successfully computed for {list(weights.keys())}")

    return deltas


def get_cov(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    layer_name: str,
    mom2_dataset: str,
    mom2_n_samples: str,
    mom2_dtype: str,
    inv: bool = False,
    force_recompute: bool = False,
    hparams=None,
) -> torch.Tensor:
    """
    Retrieves covariance statistics, then computes the algebraic inverse.
    Caches result for future use.
    """

    model_name = model.config._name_or_path.replace("/", "_")
    key = (model_name, layer_name)

    print(f"Retrieving covariance statistics for {model_name} @ {layer_name}.")
    if key not in COV_CACHE or force_recompute:
        stat = layer_stats(
            model,
            tok,
            layer_name,
            STATS_DIR,
            mom2_dataset,
            to_collect=["mom2"],
            sample_size=mom2_n_samples,
            precision=mom2_dtype,
            force_recompute=force_recompute,
        )
        COV_CACHE[key] = stat.mom2.moment().float().to("cpu")

    covariance = COV_CACHE[key].detach().to(
        device="cpu",
        dtype=torch.float32,
    ).contiguous()
    if inv:
        return torch.linalg.inv(covariance)
    return covariance


def upd_matrix_match_shape(matrix: torch.Tensor, shape: torch.Size) -> torch.Tensor:
    """
    GPT-2 and GPT-J have transposed weight representations.
    Returns a matrix that matches the desired shape, else raises a ValueError
    """

    if matrix.shape == shape:
        return matrix
    elif matrix.T.shape == shape:
        return matrix.T
    else:
        raise ValueError(
            "Update matrix computed by AlphaEdit does not match original weight shape. "
            "Check for bugs in the code?"
        )


def get_context_templates(model, tok):
    global CONTEXT_TEMPLATES_CACHE

    if CONTEXT_TEMPLATES_CACHE is None:
        CONTEXT_TEMPLATES_CACHE = [["{}"]] + [
            [
                f.replace("{", " ").replace("}", " ") + ". {}"
                for f in generate_fast(
                    model,
                    tok,
                    ["The", "Therefore", "Because", "I", "You"],
                    n_gen_per_prompt=n_gen // 5,
                    max_out_len=length,
                )
            ]
            for length, n_gen in [(10, 5)]  # Be careful about changing this.
        ]
        print(f"Cached context templates {CONTEXT_TEMPLATES_CACHE}")

    return CONTEXT_TEMPLATES_CACHE

def get_project(model, tok, layer, hparams):
    """Compute one null-space projection matrix on CPU."""
    force_recompute = False
    cov = get_cov(
        model,
        tok,
        hparams.rewrite_module_tmp.format(layer),
        hparams.mom2_dataset,
        (
            hparams.mom2_n_samples
            if not force_recompute
            else hparams.mom2_n_samples // 10
        ),
        hparams.mom2_dtype,
        force_recompute=force_recompute,
        hparams=hparams,
    ).to(device="cpu", dtype=torch.float32)

    # Preserve the original SVD-based null-space construction on CPU.
    U, singular_values, _ = torch.linalg.svd(cov, full_matrices=False)
    threshold = float(hparams.nullspace_threshold)
    small_indices = (singular_values < threshold).nonzero(as_tuple=True)[0]
    print(len(small_indices))

    if small_indices.numel() == 0:
        projection = torch.zeros_like(cov)
    else:
        basis = U.index_select(1, small_indices)
        projection = basis @ basis.T
        del basis

    del cov, U, singular_values, small_indices
    gc.collect()
    return projection.to(device="cpu", dtype=torch.float32).contiguous()
