# # import os
# # from pathlib import Path
# # from typing import Dict, List

# # import torch
# # from transformers import AutoModelForCausalLM, AutoTokenizer

# # from . import repr_tools
# # from ..util.globals import *

# # from .layer_stats import layer_stats
# # from .rome_hparams import ROMEHyperParams

# # # Cache variables
# # inv_mom2_cache = {}


# # def get_inv_cov(
# #     model: AutoModelForCausalLM,
# #     tok: AutoTokenizer,
# #     layer_name: str,
# #     mom2_dataset: str,
# #     mom2_n_samples: str,
# #     mom2_dtype: str,
# # ) -> torch.Tensor:
# #     """
# #     Retrieves covariance statistics, then computes the algebraic inverse.
# #     Caches result for future use.
# #     """

# #     global inv_mom2_cache

# #     model_name = model.config._name_or_path.replace("/", "_")
# #     key = (model_name, layer_name)

# #     if key not in inv_mom2_cache:
# #         print(
# #             f"Retrieving inverse covariance statistics for {model_name} @ {layer_name}. "
# #             f"The result will be cached to avoid repetitive computation."
# #         )
# #         stat = layer_stats(
# #             model,
# #             tok,
# #             layer_name,
# #             STATS_DIR,
# #             mom2_dataset,
# #             to_collect=["mom2"],
# #             sample_size=mom2_n_samples,
# #             precision=mom2_dtype,
# #         )
# #         inv_mom2_cache[key] = torch.inverse(
# #             stat.mom2.moment().to("cuda")
# #         ).float()  # Cast back to float32

# #     return inv_mom2_cache[key]


# # def compute_u(
# #     model: AutoModelForCausalLM,
# #     tok: AutoTokenizer,
# #     request: Dict,
# #     hparams: ROMEHyperParams,
# #     layer: int,
# #     context_templates: List[str],
# # ) -> torch.Tensor:
# #     """
# #     Computes the right vector used in constructing the rank-1 update matrix.
# #     """

# #     print("Computing left vector (u)...")

# #     # Compute projection token
# #     word_repr_args = dict(
# #         model=model,
# #         tok=tok,
# #         layer=layer,
# #         module_template=hparams.rewrite_module_tmp,
# #         track="in",
# #     )
# #     if "subject_" in hparams.fact_token and hparams.fact_token.index("subject_") == 0:
# #         word = request["subject"]
# #         print(f"Selected u projection object {word}")
# #         cur_repr = repr_tools.get_reprs_at_word_tokens(
# #             context_templates=[
# #                 templ.format(request["prompt"]) for templ in context_templates
# #             ],
# #             words=[word for _ in range(len(context_templates))],
# #             subtoken=hparams.fact_token[len("subject_") :],
# #             **word_repr_args,
# #         ).mean(0)
# #     elif hparams.fact_token == "last":
# #         # Heuristic to choose last word. Not a huge deal if there's a minor
# #         # edge case (e.g. multi-token word) because the function below will
# #         # take the last token.
# #         cur_repr = repr_tools.get_reprs_at_idxs(
# #             contexts=[
# #                 templ.format(request["prompt"].format(request["subject"]))
# #                 for templ in context_templates
# #             ],
# #             idxs=[[-1] for _ in range(len(context_templates))],
# #             **word_repr_args,
# #         ).mean(0)
# #         print("Selected u projection token with last token")
# #     else:
# #         raise ValueError(f"fact_token={hparams.fact_token} not recognized")

# #     # Apply inverse second moment adjustment
# #     u = cur_repr
# #     if hparams.mom2_adjustment:
# #         inv_cov = get_inv_cov(
# #             model,
# #             tok,
# #             hparams.rewrite_module_tmp.format(layer),
# #             hparams.mom2_dataset,
# #             hparams.mom2_n_samples,
# #             hparams.mom2_dtype,
# #         ).to(device=u.device, dtype=u.dtype)
# #         u = inv_cov @ u.unsqueeze(1)
# #         u = u.squeeze()

# #     return u / u.norm()

# import os
# from pathlib import Path
# from typing import Dict, List

# import torch
# from transformers import AutoModelForCausalLM, AutoTokenizer

# from ..rome import repr_tools
# from ..util.globals import *

# from .layer_stats import layer_stats
# from .r_rome_hparams import R_ROMEHyperParams

# # Cache variables
# inv_mom2_cache = {}


# def get_inv_cov(
#     model: AutoModelForCausalLM,
#     tok: AutoTokenizer,
#     layer_name: str,
#     mom2_dataset: str,
#     mom2_n_samples: str,
#     mom2_dtype: str,
#     hparams=None,
# ) -> torch.Tensor:
#     """
#     Retrieves covariance statistics, then computes the algebraic inverse.
#     Caches result for future use.
#     """

#     global inv_mom2_cache

#     model_name = model.config._name_or_path.replace("/", "_")
#     key = (model_name, layer_name)

#     if key not in inv_mom2_cache:
#         print(
#             f"Retrieving inverse covariance statistics for {model_name} @ {layer_name}. "
#             f"The result will be cached to avoid repetitive computation."
#         )
#         stat = layer_stats(
#             model,
#             tok,
#             layer_name,
#             STATS_DIR,
#             mom2_dataset,
#             to_collect=["mom2"],
#             sample_size=mom2_n_samples,
#             precision=mom2_dtype,
#             hparams=hparams,
#         )
#         inv_mom2_cache[key] = torch.inverse(
#             stat.mom2.moment().to("cuda")
#         ).float()  # Cast back to float32

#     return inv_mom2_cache[key]


# def compute_u(
#     model: AutoModelForCausalLM,
#     tok: AutoTokenizer,
#     request: Dict,
#     hparams: R_ROMEHyperParams,
#     layer: int,
#     context_templates: List[str],
# ) -> torch.Tensor:
#     """
#     Computes the right vector used in constructing the rank-1 update matrix.
#     """

#     print("Computing left vector (u)...")

#     # Compute projection token
#     word_repr_args = dict(
#         model=model,
#         tok=tok,
#         layer=layer,
#         module_template=hparams.rewrite_module_tmp,
#         track="in",
#     )
#     if "subject_" in hparams.fact_token and hparams.fact_token.index("subject_") == 0:
#         word = request["subject"]
#         print(f"Selected u projection object {word}")

#         if hparams.original_implementation or hparams.enable_random_prefix_keys:
#             cur_repr = repr_tools.get_reprs_at_word_tokens(
#                 context_templates=[
#                     templ.format(request["prompt"]) for templ in context_templates
#                 ],
#                 words=[word for _ in range(len(context_templates))],
#                 subtoken=hparams.fact_token[len("subject_") :],
#                 **word_repr_args,
#             ).mean(0)
#         else:
#             cur_repr = repr_tools.get_reprs_at_word_tokens(
#                 subtoken=hparams.fact_token[len("subject_") :],
#                 context_templates=[request["prompt"]],
#                 words=[word],
#                 **word_repr_args,
#             ).squeeze()

#     elif hparams.fact_token == "last":
#         if hparams.enable_prompt_keys:
#             raise ValueError(
#                 "Last token projection not supported with prompt_keys. Use subject_ instead."
#             )
#         # Heuristic to choose last word. Not a huge deal if there's a minor
#         # edge case (e.g. multi-token word) because the function below will
#         # take the last token.
#         cur_repr = repr_tools.get_reprs_at_idxs(
#             contexts=[
#                 templ.format(request["prompt"].format(request["subject"]))
#                 for templ in context_templates
#             ],
#             idxs=[[-1] for _ in range(len(context_templates))],
#             **word_repr_args,
#         ).mean(0)
#         print("Selected u projection token with last token")
#     else:
#         raise ValueError(f"fact_token={hparams.fact_token} not recognized")

#     # Apply inverse second moment adjustment
#     u = cur_repr
#     if hparams.mom2_adjustment:
#         # R-ROME covariance statistics are cached/computed in float32, while
#         # LLaMA/Qwen hidden representations may be bf16/fp16 when the model is
#         # loaded in reduced precision. PyTorch matmul requires both operands to
#         # have the same dtype, so compute the MOM2 adjustment in float32.
#         inv_cov = get_inv_cov(
#             model,
#             tok,
#             hparams.rewrite_module_tmp.format(layer),
#             hparams.mom2_dataset,
#             hparams.mom2_n_samples,
#             hparams.mom2_dtype,
#             hparams=hparams,
#         ).to(device=u.device, dtype=torch.float32)
#         u = inv_cov @ u.to(device=inv_cov.device, dtype=torch.float32).unsqueeze(1)
#         u = u.squeeze()
#     else:
#         # Keep downstream update computation stable under bf16/fp16 model loads.
#         u = u.float()

#     return u / u.norm()

from typing import Any, Dict, List

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from . import repr_tools
from ..util.globals import *

from .layer_stats import layer_stats
from .rome_hparams import ROMEHyperParams

# Cache CPU-side MOM2 solvers.
#
# Each entry is either:
#   {"kind": "cholesky", "factor": <CPU float32 Cholesky factor>}
# or:
#   {"kind": "solve", "matrix": <CPU float32 regularized covariance>}
#
# Keeping these tensors on CPU avoids the large CUDA allocation caused by
# torch.inverse(...to("cuda")).
mom2_solver_cache: Dict[tuple, Dict[str, Any]] = {}


def get_mom2_solver(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    layer_name: str,
    mom2_dataset: str,
    mom2_n_samples: str,
    mom2_dtype: str,
) -> Dict[str, Any]:
    """
    Retrieves second-moment statistics and builds a reusable CPU-side solver.

    The covariance matrix is never moved to CUDA. We first try a Cholesky
    factorization, which is appropriate for a covariance matrix and lets later
    calls solve Cx=b without explicitly constructing C^{-1}. If numerical
    roundoff makes the matrix non-positive-definite, progressively stronger
    diagonal regularization is added. A general linear solve is retained as a
    final fallback.
    """

    model_name = model.config._name_or_path.replace("/", "_")
    key = (
        model_name,
        layer_name,
        mom2_dataset,
        str(mom2_n_samples),
        mom2_dtype,
    )

    if key in mom2_solver_cache:
        return mom2_solver_cache[key]

    print(
        f"Retrieving covariance statistics for {model_name} @ {layer_name}. "
        "The CPU-side factorization will be cached."
    )

    stat = layer_stats(
        model,
        tok,
        layer_name,
        STATS_DIR,
        mom2_dataset,
        to_collect=["mom2"],
        sample_size=mom2_n_samples,
        precision=mom2_dtype,
    )

    # Keep the large covariance matrix off the GPU.
    cov = (
        stat.mom2.moment()
        .detach()
        .to(device="cpu", dtype=torch.float32)
        .contiguous()
    )

    if cov.ndim != 2 or cov.shape[0] != cov.shape[1]:
        raise ValueError(
            f"MOM2 covariance must be square, but got shape {tuple(cov.shape)}"
        )

    # Remove small numerical asymmetry before Cholesky factorization.
    cov = (cov + cov.transpose(0, 1)).mul_(0.5)

    # Scale regularization to the magnitude of the covariance diagonal.
    diag_scale = float(cov.diagonal().abs().mean().item())
    base_jitter = max(diag_scale * 1e-6, 1e-8)
    total_jitter = 0.0

    # First attempt uses the unmodified covariance. Later attempts add:
    # 1e-6, 1e-5, ..., 1e-2 times the mean absolute diagonal magnitude.
    for attempt in range(6):
        if attempt > 0:
            target_jitter = base_jitter * (10 ** (attempt - 1))
            cov.diagonal().add_(target_jitter - total_jitter)
            total_jitter = target_jitter

        factor, info = torch.linalg.cholesky_ex(cov, check_errors=False)
        if int(info.max().item()) == 0:
            solver = {
                "kind": "cholesky",
                "factor": factor.contiguous(),
                "jitter": total_jitter,
            }
            mom2_solver_cache[key] = solver
            print(
                f"Cached CPU Cholesky factor for {model_name} @ {layer_name}; "
                f"diagonal jitter={total_jitter:.3e}."
            )
            del cov
            return solver

        del factor

    # This path should be uncommon. The covariance already contains the final
    # diagonal regularization from the loop.
    solver = {
        "kind": "solve",
        "matrix": cov.contiguous(),
        "jitter": total_jitter,
    }
    mom2_solver_cache[key] = solver
    print(
        f"Cholesky factorization failed for {model_name} @ {layer_name}; "
        "falling back to a CPU general linear solve."
    )
    return solver


def solve_mom2(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    layer_name: str,
    mom2_dataset: str,
    mom2_n_samples: str,
    mom2_dtype: str,
    vector: torch.Tensor,
) -> torch.Tensor:
    """
    Computes covariance^{-1} @ vector on CPU without explicitly forming the
    inverse, then transfers only the resulting vector back to vector.device.
    """

    solver = get_mom2_solver(
        model,
        tok,
        layer_name,
        mom2_dataset,
        mom2_n_samples,
        mom2_dtype,
    )

    original_device = vector.device
    rhs = vector.detach().to(device="cpu", dtype=torch.float32).reshape(-1, 1)

    with torch.no_grad():
        if solver["kind"] == "cholesky":
            factor = solver["factor"]
            if factor.shape[0] != rhs.shape[0]:
                raise ValueError(
                    "MOM2 factor and representation dimensions do not match: "
                    f"{factor.shape[0]} vs {rhs.shape[0]}"
                )
            solution = torch.cholesky_solve(rhs, factor)
        else:
            matrix = solver["matrix"]
            if matrix.shape[0] != rhs.shape[0]:
                raise ValueError(
                    "MOM2 covariance and representation dimensions do not match: "
                    f"{matrix.shape[0]} vs {rhs.shape[0]}"
                )
            solution = torch.linalg.solve(matrix, rhs)

    return solution.squeeze(1).to(
        device=original_device,
        dtype=torch.float32,
        non_blocking=False,
    )


def compute_u(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    request: Dict,
    hparams: ROMEHyperParams,
    layer: int,
    context_templates: List[str],
) -> torch.Tensor:
    """
    Computes the left vector used in constructing the rank-1 ROME update.
    """

    print("Computing left vector (u)...")

    # Compute projection token.
    word_repr_args = dict(
        model=model,
        tok=tok,
        layer=layer,
        module_template=hparams.rewrite_module_tmp,
        track="in",
    )

    if "subject_" in hparams.fact_token and hparams.fact_token.index("subject_") == 0:
        word = request["subject"]
        print(f"Selected u projection object {word}")
        cur_repr = repr_tools.get_reprs_at_word_tokens(
            context_templates=[
                templ.format(request["prompt"]) for templ in context_templates
            ],
            words=[word for _ in range(len(context_templates))],
            subtoken=hparams.fact_token[len("subject_"):],
            **word_repr_args,
        ).mean(0)
    elif hparams.fact_token == "last":
        # Heuristic to choose the last token.
        cur_repr = repr_tools.get_reprs_at_idxs(
            contexts=[
                templ.format(request["prompt"].format(request["subject"]))
                for templ in context_templates
            ],
            idxs=[[-1] for _ in range(len(context_templates))],
            **word_repr_args,
        ).mean(0)
        print("Selected u projection token with last token")
    else:
        raise ValueError(f"fact_token={hparams.fact_token} not recognized")

    u = cur_repr

    if hparams.mom2_adjustment:
        u = solve_mom2(
            model=model,
            tok=tok,
            layer_name=hparams.rewrite_module_tmp.format(layer),
            mom2_dataset=hparams.mom2_dataset,
            mom2_n_samples=hparams.mom2_n_samples,
            mom2_dtype=hparams.mom2_dtype,
            vector=u,
        )

    norm = u.norm()
    if not torch.isfinite(norm) or norm.item() == 0:
        raise RuntimeError(
            f"Invalid ROME left-vector norm after MOM2 adjustment: {norm.item()}"
        )

    return u / norm
