from functools import cache
from typing import Optional, Tuple

import torch


def post_attention(block, attention, residual):
    x = block.norm1(residual + block.out_proj(attention))
    return block.norm2(x + block.mlp(x))


@cache
def compiled_post_attention():
    # The decoder captures the complete token step in its own CUDA graph.
    # Keep HIP compilation out of the expensive NVIDIA autotuning path.
    options = {"triton.cudagraphs": False}
    if not torch.version.hip:
        options.update(max_autotune=True, coordinate_descent_tuning=True)
    return torch.compile(
        post_attention,
        fullgraph=True,
        dynamic=False,
        options=options,
    )


def _project_qkv(x, layer):
    # Expose the one-row matrix multiply even when the bias is the last operation.
    return torch.nn.functional.linear(x, layer.weight) + layer.bias


@cache
def compiled_gemv_decode():
    # On gfx1150 these options lower all four linear layers to reductions.
    # Coordinate descent enables mm decomposition. Deterministic reductions
    # skip the HIP event-based parameter search (ROCm/rocm-systems#13190).
    options = {
        "triton.cudagraphs": False,
        "keep_addmm_fused_for_half_dtypes": False,
        "coordinate_descent_tuning": True,
        "deterministic": True,
    }
    if not options.keys() <= set(torch._inductor.list_options()):
        return None
    return (
        torch.compile(_project_qkv, fullgraph=True, dynamic=False, options=options),
        torch.compile(post_attention, fullgraph=True, dynamic=False, options=options),
    )


def multinomial_sample_one_no_sync(
    probs_sort,
):
    q = torch.empty_like(probs_sort).exponential_(1)
    return torch.argmax(probs_sort / q, dim=-1, keepdim=True)


def logits_to_probs(
    logits,
    previous_tokens: Optional[torch.Tensor] = None,
    temperature: float = 1.0,
    top_k: Optional[int] = None,
    top_p: Optional[float] = None,
    repetition_penalty: float = 1.0,
):
    if previous_tokens is not None and repetition_penalty != 1.0:
        score = torch.gather(logits, dim=1, index=previous_tokens)
        score = torch.where(
            score < 0,
            score * repetition_penalty,
            score / repetition_penalty,
        )
        logits.scatter_(dim=1, index=previous_tokens, src=score)

    if top_p is not None and top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        cum_probs = torch.cumsum(torch.nn.functional.softmax(sorted_logits, dim=-1), dim=-1)
        sorted_indices_to_remove = cum_probs > top_p
        sorted_indices_to_remove[:, 0] = False  # keep at least one option
        indices_to_remove = sorted_indices_to_remove.scatter(
            dim=1,
            index=sorted_indices,
            src=sorted_indices_to_remove,
        )
        logits = logits.masked_fill(indices_to_remove, -float("Inf"))

    logits = logits / max(temperature, 1e-5)

    if top_k is not None:
        v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
        pivot = v[:, -1].unsqueeze(-1)
        logits = torch.where(logits < pivot, -float("Inf"), logits)

    probs = torch.nn.functional.softmax(logits, dim=-1)
    return probs


def sample(
    logits,
    previous_tokens: Optional[torch.Tensor] = None,
    **sampling_kwargs,
) -> Tuple[torch.Tensor, torch.Tensor]:
    probs = logits_to_probs(logits=logits, previous_tokens=previous_tokens, **sampling_kwargs)
    idx_next = multinomial_sample_one_no_sync(probs)
    return idx_next, probs
