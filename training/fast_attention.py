"""Process-local fast GQA SDPA patch for transformers + PyTorch on CUDA.

Why this exists:
On transformers 5.24 + torch 2.12, the stock ``sdpa`` forward can pass GQA
(Q=14 heads, KV=2 heads) directly with ``enable_gqa=True`` plus a 4D additive
causal/padding float mask. PyTorch's fused cuDNN / memory-efficient kernels reject
``enable_gqa=True`` combined with non-null ``attn_mask`` and flash rejects any
non-null ``attn_mask``, so SDPA silently falls back to ``math`` attention, which
materializes ``[B, H, L, L]`` FP32 matrices (tens of GB of VRAM and huge slowdown).

Fix: explicitly ``repeat_interleave`` K/V along the head dimension (standard GQA
group ordering, identical to transformers ``repeat_kv``) and run under
``sdpa_kernel`` preferring ``CUDNN_ATTENTION`` / ``EFFICIENT_ATTENTION`` /
``FLASH_ATTENTION`` (math only as last-resort fallback).

Scope: modifies only the current Python process's ``ALL_ATTENTION_FUNCTIONS["sdpa"]``
registry entry; never edits installed package files on disk. Returns the original
callable so unit tests can restore it in ``finally`` blocks.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers.integrations.sdpa_attention import (
    sdpa_attention_forward as _stock_sdpa_forward,
)
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

ORIGINAL_SDP_ATTENTION_FORWARD = ALL_ATTENTION_FUNCTIONS.get_interface("sdpa", None)


def _expand_gqa_heads(tensor: torch.Tensor, target_heads: int) -> torch.Tensor:
    if tensor.size(1) == target_heads:
        return tensor
    if tensor.size(1) <= 0 or target_heads % tensor.size(1) != 0:
        raise ValueError(
            f"cannot expand head count {tensor.size(1)} to {target_heads} (non-divisible)"
        )
    groups = target_heads // tensor.size(1)
    return tensor.repeat_interleave(groups, dim=1)


def fast_gqa_sdpa_forward(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    dropout: float = 0.0,
    scaling: float | None = None,
    is_causal: bool | None = None,
    position_bias: torch.Tensor | None = None,
    **kwargs: Any,
) -> tuple[torch.Tensor, None]:
    # Defer exotic cases (softcap / position_bias / output_attentions) to stock implementation.
    if (
        kwargs.get("softcap") is not None
        or position_bias is not None
        or kwargs.get("output_attentions", False)
    ):
        fallback = (
            ORIGINAL_SDP_ATTENTION_FORWARD
            if ORIGINAL_SDP_ATTENTION_FORWARD is not None
            else _stock_sdpa_forward
        )
        return fallback(
            module,
            query,
            key,
            value,
            attention_mask,
            dropout=dropout,
            scaling=scaling,
            is_causal=is_causal,
            position_bias=position_bias,
            **kwargs,
        )

    groups = int(getattr(module, "num_key_value_groups", 1) or 1)
    if groups > 1:
        key = _expand_gqa_heads(key, query.size(1))
        value = _expand_gqa_heads(value, query.size(1))
    elif key.size(1) != query.size(1):
        # Fallback for modules that lack num_key_value_groups attribute.
        key = _expand_gqa_heads(key, query.size(1))
        value = _expand_gqa_heads(value, query.size(1))

    q_length = query.shape[2]
    is_causal_flag = bool(
        is_causal if is_causal is not None else getattr(module, "is_causal", True)
    )
    # Matches HF causal flag rule: during decode (q_length == 1) with KV cache,
    # causal masking must not mask out previously cached tokens.
    use_causal = q_length > 1 and attention_mask is None and is_causal_flag

    if query.device.type != "cuda":
        attn_output = F.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=attention_mask,
            dropout_p=dropout,
            scale=scaling,
            is_causal=use_causal,
        )
        return attn_output.transpose(1, 2).contiguous(), None

    with sdpa_kernel(
        [
            SDPBackend.CUDNN_ATTENTION,
            SDPBackend.EFFICIENT_ATTENTION,
            SDPBackend.FLASH_ATTENTION,
        ]
    ):
        attn_output = F.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=attention_mask,
            dropout_p=dropout,
            scale=scaling,
            is_causal=use_causal,
        )
    return attn_output.transpose(1, 2).contiguous(), None


def enable_fast_gqa_sdpa() -> Any:
    """Enable fast GQA SDPA for this process; returns original callable for restore."""
    original = ALL_ATTENTION_FUNCTIONS.get_interface("sdpa", None)
    ALL_ATTENTION_FUNCTIONS.register("sdpa", fast_gqa_sdpa_forward)
    return original


def disable_fast_gqa_sdpa(original: Any) -> None:
    if original is not None:
        ALL_ATTENTION_FUNCTIONS.register("sdpa", original)
