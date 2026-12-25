"""Unit tests for Q4_0 block-32 STE fake quantization."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")


def test_fake_quant_q4_0_zero_and_ste_gradient() -> None:
    from quantization.qat_recovery.fake_quant_q4_0 import (
        Q40Linear,
        fake_quant_q4_0_weight,
        quantize_dequantize_q4_0,
    )

    zeros = torch.zeros(2, 32)
    assert torch.equal(quantize_dequantize_q4_0(zeros), zeros)

    torch.manual_seed(42)
    w = torch.randn(4, 64, requires_grad=True)
    w_q = fake_quant_q4_0_weight(w)
    assert w_q.shape == w.shape
    assert not torch.allclose(w_q, w)
    # Every block has at most 16 distinct dequantized levels.
    first_block = w_q[0, :32].detach()
    assert len(torch.unique(first_block)) <= 16

    loss = (w_q * 2.0).sum()
    loss.backward()
    assert w.grad is not None
    assert torch.allclose(w.grad, torch.full_like(w, 2.0))

    linear = torch.nn.Linear(64, 16, bias=True)
    wrapped = Q40Linear(linear)
    x = torch.randn(3, 64)
    y = wrapped(x)
    assert y.shape == (3, 16)
    y.sum().backward()
    assert linear.weight.grad is not None and torch.isfinite(linear.weight.grad).all()
    plain = wrapped.to_plain_linear()
    assert isinstance(plain, torch.nn.Linear)
    assert plain.weight is linear.weight
