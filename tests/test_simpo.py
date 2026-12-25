"""Unit tests for SimPO mining guards and reference-free loss math."""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import pytest

from training.dpo_simpo.mine_simpo_pairs import SimPOMiningError, validate_train_only_path

torch = pytest.importorskip("torch")


def test_mine_simpo_refuses_non_train_paths() -> None:
    for bad in (
        Path("artifacts/datasets/edge_nlu_v1/dev.jsonl"),
        Path("artifacts/datasets/edge_nlu_v1/locked_test.jsonl"),
        Path("data/test.jsonl"),
    ):
        with pytest.raises(SimPOMiningError, match="Train-only"):
            validate_train_only_path(bad)
    validate_train_only_path(Path("artifacts/datasets/edge_nlu_v1/train.jsonl"))


def test_compute_sequence_avg_logp_and_simpo_objective() -> None:
    from training.dpo_simpo.train_simpo import compute_sequence_avg_logp, simpo_objective

    class TinyLM(torch.nn.Module):
        def __init__(self, vocab: int = 8) -> None:
            super().__init__()
            self.emb = torch.nn.Embedding(vocab, 6)
            self.head = torch.nn.Linear(6, vocab, bias=False)

        def forward(
            self, input_ids: torch.Tensor, attention_mask: torch.Tensor, use_cache: bool = False
        ):
            del attention_mask, use_cache
            return SimpleNamespace(logits=self.head(self.emb(input_ids)))

    torch.manual_seed(0)
    model = TinyLM()
    input_ids = torch.tensor([[1, 2, 3, 4, 0], [1, 2, 5, 6, 7]])
    attention_mask = torch.tensor([[1, 1, 1, 1, 0], [1, 1, 1, 1, 1]])
    # Sample 0 has 2 valid response tokens (positions 2,3); sample 1 has 3 (positions 2,3,4).
    labels = torch.tensor([[-100, -100, 3, 4, -100], [-100, -100, 5, 6, 7]])

    avg_lp = compute_sequence_avg_logp(model, input_ids, attention_mask, labels)
    assert avg_lp.shape == (2,)

    full_logits = model(input_ids, attention_mask).logits.float()
    logp = torch.nn.functional.log_softmax(full_logits, dim=-1)
    expected_0 = (logp[0, 1, 3] + logp[0, 2, 4]) / 2.0
    expected_1 = (logp[1, 1, 5] + logp[1, 2, 6] + logp[1, 3, 7]) / 3.0
    assert torch.allclose(avg_lp, torch.stack([expected_0, expected_1]), atol=1e-6)

    chosen = torch.tensor([-0.4, -0.8], requires_grad=True)
    rejected = torch.tensor([-1.1, -0.6], requires_grad=True)
    loss, metrics = simpo_objective(chosen, rejected, beta=2.0, gamma=0.5, sft_weight=0.1)
    expected_simpo = (
        -(
            math.log(1.0 / (1.0 + math.exp(-(2.0 * (-0.4 - (-1.1)) - 0.5))))
            + math.log(1.0 / (1.0 + math.exp(-(2.0 * (-0.8 - (-0.6)) - 0.5))))
        )
        / 2.0
    )
    expected_nll = -(-0.4 + -0.8) / 2.0
    assert math.isclose(loss.item(), expected_simpo + 0.1 * expected_nll, rel_tol=1e-5)
    assert math.isclose(metrics["reward_accuracy"], 0.5, rel_tol=1e-6)

    loss.backward()
    assert chosen.grad is not None and torch.isfinite(chosen.grad).all()
    assert rejected.grad is not None and torch.isfinite(rejected.grad).all()
