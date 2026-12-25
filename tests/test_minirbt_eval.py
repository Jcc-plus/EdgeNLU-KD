"""Tests for training.eval_minirbt guards."""

from __future__ import annotations

from pathlib import Path

import pytest

from training.eval_minirbt import MiniRBTEvalError, validate_locked_guard


def test_validate_locked_guard_refuses_locked_split() -> None:
    with pytest.raises(MiniRBTEvalError, match="--allow-locked"):
        validate_locked_guard(Path("data/locked_test.jsonl"), "locked_test", False)


def test_validate_locked_guard_refuses_locked_filename_even_if_split_dev() -> None:
    with pytest.raises(MiniRBTEvalError, match="--allow-locked"):
        validate_locked_guard(
            Path("artifacts/datasets/edge_nlu_v1/locked_test.jsonl"), "dev", False
        )


def test_validate_locked_guard_allows_dev_and_explicit_locked() -> None:
    validate_locked_guard(Path("artifacts/datasets/edge_nlu_v1/dev.jsonl"), "dev", False)
    validate_locked_guard(
        Path("artifacts/datasets/edge_nlu_v1/locked_test.jsonl"), "locked_test", True
    )
