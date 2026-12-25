"""Unit tests for eval.run_locked_test guards."""

from __future__ import annotations

from pathlib import Path

import pytest

from eval.run_locked_test import (
    LockedTestError,
    check_run_once_guard,
    validate_manifest_and_dataset,
)


def test_validate_manifest_sha256_mismatch(tmp_path: Path) -> None:
    fake = tmp_path / "locked_test.jsonl"
    fake.write_text('{"sample_id":"a","split":"locked_test"}\n', encoding="utf-8")
    manifest = {
        "dataset": {
            "locked_test_sha256": "0" * 64,
            "locked_test_n": 1,
        }
    }
    with pytest.raises(LockedTestError, match="SHA-256 mismatch"):
        validate_manifest_and_dataset(manifest, fake)


def test_run_once_guard_refuses_overwrite_and_skips_completed(tmp_path: Path) -> None:
    run_dir = tmp_path / "run_a"
    assert check_run_once_guard(run_dir, skip_completed=False) is True
    run_dir.mkdir(parents=True)
    (run_dir / "predictions.jsonl").write_text("{}\n", encoding="utf-8")
    with pytest.raises(LockedTestError, match="refusing to overwrite"):
        check_run_once_guard(run_dir, skip_completed=False)
    # Without eval_report.json, even skip_completed refuses.
    with pytest.raises(LockedTestError, match="refusing to overwrite"):
        check_run_once_guard(run_dir, skip_completed=True)
    (run_dir / "eval_report.json").write_text("{}\n", encoding="utf-8")
    assert check_run_once_guard(run_dir, skip_completed=True) is False
