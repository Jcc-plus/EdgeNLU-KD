from __future__ import annotations

from pathlib import Path

import pytest

from data_pipeline.validate_dataset import validate_persisted_dataset

ROOT = Path(__file__).parents[1]
DATASET_DIR = ROOT / "artifacts" / "datasets" / "edge_nlu_v1"
MANIFEST_DIR = ROOT / "data_pipeline" / "manifests" / "edge_nlu_v1"


@pytest.mark.skipif(
    not (DATASET_DIR / "sha256_manifest.json").is_file(),
    reason="local CrossWOZ-derived datasets are intentionally Git-ignored",
)
def test_persisted_dataset_hashes_and_invariants() -> None:
    report = validate_persisted_dataset(
        dataset_dir=DATASET_DIR,
        manifest_dir=MANIFEST_DIR,
    )

    assert report["ok"] is True
    assert report["rows"] == 11_600
    assert report["split_counts"] == {
        "train": 10_000,
        "dev": 500,
        "locked_test": 800,
        "calibration": 200,
        "stress": 100,
    }
    assert report["manifest_records_verified"] == 11_600
    assert report["dataset_file_hashes_verified"] == 5
    assert report["manifest_file_hashes_verified"] == 5
