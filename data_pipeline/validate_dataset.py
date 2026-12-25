"""Independently re-hash and validate the built EdgeNLU-KD dataset."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from data_pipeline.build_dataset import (
    DATASET_VERSION,
    DatasetBuildError,
    manifest_record,
    validate_final_records,
)
from eval.nlu_contract import StrictJSONError, strict_json_loads

SPLITS = ("train", "dev", "locked_test", "calibration", "stress")


class DatasetValidationError(ValueError):
    """Raised when persisted artifacts differ from the frozen manifest."""


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_strict_json(path: Path) -> dict[str, Any]:
    try:
        raw = path.read_text(encoding="utf-8")
        value = strict_json_loads(raw)
    except (OSError, StrictJSONError) as exc:
        raise DatasetValidationError(f"cannot load strict JSON {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise DatasetValidationError(f"{path}: expected a JSON object")
    return value


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise DatasetValidationError(f"cannot read {path}: {exc}") from exc
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            raise DatasetValidationError(f"{path}: line {line_number} is blank")
        try:
            row = strict_json_loads(line)
        except StrictJSONError as exc:
            raise DatasetValidationError(
                f"{path}: line {line_number} is not strict JSON: {exc}"
            ) from exc
        if not isinstance(row, dict):
            raise DatasetValidationError(f"{path}: line {line_number} must be an object")
        rows.append(row)
    return rows


def _check_file_entry(
    base_dir: Path,
    entries: dict[str, Any],
    split: str,
    *,
    label: str,
) -> Path:
    entry = entries.get(split)
    if not isinstance(entry, dict):
        raise DatasetValidationError(f"{label}: missing entry for {split}")
    filename = f"{split}.jsonl" if label == "dataset" else f"{split}_manifest.jsonl"
    path = base_dir / filename
    if not path.is_file():
        raise DatasetValidationError(f"{label}: file does not exist: {path}")
    actual_sha = _sha256_file(path)
    if actual_sha != entry.get("sha256"):
        raise DatasetValidationError(
            f"{label} {split}: SHA-256 mismatch, expected {entry.get('sha256')}, got {actual_sha}"
        )
    if path.stat().st_size != entry.get("bytes"):
        raise DatasetValidationError(f"{label} {split}: byte size mismatch")
    return path


def validate_persisted_dataset(
    *,
    dataset_dir: Path,
    manifest_dir: Path,
) -> dict[str, Any]:
    """Verify both byte hashes and semantic dataset invariants."""

    dataset_index = _load_strict_json(dataset_dir / "sha256_manifest.json")
    manifest_index = _load_strict_json(manifest_dir / "sha256_manifest.json")
    if dataset_index != manifest_index:
        raise DatasetValidationError("dataset and manifest sha256_manifest.json differ")
    if dataset_index.get("dataset_version") != DATASET_VERSION:
        raise DatasetValidationError(
            f"unexpected dataset version: {dataset_index.get('dataset_version')}"
        )

    dataset_entries = dataset_index.get("dataset_files")
    manifest_entries = dataset_index.get("manifest_files")
    if not isinstance(dataset_entries, dict) or not isinstance(manifest_entries, dict):
        raise DatasetValidationError("sha256 manifest lacks dataset_files or manifest_files")

    dataset_paths = {
        split: _check_file_entry(dataset_dir, dataset_entries, split, label="dataset")
        for split in SPLITS
    }
    manifest_paths = {
        split: _check_file_entry(manifest_dir, manifest_entries, split, label="manifest")
        for split in SPLITS
    }

    all_rows: list[dict[str, Any]] = []
    split_counts: dict[str, int] = {}
    for split, path in dataset_paths.items():
        rows = _load_jsonl(path)
        expected_rows = dataset_entries[split].get("rows")
        if len(rows) != expected_rows:
            raise DatasetValidationError(
                f"dataset {split}: expected {expected_rows} rows, got {len(rows)}"
            )
        for row in rows:
            if row.get("split") != split:
                raise DatasetValidationError(
                    f"dataset {split}: row {row.get('sample_id')} has mismatched split"
                )
        all_rows.extend(rows)
        split_counts[split] = len(rows)

    try:
        validate_final_records(all_rows)
    except DatasetBuildError as exc:
        raise DatasetValidationError(f"semantic validation failed: {exc}") from exc

    manifest_match_count = 0
    for split, rows_path in dataset_paths.items():
        rows = _load_jsonl(rows_path)
        manifest_rows = _load_jsonl(manifest_paths[split])
        expected_rows = manifest_entries[split].get("rows")
        if len(manifest_rows) != expected_rows or len(manifest_rows) != len(rows):
            raise DatasetValidationError(f"manifest {split}: row count mismatch")
        expected = {row["sample_id"]: manifest_record(row) for row in rows}
        actual_ids: set[str] = set()
        for manifest_row in manifest_rows:
            sample_id = manifest_row.get("sample_id")
            if not isinstance(sample_id, str) or sample_id in actual_ids:
                raise DatasetValidationError(
                    f"manifest {split}: duplicate or invalid sample_id {sample_id!r}"
                )
            actual_ids.add(sample_id)
            if manifest_row != expected.get(sample_id):
                raise DatasetValidationError(f"manifest {split}: record mismatch for {sample_id!r}")
            manifest_match_count += 1
        if actual_ids != set(expected):
            raise DatasetValidationError(f"manifest {split}: sample_id set mismatch")

    group_sizes = Counter(row["group_id"] for row in all_rows)
    return {
        "schema_version": 1,
        "ok": True,
        "dataset_version": DATASET_VERSION,
        "rows": len(all_rows),
        "groups": len(group_sizes),
        "max_rows_in_group": max(group_sizes.values()),
        "split_counts": split_counts,
        "manifest_records_verified": manifest_match_count,
        "dataset_file_hashes_verified": len(dataset_paths),
        "manifest_file_hashes_verified": len(manifest_paths),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--manifest-dir", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        report = validate_persisted_dataset(
            dataset_dir=args.dataset_dir,
            manifest_dir=args.manifest_dir,
        )
    except (DatasetValidationError, OSError, ValueError) as exc:
        parser.exit(1, f"error: {exc}\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
