"""In-memory Top-K + Tail logits cache loader, alignment verifier, and collator.

The full 10k cache is ~130 MiB on disk, so loading it into RAM once eliminates
per-step ``.npz`` zip decompression and guarantees zero file-IO jitter during
gradient accumulation. Alignment is enforced three ways:
1. Startup check of every training sample's cached ``target_ids`` against the
   ground-truth encoding produced by ``training.encoding.encode_sft_example``;
2. Every ``__getitem__`` slice is taken by exact ``sample_id`` lookup;
3. Every micro-batch re-checks ``shift_labels[valid_mask] == cached_target_ids``
   inside ``whitebox_topk_kd_loss``.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from training.kd_loss import SUPPORTED_KD_MODES


class LogitsCacheError(RuntimeError):
    """Raised when cache files, hashes, or sample alignment fail validation."""


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(4 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass
class CachedTeacherExample:
    target_ids: np.ndarray
    topk_ids: np.ndarray
    topk_logp: np.ndarray
    tail_logp: np.ndarray


class LogitsCache:
    """Concatenated in-memory view of all shards with exact sample_id spans."""

    def __init__(self, cache_dir: Path, *, verify_hashes: bool = True) -> None:
        self.cache_dir = Path(cache_dir)
        manifest_path = self.cache_dir / "manifest.json"
        if not manifest_path.is_file():
            raise LogitsCacheError(f"missing manifest.json in {self.cache_dir}")
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if self.manifest.get("schema_version") != 1:
            raise LogitsCacheError("unsupported cache schema_version")

        self.k = int(self.manifest["top_k"])
        self.vocab_size = int(self.manifest["vocab_size"])
        self.temperature = float(self.manifest["temperature"])
        self.prompt_version = str(self.manifest["prompt_version"])

        target_parts: list[np.ndarray] = []
        topk_id_parts: list[np.ndarray] = []
        topk_logp_parts: list[np.ndarray] = []
        tail_logp_parts: list[np.ndarray] = []

        id_to_span: dict[str, tuple[int, int]] = {}
        cursor = 0
        for shard_info in self.manifest["shards"]:
            shard_path = self.cache_dir / shard_info["filename"]
            if not shard_path.is_file():
                raise LogitsCacheError(f"missing shard {shard_path}")
            if verify_hashes:
                actual_sha = _sha256_file(shard_path)
                if actual_sha != shard_info["sha256"]:
                    raise LogitsCacheError(f"SHA-256 mismatch for {shard_path}")

            with np.load(shard_path, allow_pickle=False) as data:
                sample_ids = [str(s) for s in data["sample_ids"].tolist()]
                offsets = data["offsets"]
                target_ids = np.array(data["target_ids"], dtype=np.int32, copy=True)
                topk_ids = np.array(data["topk_ids"], dtype=np.int32, copy=True)
                topk_logp = np.array(data["topk_logp"], dtype=np.float16, copy=True)
                tail_logp = np.array(data["tail_logp"], dtype=np.float32, copy=True)

            n_tok = int(target_ids.shape[0])
            if len(sample_ids) + 1 != len(offsets):
                raise LogitsCacheError(f"offsets length mismatch in {shard_path}")
            if int(offsets[0]) != 0 or int(offsets[-1]) != n_tok:
                raise LogitsCacheError(f"offset bounds invalid in {shard_path}")
            if topk_ids.shape != (n_tok, self.k) or topk_logp.shape != (n_tok, self.k):
                raise LogitsCacheError(f"topk shape mismatch in {shard_path}")
            if tail_logp.shape != (n_tok, 1):
                raise LogitsCacheError(f"tail_logp shape mismatch in {shard_path}")
            if not np.isfinite(topk_logp).all() or not np.isfinite(tail_logp).all():
                raise LogitsCacheError(f"non-finite log-prob values in {shard_path}")

            for row_idx, sample_id in enumerate(sample_ids):
                if sample_id in id_to_span:
                    raise LogitsCacheError(f"duplicate sample_id in cache: {sample_id}")
                start_global = cursor + int(offsets[row_idx])
                end_global = cursor + int(offsets[row_idx + 1])
                id_to_span[sample_id] = (start_global, end_global)

            target_parts.append(target_ids)
            topk_id_parts.append(topk_ids)
            topk_logp_parts.append(topk_logp)
            tail_logp_parts.append(tail_logp)
            cursor += n_tok

        if cursor == 0:
            raise LogitsCacheError("cache contains zero tokens")

        self.target_ids = np.concatenate(target_parts, axis=0)
        self.topk_ids = np.concatenate(topk_id_parts, axis=0)
        self.topk_logp = np.concatenate(topk_logp_parts, axis=0)
        self.tail_logp = np.concatenate(tail_logp_parts, axis=0)
        self.id_to_span = id_to_span
        self.total_samples = len(id_to_span)
        self.total_tokens = int(cursor)

        if int(self.manifest.get("total_samples", -1)) != self.total_samples:
            raise LogitsCacheError("manifest total_samples does not match concatenated samples")
        if int(self.manifest.get("total_tokens", -1)) != self.total_tokens:
            raise LogitsCacheError("manifest total_tokens does not match concatenated tokens")

    def get(self, sample_id: str) -> CachedTeacherExample:
        span = self.id_to_span.get(sample_id)
        if span is None:
            raise LogitsCacheError(f"sample_id missing from cache: {sample_id}")
        start, end = span
        return CachedTeacherExample(
            target_ids=self.target_ids[start:end],
            topk_ids=self.topk_ids[start:end],
            topk_logp=self.topk_logp[start:end],
            tail_logp=self.tail_logp[start:end],
        )

    def validate_training_alignment(
        self,
        encoded_records: list[dict[str, Any]],
        *,
        train_data_path: Path,
        expected_temp: float,
        allow_subset: bool = False,
    ) -> dict[str, Any]:
        """Verify hash/temperature gates and 100% of target token sequences."""

        if abs(self.temperature - float(expected_temp)) > 1e-9:
            raise LogitsCacheError(
                f"training temp={expected_temp} != cache manifest temperature={self.temperature}; "
                "KD temperature must match extraction temperature"
            )
        train_sha = _sha256_file(Path(train_data_path))
        cache_train_sha = self.manifest.get("train_data_sha256")
        if not allow_subset:
            if cache_train_sha != train_sha:
                raise LogitsCacheError(
                    "train_data SHA-256 does not match cache manifest "
                    f"({train_sha} != {cache_train_sha}). "
                    "Use --allow-cache-subset only for smoke subsets."
                )
            if len(encoded_records) != self.total_samples:
                raise LogitsCacheError(
                    f"formal KD requires full cache coverage: encoded={len(encoded_records)} "
                    f"vs cache total_samples={self.total_samples}"
                )

        target_lengths: list[int] = []
        seen: set[str] = set()
        for record in encoded_records:
            sample_id = str(record["sample_id"])
            if sample_id in seen:
                raise LogitsCacheError(f"duplicate encoded sample_id: {sample_id}")
            seen.add(sample_id)
            span = self.id_to_span.get(sample_id)
            if span is None:
                raise LogitsCacheError(f"encoded sample_id not found in cache: {sample_id}")
            start, end = span
            cached_target = self.target_ids[start:end]
            expected_target = np.asarray(
                [int(t) for t in record["labels"] if int(t) != -100],
                dtype=np.int32,
            )
            if not np.array_equal(cached_target, expected_target):
                raise LogitsCacheError(
                    f"100% pre-check failed: cached target_ids != student ground-truth labels "
                    f"for sample_id={sample_id}"
                )
            if int(cached_target.size) > 0 and int(cached_target.max()) >= self.vocab_size:
                raise LogitsCacheError(f"target token exceeds cache vocab_size for {sample_id}")
            target_lengths.append(int(cached_target.size))

        if not target_lengths or sum(target_lengths) == 0:
            raise LogitsCacheError("no supervised target tokens found in encoded records")
        return {
            "verified_samples": len(encoded_records),
            "verified_target_tokens": int(sum(target_lengths)),
            "min_target_tokens": int(min(target_lengths)),
            "max_target_tokens": int(max(target_lengths)),
            "mean_target_tokens": float(sum(target_lengths) / len(target_lengths)),
            "train_data_sha256": train_sha,
            "cache_manifest_train_data_sha256": cache_train_sha,
            "subset_mode": bool(allow_subset),
            "all_target_ids_exact_match": True,
        }


class StudentCollator:
    """Right-pad input_ids/labels and concatenate per-sample teacher token rows.

    Teacher tensors are concatenated in the exact feature order of ``features``;
    ``whitebox_topk_kd_loss`` then extracts ``labels[:, 1:] != -100`` in the same
    row-major order and asserts exact token equality.
    """

    def __init__(self, pad_token_id: int, *, include_teacher: bool) -> None:
        self.pad_token_id = int(pad_token_id)
        self.include_teacher = bool(include_teacher)

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        width = max(len(item["input_ids"]) for item in features)
        batch_size = len(features)
        input_ids = torch.full((batch_size, width), self.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((batch_size, width), dtype=torch.long)
        labels = torch.full((batch_size, width), -100, dtype=torch.long)
        for index, item in enumerate(features):
            length = len(item["input_ids"])
            input_ids[index, :length] = torch.tensor(item["input_ids"], dtype=torch.long)
            attention_mask[index, :length] = 1
            labels[index, :length] = torch.tensor(item["labels"], dtype=torch.long)
        batch: dict[str, torch.Tensor] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }
        if self.include_teacher:
            batch["teacher_target_ids"] = torch.cat(
                [item["teacher_target_ids"] for item in features], dim=0
            )
            batch["teacher_topk_ids"] = torch.cat(
                [item["teacher_topk_ids"] for item in features], dim=0
            )
            batch["teacher_topk_logp"] = torch.cat(
                [item["teacher_topk_logp"] for item in features], dim=0
            )
            batch["teacher_tail_logp"] = torch.cat(
                [item["teacher_tail_logp"] for item in features], dim=0
            )
        return batch


def assert_known_kd_mode(mode: str) -> None:
    if mode not in SUPPORTED_KD_MODES:
        raise LogitsCacheError(f"unsupported KD mode: {mode}")
