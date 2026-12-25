from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from training.encoding import EncodingError, canonical_gold_json, encode_sft_example
from training.eval_teacher_admission import evaluate_admission
from training.extract_logits import (
    ExtractionError,
    _check_admission_gate,
    _save_shard_atomic,
    _sha256_file,
    _write_json,
    extract_teacher_topk_tensors,
    verify_cache,
)


class _FakeCharTokenizer:
    """Minimal deterministic tokenizer mimicking Qwen chat-template prefix behavior."""

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        tokenize: bool = True,
        add_generation_prompt: bool = False,
        enable_thinking: bool = False,
    ) -> str | list[int]:
        del enable_thinking
        parts: list[str] = []
        for message in messages:
            parts.append(f"<{message['role']}>{message['content']}</{message['role']}>")
        if add_generation_prompt:
            parts.append("<assistant>")
        rendered = "".join(parts)
        if not tokenize:
            return rendered
        return [ord(ch) % 250 + 1 for ch in rendered]


def test_encode_sft_example_masks_prompt_and_trims_history() -> None:
    tokenizer = _FakeCharTokenizer()
    row = {
        "sample_id": "s_hist",
        "schema_id": "base",
        "query": "打开客厅空调",
        "history": [
            {"role": "user", "content": "你好" * 40},
            {"role": "assistant", "content": "在的" * 40},
            {"role": "user", "content": "帮我看看"},
            {"role": "assistant", "content": "好的"},
        ],
        "gold": {"intent": "set_ac", "slots": {"room": "客厅", "temperature": "26度"}},
    }
    full_ids, labels, prompt_len = encode_sft_example(tokenizer, row, max_length=3000)
    assert prompt_len > 0
    assert all(token == -100 for token in labels[:prompt_len])
    assert labels[prompt_len:] == full_ids[prompt_len:]

    trimmed_ids, trimmed_labels, trimmed_prompt = encode_sft_example(
        tokenizer, row, max_length=len(full_ids) - 20
    )
    assert len(trimmed_ids) <= len(full_ids) - 20
    assert all(token == -100 for token in trimmed_labels[:trimmed_prompt])

    with pytest.raises(EncodingError):
        encode_sft_example(tokenizer, row, max_length=10)


def test_admission_gate_enforces_prerequisites(tmp_path: Path) -> None:
    with pytest.raises(ExtractionError):
        _check_admission_gate(None, allow_unadmitted_smoke=False, limit=None)

    with pytest.raises(ExtractionError):
        _check_admission_gate(None, allow_unadmitted_smoke=True, limit=None)

    smoke_only, report_sha = _check_admission_gate(None, allow_unadmitted_smoke=True, limit=8)
    assert smoke_only is True
    assert report_sha is None

    rejected_path = tmp_path / "rejected.json"
    rejected_path.write_text(json.dumps({"admitted": False}), encoding="utf-8")
    with pytest.raises(ExtractionError):
        _check_admission_gate(rejected_path, allow_unadmitted_smoke=False, limit=None)

    admitted_path = tmp_path / "admitted.json"
    admitted_path.write_text(json.dumps({"admitted": True}), encoding="utf-8")
    smoke_only, report_sha = _check_admission_gate(
        admitted_path, allow_unadmitted_smoke=False, limit=None
    )
    assert smoke_only is False
    assert report_sha == _sha256_file(admitted_path)


def test_evaluate_admission_checks_all_three_gates(tmp_path: Path) -> None:
    gold_rows: list[dict[str, Any]] = []
    baseline_rows: list[dict[str, Any]] = []
    teacher_ok_rows: list[dict[str, Any]] = []
    teacher_fail_rows: list[dict[str, Any]] = []

    for index in range(20):
        sample_id = f"id_{index:02d}"
        subset = "id" if index < 16 else "boundary"
        gold = (
            {"intent": "set_ac", "slots": {"room": "主卧", "temperature": "26度"}}
            if subset == "id"
            else {"intent": "reject", "slots": {}}
        )
        gold_rows.append(
            {
                "sample_id": sample_id,
                "split": "dev",
                "subset": subset,
                "group_id": f"grp_{index:02d}",
                "schema_id": "base",
                "query": f"测试请求{index}",
                "history": [],
                "gold": gold,
            }
        )
        baseline_rows.append(
            {
                "sample_id": sample_id,
                "raw_output": json.dumps({"intent": "reject", "slots": {}}, ensure_ascii=False),
            }
        )
        teacher_ok_rows.append(
            {
                "sample_id": sample_id,
                "raw_output": canonical_gold_json(gold),
            }
        )
        # Only 1 extra correct sample -> fails +5 pp / McNemar p < 0.05 gate.
        fail_out = (
            canonical_gold_json(gold)
            if index == 0
            else json.dumps({"intent": "reject", "slots": {}})
        )
        teacher_fail_rows.append({"sample_id": sample_id, "raw_output": fail_out})

    def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
        path.write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
            encoding="utf-8",
        )

    dev_path = tmp_path / "dev.jsonl"
    base_pred = tmp_path / "base_pred.jsonl"
    ok_pred = tmp_path / "ok_pred.jsonl"
    fail_pred = tmp_path / "fail_pred.jsonl"
    write_jsonl(dev_path, gold_rows)
    write_jsonl(base_pred, baseline_rows)
    write_jsonl(ok_pred, teacher_ok_rows)
    write_jsonl(fail_pred, teacher_fail_rows)

    from eval.eval_nlu import run_evaluation

    base_report, base_per_sample = run_evaluation(dev_path, base_pred, missing_policy="fail")
    base_report_path = tmp_path / "base_report.json"
    base_per_sample_path = tmp_path / "base_per_sample.jsonl"
    base_report_path.write_text(json.dumps(base_report, ensure_ascii=False), encoding="utf-8")
    write_jsonl(base_per_sample_path, base_per_sample)

    passed = evaluate_admission(
        dev_path=dev_path,
        teacher_predictions_path=ok_pred,
        baseline_report_path=base_report_path,
        baseline_per_sample_path=base_per_sample_path,
        output_dir=tmp_path / "out_pass",
        resamples=200,
        seed=7,
    )
    assert passed["admitted"] is True
    assert all(gate["passed"] for gate in passed["gates"].values())

    failed = evaluate_admission(
        dev_path=dev_path,
        teacher_predictions_path=fail_pred,
        baseline_report_path=base_report_path,
        baseline_per_sample_path=base_per_sample_path,
        output_dir=tmp_path / "out_fail",
        resamples=200,
        seed=7,
    )
    assert failed["admitted"] is False
    assert failed["gates"]["mcnemar_p_lt_005"]["passed"] is False


def test_extract_logits_and_verify_cache_roundtrip(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F

    tokenizer = _FakeCharTokenizer()
    rows = [
        {
            "sample_id": f"tr_{idx}",
            "split": "train",
            "schema_id": "base",
            "query": f"打开主卧空调到{20 + idx}度",
            "history": [],
            "gold": {"intent": "set_ac", "slots": {"room": "主卧", "temperature": f"{20 + idx}度"}},
        }
        for idx in range(2)
    ]
    train_path = tmp_path / "train.jsonl"
    train_path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
        encoding="utf-8",
    )

    encoded = [encode_sft_example(tokenizer, row, max_length=3000) for row in rows]
    vocab_size = 300
    k = 16
    temp = 2.0
    width = max(len(item[0]) for item in encoded)
    labels = torch.full((2, width), -100, dtype=torch.long)
    for idx, (full_ids, row_labels, _) in enumerate(encoded):
        labels[idx, : len(full_ids)] = torch.tensor(row_labels, dtype=torch.long)

    gen = torch.Generator().manual_seed(42)
    teacher_logits = torch.randn((2, width, vocab_size), generator=gen)
    # Inject huge logits in unused padding rows beyond valid_vocab_size=280.
    valid_vocab_size = 280
    teacher_logits[:, :, valid_vocab_size:] = 100.0
    extracted = extract_teacher_topk_tensors(
        teacher_logits, labels, k=k, temp=temp, valid_vocab_size=valid_vocab_size
    )
    assert all(int(item[1].max().item()) < valid_vocab_size for item in extracted)

    # Compare reconstructed (K+1)-bucket KL against exact full-vocab FP32 KL.
    student_logits = torch.randn((2, width, valid_vocab_size), generator=gen)
    shift_t = teacher_logits[:, :-1, :valid_vocab_size].float() / temp
    shift_s = student_logits[:, :-1, :valid_vocab_size].float() / temp
    shift_labels = labels[:, 1:]
    mask = shift_labels != -100
    t_logp_full = F.log_softmax(shift_t[mask], dim=-1)
    s_logp_full = F.log_softmax(shift_s[mask], dim=-1)
    full_fkl = (t_logp_full.exp() * (t_logp_full - s_logp_full)).sum(dim=-1).mean().item()

    topk_ids = torch.cat([item[1] for item in extracted], dim=0).long()
    topk_logp = torch.cat([item[2] for item in extracted], dim=0).float()
    tail_logp = torch.cat([item[3] for item in extracted], dim=0).float()
    log_p_t_bucket = F.log_softmax(torch.cat([topk_logp, tail_logp], dim=-1), dim=-1)
    s_topk = s_logp_full.gather(dim=-1, index=topk_ids)
    s_tail = torch.log1p(-s_topk.exp().sum(dim=-1, keepdim=True).clamp(max=1.0 - 1e-6))
    log_p_s_bucket = torch.cat([s_topk, s_tail], dim=-1)
    bucket_fkl = (
        (log_p_t_bucket.exp() * (log_p_t_bucket - log_p_s_bucket)).sum(dim=-1).mean().item()
    )
    assert math.isfinite(full_fkl) and math.isfinite(bucket_fkl)
    # By data-processing inequality, bucketed KL is <= full KL (up to FP16 rounding).
    assert bucket_fkl <= full_fkl + 1e-3

    cache_dir = tmp_path / "cache"
    shard_path = cache_dir / "shard_0000.npz"
    n_s, n_t = _save_shard_atomic(
        shard_path,
        sample_ids=[row["sample_id"] for row in rows],
        target_chunks=[item[0].numpy() for item in extracted],
        topk_id_chunks=[item[1].numpy() for item in extracted],
        topk_logp_chunks=[item[2].numpy() for item in extracted],
        tail_logp_chunks=[item[3].numpy() for item in extracted],
    )
    _write_json(
        cache_dir / "manifest.json",
        {
            "schema_version": 1,
            "top_k": k,
            "vocab_size": valid_vocab_size,
            "shards": [
                {
                    "filename": "shard_0000.npz",
                    "samples": n_s,
                    "tokens": n_t,
                    "bytes": shard_path.stat().st_size,
                    "sha256": _sha256_file(shard_path),
                }
            ],
        },
    )
    result = verify_cache(
        cache_dir,
        train_data_path=train_path,
        tokenizer=tokenizer,
        max_length=3000,
        spot_check_samples=2,
    )
    assert result["verified"] is True
    assert result["total_samples"] == 2
    assert result["shuffled_spot_checked"] == 2
    assert result["max_mass_error"] < 2e-2
    # Keep numpy imported for clarity in test assertions.
    assert np.isfinite(result["mean_topk_mass"])
