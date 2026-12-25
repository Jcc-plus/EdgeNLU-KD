from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from training.kd_loss import (  # noqa: E402
    KDLossError,
    bucket_kl_per_token,
    student_bucket_log_probs,
    teacher_bucket_log_probs,
    whitebox_topk_kd_loss,
)
from training.logits_cache import LogitsCache, LogitsCacheError, StudentCollator  # noqa: E402


def _make_teacher_tensors(
    batch_rows: int,
    seq_len: int,
    vocab_size: int,
    top_k: int,
    *,
    temp: float,
    seed: int,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Create random SFT batch + exact offline teacher Top-K + FP32 tail cache."""

    g = torch.Generator().manual_seed(seed)
    logits = torch.randn((batch_rows, seq_len, vocab_size), generator=g) * 4.0
    labels = torch.randint(1, vocab_size, (batch_rows, seq_len), generator=g)
    prompt_cut = seq_len // 2
    labels[:, :prompt_cut] = -100
    # Add some right padding to mimic variable-length sequences.
    labels[0, -3:] = -100

    shift_logits = logits[:, :-1, :].float()
    shift_labels = labels[:, 1:]
    valid = shift_labels != -100
    t_logp = torch.log_softmax(shift_logits[valid] / temp, dim=-1)
    topk_logp, topk_ids = torch.topk(t_logp, k=top_k, dim=-1)
    topk_mask = torch.zeros_like(t_logp, dtype=torch.bool)
    topk_mask.scatter_(dim=-1, index=topk_ids, value=True)
    tail_logp = torch.logsumexp(t_logp.masked_fill(topk_mask, float("-inf")), dim=-1, keepdim=True)

    target_ids = shift_labels[valid].to(torch.int32)
    return (
        logits,
        labels,
        target_ids,
        topk_ids.to(torch.int32),
        topk_logp.to(torch.float16),
        tail_logp.to(torch.float32),
    )


@pytest.mark.parametrize("mode", ["forward_kl", "reverse_kl"])
@pytest.mark.parametrize("temp", [1.0, 2.0])
def test_bucket_kl_is_lower_bound_of_full_vocab_kl(mode: str, temp: float) -> None:
    torch.manual_seed(7)
    n, v, k = 24, 400, 16
    s_logits = torch.randn(n, v, dtype=torch.float32) * 3.0
    t_logits = torch.randn(n, v, dtype=torch.float32) * 3.0

    t_logp_full = torch.log_softmax(t_logits / temp, dim=-1)
    t_p_full = t_logp_full.exp()
    topk_logp, topk_ids = torch.topk(t_logp_full, k=k, dim=-1)
    mask = torch.zeros_like(t_logp_full, dtype=torch.bool)
    mask.scatter_(1, topk_ids, True)
    tail_logp = torch.logsumexp(t_logp_full.masked_fill(~mask, float("-inf")), dim=-1, keepdim=True)

    # Cast teacher topk_logp to FP16 exactly as offline cache does.
    topk_logp_fp16 = topk_logp.to(torch.float16)
    tail_logp_fp32 = tail_logp.float()

    log_p_s, p_s = student_bucket_log_probs(s_logits, topk_ids, temp=temp)
    log_p_t, p_t = teacher_bucket_log_probs(topk_logp_fp16, tail_logp_fp32)
    kl_bucket = bucket_kl_per_token(log_p_t, p_t, log_p_s, p_s, mode=mode)

    # Full-vocab KL using the same FP32 student log_softmax distribution.
    s_logp_full = torch.log_softmax(s_logits / temp, dim=-1)
    s_p_full = s_logp_full.exp()
    if mode == "forward_kl":
        kl_full = (t_p_full * (t_logp_full - s_logp_full)).sum(dim=-1)
    else:
        kl_full = (s_p_full * (s_logp_full - t_logp_full)).sum(dim=-1)

    # FP16 rounding of topk_logp perturbs KL by <~1e-3; allow small numeric slack.
    assert torch.all(kl_bucket <= kl_full + 2e-3), (
        f"data processing inequality violated: max excess {(kl_bucket - kl_full).max().item():.6f}"
    )
    # Bucket KL should still be reasonably close to full KL (informative top-k).
    assert float(kl_bucket.mean()) >= 0.0


def test_skew_kl_properties_and_bounds() -> None:
    torch.manual_seed(11)
    n, v, k = 12, 300, 20
    s_logits = torch.randn(n, v)
    t_logits = torch.randn(n, v) * 2
    t_logp = torch.log_softmax(t_logits / 2.0, dim=-1)
    topk_logp, topk_ids = torch.topk(t_logp, k, dim=-1)
    # Exact tail logsumexp to keep mass exact:
    tail_logp = torch.log1p(-topk_logp.exp().sum(dim=-1, keepdim=True))

    log_p_s, p_s = student_bucket_log_probs(s_logits, topk_ids, temp=2.0)
    log_p_t, p_t = teacher_bucket_log_probs(topk_logp, tail_logp)

    kl_rev = bucket_kl_per_token(log_p_t, p_t, log_p_s, p_s, mode="reverse_kl")
    kl_skew_small = bucket_kl_per_token(log_p_t, p_t, log_p_s, p_s, mode="skew_kl", skew_lam=1e-3)
    # As lambda -> 0, P_mix -> P_T, so Skew Reverse KL -> Reverse KL.
    assert torch.allclose(kl_rev, kl_skew_small, atol=2e-2, rtol=5e-2)
    assert torch.all(kl_skew_small >= -1e-5)

    with pytest.raises((KDLossError, ValueError)):
        whitebox_topk_kd_loss(
            s_logits[:, None, :],
            torch.zeros((n, 2), dtype=torch.long),
            topk_ids,
            topk_logp,
            tail_logp,
            mode="skew_kl",
            skew_lam=0.0,
        )


def test_alpha_endpoints_and_gradients() -> None:
    logits, labels, target_ids, topk_ids, topk_logp, tail_logp = _make_teacher_tensors(
        4, 30, 200, 16, temp=2.0, seed=42
    )
    logits_param = logits.clone().requires_grad_(True)

    total_1, ce_1, kd_1 = whitebox_topk_kd_loss(
        logits_param,
        labels,
        topk_ids,
        topk_logp,
        tail_logp,
        teacher_target_ids=target_ids,
        temp=2.0,
        alpha=1.0,
        mode="reverse_kl",
    )
    assert torch.isclose(total_1, kd_1, atol=1e-6)

    total_0, ce_0, kd_0 = whitebox_topk_kd_loss(
        logits_param,
        labels,
        topk_ids,
        topk_logp,
        tail_logp,
        teacher_target_ids=target_ids,
        temp=2.0,
        alpha=0.0,
        mode="reverse_kl",
    )
    assert torch.isclose(total_0, ce_0, atol=1e-6)
    assert torch.isclose(kd_1, kd_0, atol=1e-5)  # alpha must not alter kd magnitude

    total_half, ce_h, kd_h = whitebox_topk_kd_loss(
        logits_param,
        labels,
        topk_ids,
        topk_logp,
        tail_logp,
        teacher_target_ids=target_ids,
        temp=2.0,
        alpha=0.5,
        mode="forward_kl",
    )
    assert torch.isclose(total_half, 0.5 * ce_h + 0.5 * kd_h, atol=1e-6)
    total_half.backward()
    assert logits_param.grad is not None
    grad_valid = logits_param.grad[:, :-1, :][labels[:, 1:] != -100]
    assert torch.isfinite(grad_valid).all()


def test_strict_target_alignment_rejects_mismatch_and_empty() -> None:
    logits, labels, target_ids, topk_ids, topk_logp, tail_logp = _make_teacher_tensors(
        4, 30, 200, 16, temp=2.0, seed=99
    )
    bad_target = target_ids.clone()
    bad_target[0] = (bad_target[0] + 1) % 199 + 1
    with pytest.raises(KDLossError, match="alignment mismatch"):
        whitebox_topk_kd_loss(
            logits,
            labels,
            topk_ids,
            topk_logp,
            tail_logp,
            teacher_target_ids=bad_target,
        )

    empty_labels = torch.full_like(labels, -100)
    with pytest.raises(KDLossError, match="zero supervised target tokens"):
        whitebox_topk_kd_loss(
            logits,
            empty_labels,
            topk_ids[:0],
            topk_logp[:0],
            tail_logp[:0],
        )


def test_student_temp_scaling_applied_once() -> None:
    """Student logits are divided by temp exactly once before full softmax."""
    log_p_s, p_s = student_bucket_log_probs(
        torch.tensor([[0.0, -1.0]]), torch.tensor([[0, 1]]), temp=2.0
    )
    expected = torch.log_softmax(torch.tensor([0.0, -1.0]) / 2.0, dim=0)
    assert math.isclose(log_p_s[0, 0].item(), expected[0].item(), rel_tol=1e-5)
    assert math.isclose(log_p_s[0, 1].item(), expected[1].item(), rel_tol=1e-5)
    # Tail bucket for 2-token vocab where both tokens are in top-k is ~0 mass:
    assert torch.isfinite(p_s).all()


def _build_synthetic_cache_dir(
    tmp_path: Path,
    samples: list[tuple[str, list[int]]],
    *,
    top_k: int = 4,
    vocab_size: int = 60,
    temp: float = 2.0,
) -> Path:
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    g = np.random.default_rng(123)
    shards = []
    # Split across 2 shards to verify cross-shard sample_id lookup.
    splits = [samples[: len(samples) // 2], samples[len(samples) // 2 :]]
    for shard_idx, chunk in enumerate(splits):
        lengths = np.asarray([len(t) for _, t in chunk], dtype=np.int32)
        offsets = np.zeros(len(chunk) + 1, dtype=np.int64)
        offsets[1:] = np.cumsum(lengths, dtype=np.int64)
        n_tok = int(offsets[-1])
        target_ids = np.asarray([t for _, ts in chunk for t in ts], dtype=np.int32)
        raw = g.normal(size=(max(n_tok, 1), vocab_size)) * 3.0
        raw = raw[:n_tok]
        topk_ids = np.argsort(-raw, axis=-1)[:, :top_k].astype(np.int32)
        probs = np.exp(raw / temp) / np.exp(raw / temp).sum(axis=-1, keepdims=True)
        topk_logp = np.log(np.take_along_axis(probs, topk_ids, axis=-1)).astype(np.float16)
        tail_p = np.clip(
            1.0 - np.exp(topk_logp.astype(np.float32)).sum(axis=-1, keepdims=True), 1e-8, 1.0
        )
        tail_logp = np.log(tail_p).astype(np.float32)
        assert target_ids.shape[0] == n_tok

        filename = f"shard_{shard_idx:04d}.npz"
        np.savez(
            cache_dir / filename,
            sample_ids=np.asarray([sid for sid, _ in chunk], dtype="U"),
            lengths=lengths,
            offsets=offsets,
            target_ids=target_ids,
            topk_ids=topk_ids,
            topk_logp=topk_logp,
            tail_logp=tail_logp,
        )
        sha = hashlib.sha256((cache_dir / filename).read_bytes()).hexdigest()
        shards.append(
            {
                "filename": filename,
                "samples": len(chunk),
                "tokens": n_tok,
                "sha256": sha,
            }
        )

    train_file = tmp_path / "train.jsonl"
    train_file.write_text(
        "".join(
            json.dumps({"sample_id": sid, "split": "train", "target": ts}) + "\n"
            for sid, ts in samples
        ),
        encoding="utf-8",
    )
    manifest = {
        "schema_version": 1,
        "top_k": top_k,
        "vocab_size": vocab_size,
        "temperature": temp,
        "prompt_version": "teacher_sft_zero_shot_v1",
        "total_samples": len(samples),
        "total_tokens": sum(len(ts) for _, ts in samples),
        "train_data_sha256": hashlib.sha256(train_file.read_bytes()).hexdigest(),
        "shards": shards,
    }
    (cache_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return cache_dir


def test_cache_loading_collator_and_shuffle_alignment(tmp_path: Path) -> None:
    # 12 samples with varying prompt lengths (masked -100) and target lengths.
    samples: list[tuple[str, list[int]]] = []
    encoded: list[dict[str, object]] = []
    for i in range(12):
        prompt = [100 + j for j in range(5 + (i % 7))]
        target = [10 + ((i * 3 + j) % 40) for j in range(2 + (i % 5))]
        samples.append((f"s{i:02d}", target))
        encoded.append(
            {
                "sample_id": f"s{i:02d}",
                "input_ids": prompt + target,
                "labels": [-100] * len(prompt) + target,
            }
        )

    cache_dir = _build_synthetic_cache_dir(tmp_path, samples)
    cache = LogitsCache(cache_dir, verify_hashes=True)
    info = cache.validate_training_alignment(
        encoded, train_data_path=tmp_path / "train.jsonl", expected_temp=2.0
    )
    assert info["verified_samples"] == 12
    assert info["all_target_ids_exact_match"] is True

    # Simulate Trainer shuffling batches across epochs and right-padding with collator.
    rng = np.random.default_rng(2026)
    collator = StudentCollator(pad_token_id=999, include_teacher=True)
    for _epoch in range(5):
        order = list(range(len(encoded)))
        rng.shuffle(order)
        for start in range(0, len(order), 3):
            feats = []
            for idx in order[start : start + 3]:
                rec = encoded[idx]
                c = cache.get(str(rec["sample_id"]))
                feats.append(
                    {
                        "input_ids": rec["input_ids"],
                        "labels": rec["labels"],
                        "teacher_target_ids": torch.from_numpy(c.target_ids).long(),
                        "teacher_topk_ids": torch.from_numpy(c.topk_ids).long(),
                        "teacher_topk_logp": torch.from_numpy(c.topk_logp),
                        "teacher_tail_logp": torch.from_numpy(c.tail_logp),
                    }
                )
            batch = collator(feats)
            # Feed into real loss on random student logits and verify strict alignment passes.
            bsz, width = batch["input_ids"].shape
            torch.manual_seed(start + _epoch)
            logits = torch.randn(bsz, width, 60)
            whitebox_topk_kd_loss(
                logits,
                batch["labels"],
                batch["teacher_topk_ids"],
                batch["teacher_topk_logp"],
                batch["teacher_tail_logp"],
                teacher_target_ids=batch["teacher_target_ids"],
                temp=2.0,
                mode="reverse_kl",
            )

    # Corrupt labels on one sample -> 100% pre-check must catch it.
    bad_encoded = copy.deepcopy(encoded)
    bad_encoded[3]["labels"] = list(bad_encoded[3]["labels"])[:-1] + [55]  # type: ignore[index]
    with pytest.raises(LogitsCacheError, match="100% pre-check failed"):
        cache.validate_training_alignment(
            bad_encoded, train_data_path=tmp_path / "train.jsonl", expected_temp=2.0
        )

    # Temperature mismatch must fail fast.
    with pytest.raises(LogitsCacheError, match="temperature"):
        cache.validate_training_alignment(
            encoded, train_data_path=tmp_path / "train.jsonl", expected_temp=1.0
        )

    # Full-file SHA mismatch (without subset permission) must fail fast.
    with pytest.raises(LogitsCacheError, match="SHA-256"):
        other_train = tmp_path / "other_train.jsonl"
        other_train.write_text('{"sample_id": "s00", "split": "train"}\n', encoding="utf-8")
        cache.validate_training_alignment(encoded, train_data_path=other_train, expected_temp=2.0)


def test_full_vocab_kl_reference_matches_unbucketed_direct_kl() -> None:
    """Extra sanity check that student_bucket_log_probs equals full softmax gathered."""
    torch.manual_seed(3)
    logits = torch.randn(5, 50) * 5
    ids = torch.randint(0, 50, (5, 8))
    # Make sure IDs distinct not required for log_p_s gather, just check values:
    log_p_s, p_s = student_bucket_log_probs(logits, ids, temp=2.0)
    ref_logp = torch.log_softmax(logits / 2.0, dim=-1).gather(1, ids)
    assert torch.allclose(log_p_s[:, :-1], ref_logp, atol=1e-6)
    assert torch.allclose(p_s.sum(dim=-1), torch.ones(5), atol=1e-5)


def test_fast_gqa_sdpa_matches_reference_on_cpu() -> None:
    import math
    from types import SimpleNamespace

    from training.fast_attention import fast_gqa_sdpa_forward

    torch.manual_seed(5)
    b, h, kv_h, groups, seq_len, d = 2, 6, 2, 3, 5, 8
    q = torch.randn(b, h, seq_len, d)
    k = torch.randn(b, kv_h, seq_len, d)
    v = torch.randn(b, kv_h, seq_len, d)
    module = SimpleNamespace(num_key_value_groups=groups, is_causal=True, training=False)

    # Reference eager attention with explicit KV repeat and float mask.
    kr = k.repeat_interleave(groups, dim=1)
    vr = v.repeat_interleave(groups, dim=1)
    pos = torch.arange(seq_len)
    allow = pos[None, :] <= pos[:, None]
    fmask = torch.zeros((1, 1, seq_len, seq_len)).masked_fill(~allow[None, None], float("-inf"))
    scores = (q @ kr.transpose(-1, -2)) / math.sqrt(d) + fmask
    ref = (torch.softmax(scores, dim=-1) @ vr).transpose(1, 2).contiguous()

    out, weights = fast_gqa_sdpa_forward(module, q, k, v, fmask)
    assert weights is None
    assert out.shape == ref.shape
    assert torch.allclose(out, ref, atol=1e-5, rtol=1e-4)

    # Decode-like case: q_length == 1 with cache KV length 5 and no mask must NOT
    # drop later cached keys (is_causal must be False for q_length == 1).
    q1 = q[:, :, :1, :]
    ref_decode = (
        (torch.softmax((q1 @ kr.transpose(-1, -2)) / math.sqrt(d), dim=-1) @ vr)
        .transpose(1, 2)
        .contiguous()
    )
    out_decode, _ = fast_gqa_sdpa_forward(module, q1, k, v, None, is_causal=True)
    assert torch.allclose(out_decode, ref_decode, atol=1e-5, rtol=1e-4)
