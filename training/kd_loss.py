"""White-box Top-K + Tail Bucket KD losses (Step 3).

Implements docs/03_technical_design.md section 2.2 verbatim semantics:
- Teacher cache stores log-probabilities ALREADY scaled by ``temp`` (from
  ``training.extract_logits``); we never divide teacher logp by ``temp`` again.
- Teacher Top-K (FP16) + Tail (FP32) are concatenated into K+1 buckets and
  re-normalized in log space so bucket probability mass is conserved.
- Student logits are computed over the full vocabulary in FP32 (after optional
  slicing to ``vocab_size``), divided by ``temp``, log-softmaxed over the full
  vocabulary, and gathered at ``topk_ids``; student tail log-prob is
  ``log1p(-sum_topk_prob)`` in log space.
- Hard-label CE is computed in FP32 on supervised output tokens only, and mixed
  with ``kd_loss * temp**2`` using ``alpha``.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

SUPPORTED_KD_MODES = ("forward_kl", "reverse_kl", "skew_kl")


class KDLossError(RuntimeError):
    """Raised when KD inputs, alignment, or numeric values are invalid."""


def _validate_hyperparams(temp: float, alpha: float, mode: str, skew_lam: float) -> None:
    if temp <= 0.0:
        raise KDLossError(f"temp must be positive, got {temp}")
    if not 0.0 <= alpha <= 1.0:
        raise KDLossError(f"alpha must be in [0, 1], got {alpha}")
    if mode not in SUPPORTED_KD_MODES:
        raise KDLossError(f"unknown KD mode: {mode!r}; expected one of {SUPPORTED_KD_MODES}")
    if mode == "skew_kl" and not 0.0 < skew_lam < 1.0:
        raise KDLossError(f"skew_lam must be in (0, 1), got {skew_lam}")


def teacher_bucket_log_probs(
    teacher_topk_logp: torch.Tensor,
    teacher_tail_logp: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (log_p_t, p_t) over K+1 buckets, normalized to unit mass."""

    if teacher_topk_logp.dim() != 2 or teacher_tail_logp.dim() != 2:
        raise KDLossError("teacher_topk_logp and teacher_tail_logp must be 2D tensors")
    if teacher_tail_logp.shape != (teacher_topk_logp.size(0), 1):
        raise KDLossError(
            f"teacher_tail_logp shape {tuple(teacher_tail_logp.shape)} does not match "
            f"topk rows {teacher_topk_logp.size(0)}"
        )
    log_p_t = F.log_softmax(
        torch.cat([teacher_topk_logp.float(), teacher_tail_logp.float()], dim=-1),
        dim=-1,
    )
    return log_p_t, log_p_t.exp()


def student_bucket_log_probs(
    student_valid_logits: torch.Tensor,
    teacher_topk_ids: torch.Tensor,
    *,
    temp: float,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (log_p_s, p_s) over K+1 buckets from full-vocab student logits.

    ``student_valid_logits`` has shape ``[N_valid, V]`` BEFORE temperature scaling.
    """

    if temp <= 0.0:
        raise KDLossError(f"temp must be positive, got {temp}")
    if student_valid_logits.dim() != 2:
        raise KDLossError("student_valid_logits must be [N_valid, V]")
    if teacher_topk_ids.dim() != 2 or teacher_topk_ids.size(0) != student_valid_logits.size(0):
        raise KDLossError(
            f"teacher_topk_ids shape {tuple(teacher_topk_ids.shape)} incompatible with "
            f"student_valid_logits {tuple(student_valid_logits.shape)}"
        )
    if int(teacher_topk_ids.min()) < 0 or int(teacher_topk_ids.max()) >= student_valid_logits.size(
        -1
    ):
        raise KDLossError("teacher_topk_ids contains out-of-vocabulary indices")

    s_valid_logits = student_valid_logits.float() / float(temp)
    s_logp_full = F.log_softmax(s_valid_logits, dim=-1)
    s_logp_topk = s_logp_full.gather(dim=-1, index=teacher_topk_ids.long())
    s_p_topk = s_logp_topk.exp()
    s_sum_topk = s_p_topk.sum(dim=-1, keepdim=True).clamp(max=1.0 - eps)
    s_logp_tail = torch.log1p(-s_sum_topk)
    log_p_s = torch.cat([s_logp_topk, s_logp_tail], dim=-1)
    p_s = torch.cat([s_p_topk, 1.0 - s_sum_topk], dim=-1)
    return log_p_s, p_s


def bucket_kl_per_token(
    log_p_t: torch.Tensor,
    p_t: torch.Tensor,
    log_p_s: torch.Tensor,
    p_s: torch.Tensor,
    *,
    mode: str,
    skew_lam: float = 0.1,
) -> torch.Tensor:
    """Compute per-token KL divergence (in nats) for the requested direction."""

    if mode not in SUPPORTED_KD_MODES:
        raise KDLossError(f"unknown KD mode: {mode!r}")
    if mode == "forward_kl":
        return (p_t * (log_p_t - log_p_s)).sum(dim=-1)
    if mode == "reverse_kl":
        return (p_s * (log_p_s - log_p_t)).sum(dim=-1)
    if not 0.0 < skew_lam < 1.0:
        raise KDLossError(f"skew_lam must be in (0, 1), got {skew_lam}")
    log_p_mix = torch.logaddexp(
        log_p_t + math.log(1.0 - skew_lam),
        log_p_s + math.log(skew_lam),
    )
    return (p_s * (log_p_s - log_p_mix)).sum(dim=-1)


def whitebox_topk_kd_loss_from_valid_logits(
    student_valid_logits: torch.Tensor,
    target_tokens: torch.Tensor,
    teacher_topk_ids: torch.Tensor,
    teacher_topk_logp: torch.Tensor,
    teacher_tail_logp: torch.Tensor,
    *,
    teacher_target_ids: torch.Tensor | None = None,
    temp: float = 2.0,
    alpha: float = 0.5,
    mode: str = "reverse_kl",
    skew_lam: float = 0.1,
    eps: float = 1e-6,
    vocab_size: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute (total_loss, ce_loss, kd_loss) on pre-selected supervised-token logits.

    ``student_valid_logits`` is ``[N_valid, V]`` for the supervised positions in
    exact batch row-major order; ``target_tokens`` is ``[N_valid]`` ground-truth
    token IDs in the same order. Optional ``teacher_target_ids`` is compared with
    strict equality on every micro-batch.
    """

    _validate_hyperparams(temp, alpha, mode, skew_lam)

    if vocab_size is not None:
        if vocab_size <= 0 or vocab_size > student_valid_logits.size(-1):
            raise KDLossError(
                f"vocab_size={vocab_size} out of bounds for student logits "
                f"dim={student_valid_logits.size(-1)}"
            )
        student_valid_logits = student_valid_logits[..., :vocab_size]

    n_valid = int(target_tokens.numel())
    if n_valid == 0:
        raise KDLossError("batch contains zero supervised target tokens")
    if target_tokens.dim() != 1:
        raise KDLossError(f"target_tokens must be 1D, got {tuple(target_tokens.shape)}")
    if teacher_target_ids is not None:
        tt = teacher_target_ids.to(device=target_tokens.device, dtype=target_tokens.dtype)
        if tt.shape != target_tokens.shape or not torch.equal(target_tokens, tt):
            raise KDLossError(
                "target token alignment mismatch between student labels and cached target_ids"
            )
    if int(target_tokens.min()) < 0 or int(target_tokens.max()) >= student_valid_logits.size(-1):
        raise KDLossError("supervised target token exceeds effective vocabulary size")
    if teacher_topk_ids.size(0) != n_valid or teacher_topk_logp.size(0) != n_valid:
        raise KDLossError(
            f"teacher row count mismatch: valid target tokens={n_valid}, "
            f"topk_ids rows={teacher_topk_ids.size(0)}, topk_logp rows={teacher_topk_logp.size(0)}"
        )

    ce_loss = F.cross_entropy(student_valid_logits.float(), target_tokens)

    log_p_s, p_s = student_bucket_log_probs(
        student_valid_logits,
        teacher_topk_ids.to(device=student_valid_logits.device),
        temp=temp,
        eps=eps,
    )
    log_p_t, p_t = teacher_bucket_log_probs(
        teacher_topk_logp.to(device=student_valid_logits.device),
        teacher_tail_logp.to(device=student_valid_logits.device),
    )
    kl = bucket_kl_per_token(log_p_t, p_t, log_p_s, p_s, mode=mode, skew_lam=skew_lam)
    kd_loss = kl.mean() * (float(temp) ** 2)
    total_loss = (1.0 - float(alpha)) * ce_loss + float(alpha) * kd_loss

    if not torch.isfinite(total_loss):
        raise KDLossError(
            f"non-finite loss detected (total={total_loss.item()}, "
            f"ce={ce_loss.item()}, kd={kd_loss.item()})"
        )
    return total_loss, ce_loss.detach(), kd_loss.detach()


def whitebox_topk_kd_loss(
    student_logits: torch.Tensor,
    labels: torch.Tensor,
    teacher_topk_ids: torch.Tensor,
    teacher_topk_logp: torch.Tensor,
    teacher_tail_logp: torch.Tensor,
    *,
    teacher_target_ids: torch.Tensor | None = None,
    temp: float = 2.0,
    alpha: float = 0.5,
    mode: str = "reverse_kl",
    skew_lam: float = 0.1,
    eps: float = 1e-6,
    vocab_size: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compatibility wrapper taking full sequence ``[B, L, V]`` logits + labels."""

    _validate_hyperparams(temp, alpha, mode, skew_lam)
    shift_logits = student_logits[:, :-1, :]
    shift_labels = labels[:, 1:]
    valid_mask = shift_labels != -100
    return whitebox_topk_kd_loss_from_valid_logits(
        shift_logits[valid_mask],
        shift_labels[valid_mask],
        teacher_topk_ids,
        teacher_topk_logp,
        teacher_tail_logp,
        teacher_target_ids=teacher_target_ids,
        temp=temp,
        alpha=alpha,
        mode=mode,
        skew_lam=skew_lam,
        eps=eps,
        vocab_size=vocab_size,
    )
