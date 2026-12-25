"""Reference-free SimPO training with optional NLL anchor (Step 3B).

Loss (Meng et al., 2024):
    r(x, y) = (beta / |y|) * sum_{t in y} log pi_theta(y_t | x, y_<t)
    L_SimPO = -log sigmoid(r(x, y_w) - r(x, y_l) - gamma)
    L       = L_SimPO + sft_weight * (- (1 / |y_w|) * sum_{t in y_w} log pi_theta(y_wt | x, y_w<t))

Uses selected-token lm_head so prompt tokens (~95% of sequence) never materialize
full [B, L, V] logits, matching ``training.distill_student``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import random
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from training.encoding import (
    TEACHER_PROMPT_VERSION,
    EncodingError,
    extract_token_ids,
)
from training.prompting import build_prompt_messages


class SimPOTrainingError(RuntimeError):
    """Raised when SimPO inputs, pairs, or loss computation are invalid."""


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(4 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def encode_pair_side(
    tokenizer: Any,
    row: dict[str, Any],
    assistant_text: str,
    *,
    max_length: int,
) -> tuple[list[int], list[int]]:
    """Encode one (prompt, assistant_text) pair with exact prompt masking."""

    original_history = list(row.get("history") or [])
    last_len = 0
    for history_length in range(len(original_history), -1, -1):
        candidate = dict(row)
        candidate["history"] = original_history[-history_length:] if history_length else []
        messages = build_prompt_messages(candidate, ())
        prompt_ids = extract_token_ids(
            tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        )
        full_messages = [*messages, {"role": "assistant", "content": assistant_text}]
        full_ids = extract_token_ids(
            tokenizer.apply_chat_template(
                full_messages,
                tokenize=True,
                add_generation_prompt=False,
                enable_thinking=False,
            )
        )
        if full_ids[: len(prompt_ids)] != prompt_ids:
            raise EncodingError(
                f"prompt is not a token prefix of full conversation: {row.get('sample_id')}"
            )
        last_len = len(full_ids)
        if len(full_ids) <= max_length and len(full_ids) > len(prompt_ids):
            labels = list(full_ids)
            labels[: len(prompt_ids)] = [-100] * len(prompt_ids)
            return list(full_ids), labels
    raise EncodingError(
        f"pair side exceeds max_length or has empty assistant response: "
        f"{row.get('sample_id')} len={last_len} max_length={max_length}"
    )


def compute_sequence_avg_logp(
    model: Any,
    input_ids: Any,
    attention_mask: Any,
    labels: Any,
    *,
    vocab_size: int | None = None,
) -> Any:
    """Compute per-sample length-normalized mean log-probability on valid tokens."""

    import torch
    import torch.nn.functional as F
    from peft import PeftModel

    base = model
    while hasattr(base, "module"):
        base = base.module
    causal = base.get_base_model() if isinstance(base, PeftModel) else base

    shift_labels = labels[:, 1:]
    valid_mask = shift_labels != -100
    target_tokens = shift_labels[valid_mask]
    counts = valid_mask.sum(dim=-1)
    if bool((counts == 0).any().item()):
        raise SimPOTrainingError("batch contains a sequence with zero supervised response tokens")

    if hasattr(causal, "model") and hasattr(causal, "get_output_embeddings"):
        hidden = causal.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
        ).last_hidden_state
        hidden_valid = hidden[:, :-1, :][valid_mask]
        logits_valid = causal.get_output_embeddings()(hidden_valid)
    else:
        full_logits = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
        ).logits
        logits_valid = full_logits[:, :-1, :][valid_mask]

    if vocab_size is not None:
        logits_valid = logits_valid[..., :vocab_size]
    log_probs = F.log_softmax(logits_valid.float(), dim=-1)
    token_logp = log_probs.gather(dim=-1, index=target_tokens.unsqueeze(-1)).squeeze(-1)

    batch_size = input_ids.size(0)
    batch_indices = torch.arange(batch_size, device=input_ids.device).repeat_interleave(counts)
    seq_logp_sum = torch.zeros(batch_size, device=input_ids.device, dtype=torch.float32)
    seq_logp_sum.index_add_(0, batch_indices, token_logp)
    return seq_logp_sum / counts.to(torch.float32)


def simpo_objective(
    chosen_avg_logp: Any,
    rejected_avg_logp: Any,
    *,
    beta: float = 2.0,
    gamma: float = 0.5,
    sft_weight: float = 0.1,
) -> tuple[Any, dict[str, float]]:
    """Compute reference-free SimPO loss + optional chosen NLL anchor."""

    import torch.nn.functional as F

    reward_diff = beta * (chosen_avg_logp - rejected_avg_logp)
    margin = reward_diff - gamma
    simpo_loss = -F.logsigmoid(margin).mean()
    nll_loss = -chosen_avg_logp.mean()
    total_loss = simpo_loss + sft_weight * nll_loss
    metrics = {
        "simpo_loss": float(simpo_loss.detach().item()),
        "nll_loss": float(nll_loss.detach().item()),
        "chosen_avg_logp": float(chosen_avg_logp.detach().mean().item()),
        "rejected_avg_logp": float(rejected_avg_logp.detach().mean().item()),
        "reward_margin": float(reward_diff.detach().mean().item()),
        "reward_accuracy": float(
            (chosen_avg_logp.detach() > rejected_avg_logp.detach()).float().mean().item()
        ),
    }
    return total_loss, metrics


def _pad_side(
    items: list[tuple[list[int], list[int]]],
    pad_token_id: int,
    device: Any,
) -> tuple[Any, Any, Any]:
    import torch

    width = max(len(ids) for ids, _ in items)
    size = len(items)
    input_ids = torch.full((size, width), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((size, width), dtype=torch.long)
    labels = torch.full((size, width), -100, dtype=torch.long)
    for idx, (ids, lbl) in enumerate(items):
        length = len(ids)
        input_ids[idx, :length] = torch.tensor(ids, dtype=torch.long)
        attention_mask[idx, :length] = 1
        labels[idx, :length] = torch.tensor(lbl, dtype=torch.long)
    return input_ids.to(device), attention_mask.to(device), labels.to(device)


def _load_pairs(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise SimPOTrainingError(f"{path}:{line_number}: expected object")
            rows.append(row)
    if not rows:
        raise SimPOTrainingError(f"pairs file is empty: {path}")
    return rows


def train_simpo(args: argparse.Namespace) -> dict[str, Any]:
    import torch
    import transformers
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

    from training.fast_attention import enable_fast_gqa_sdpa

    if not torch.cuda.is_available():
        raise SimPOTrainingError("CUDA is unavailable")
    if args.boundary_oversample < 1:
        raise SimPOTrainingError("--boundary-oversample must be >= 1")
    if not (args.init_adapter_path / "adapter_config.json").is_file():
        raise SimPOTrainingError(f"adapter_config.json missing in {args.init_adapter_path}")

    started_utc = datetime.now(UTC).isoformat()
    started = time.perf_counter()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    raw_pairs = _load_pairs(args.pairs_path)
    encoded_pairs: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    kind_counts_raw: Counter[str] = Counter()
    kind_counts_used: Counter[str] = Counter()

    for row in raw_pairs:
        try:
            chosen_ids, chosen_labels = encode_pair_side(
                tokenizer, row, str(row["chosen"]), max_length=args.max_length
            )
            rejected_ids, rejected_labels = encode_pair_side(
                tokenizer, row, str(row["rejected"]), max_length=args.max_length
            )
        except EncodingError as exc:
            skipped.append({"sample_id": row.get("sample_id"), "reason": str(exc)})
            continue
        if chosen_ids == rejected_ids:
            skipped.append({"sample_id": row.get("sample_id"), "reason": "identical_token_ids"})
            continue
        gold_kind = str(row.get("gold_kind") or "unknown")
        kind_counts_raw[gold_kind] += 1
        item = {
            "sample_id": str(row["sample_id"]),
            "gold_kind": gold_kind,
            "chosen_ids": chosen_ids,
            "chosen_labels": chosen_labels,
            "rejected_ids": rejected_ids,
            "rejected_labels": rejected_labels,
        }
        repeat = args.boundary_oversample if gold_kind in ("clarify", "reject") else 1
        for _ in range(repeat):
            encoded_pairs.append(item)
            kind_counts_used[gold_kind] += 1

    if not encoded_pairs:
        raise SimPOTrainingError("no valid encoded SimPO pairs")

    device = torch.device("cuda:0")
    base_model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map="cuda:0",
        low_cpu_mem_usage=True,
        attn_implementation="sdpa",
    )
    base_model.config.use_cache = False
    model = PeftModel.from_pretrained(base_model, str(args.init_adapter_path), is_trainable=True)
    if args.gradient_checkpointing:
        model.enable_input_require_grads()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if not args.disable_fast_sdpa:
        enable_fast_gqa_sdpa()

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    vocab_size = int(base_model.config.vocab_size)
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
        fused=True,
    )

    micro_bs = args.batch_size
    grad_accum = args.gradient_accumulation_steps
    micro_per_epoch = math.ceil(len(encoded_pairs) / micro_bs)
    steps_per_epoch = math.ceil(micro_per_epoch / grad_accum)
    total_steps = max(1, steps_per_epoch * args.epochs)
    warmup_steps = max(1, round(total_steps * args.warmup_ratio)) if args.warmup_ratio > 0 else 0
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    torch.cuda.reset_peak_memory_stats()
    model.train()
    rng = random.Random(args.seed)
    log_history: list[dict[str, Any]] = []
    global_step = 0
    optimizer.zero_grad(set_to_none=True)

    accum_loss = 0.0
    accum_simpo = 0.0
    accum_nll = 0.0
    accum_margin = 0.0
    accum_acc = 0.0
    accum_c_lp = 0.0
    accum_r_lp = 0.0
    accum_count = 0

    for epoch in range(1, args.epochs + 1):
        indices = list(range(len(encoded_pairs)))
        rng.shuffle(indices)
        micro_batches = [indices[i : i + micro_bs] for i in range(0, len(indices), micro_bs)]
        for mb_idx, batch_indices in enumerate(micro_batches):
            batch = [encoded_pairs[i] for i in batch_indices]
            c_in, c_mask, c_lbl = _pad_side(
                [(b["chosen_ids"], b["chosen_labels"]) for b in batch],
                tokenizer.pad_token_id,
                device,
            )
            r_in, r_mask, r_lbl = _pad_side(
                [(b["rejected_ids"], b["rejected_labels"]) for b in batch],
                tokenizer.pad_token_id,
                device,
            )

            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                c_avg_logp = compute_sequence_avg_logp(
                    model, c_in, c_mask, c_lbl, vocab_size=vocab_size
                )
                r_avg_logp = compute_sequence_avg_logp(
                    model, r_in, r_mask, r_lbl, vocab_size=vocab_size
                )
                loss, metrics = simpo_objective(
                    c_avg_logp,
                    r_avg_logp,
                    beta=args.beta,
                    gamma=args.gamma,
                    sft_weight=args.sft_weight,
                )

            scaled_loss = loss / grad_accum
            scaled_loss.backward()

            accum_loss += float(loss.detach().item())
            accum_simpo += metrics["simpo_loss"]
            accum_nll += metrics["nll_loss"]
            accum_margin += metrics["reward_margin"]
            accum_acc += metrics["reward_accuracy"]
            accum_c_lp += metrics["chosen_avg_logp"]
            accum_r_lp += metrics["rejected_avg_logp"]
            accum_count += 1

            is_step = ((mb_idx + 1) % grad_accum == 0) or (mb_idx + 1 == len(micro_batches))
            if is_step:
                torch.nn.utils.clip_grad_norm_(trainable_params, args.max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if (
                    global_step % args.logging_steps == 0
                    or global_step == total_steps
                    or global_step == 1
                ):
                    entry = {
                        "step": global_step,
                        "total_steps": total_steps,
                        "epoch": epoch,
                        "lr": scheduler.get_last_lr()[0],
                        "loss": round(accum_loss / accum_count, 5),
                        "simpo_loss": round(accum_simpo / accum_count, 5),
                        "nll_loss": round(accum_nll / accum_count, 5),
                        "reward_margin": round(accum_margin / accum_count, 5),
                        "reward_accuracy": round(accum_acc / accum_count, 4),
                        "chosen_avg_logp": round(accum_c_lp / accum_count, 5),
                        "rejected_avg_logp": round(accum_r_lp / accum_count, 5),
                    }
                    log_history.append(entry)
                    print(json.dumps(entry, ensure_ascii=False), flush=True)
                accum_loss = accum_simpo = accum_nll = accum_margin = 0.0
                accum_acc = accum_c_lp = accum_r_lp = 0.0
                accum_count = 0

    output_dir = args.output_dir
    save_dir = output_dir / "final_adapter"
    save_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(save_dir))
    tokenizer.save_pretrained(str(save_dir))

    weight_files = sorted(
        p for p in save_dir.iterdir() if p.is_file() and p.suffix in (".safetensors", ".json")
    )
    run_config = {
        "schema_version": 1,
        "stage": "step3b_simpo_training",
        "prompt_version": TEACHER_PROMPT_VERSION,
        "started_at_utc": started_utc,
        "finished_at_utc": datetime.now(UTC).isoformat(),
        "model_path": str(args.model_path),
        "init_adapter_path": str(args.init_adapter_path),
        "pairs_path": str(args.pairs_path),
        "pairs_sha256": _sha256_file(args.pairs_path),
        "raw_pairs": len(raw_pairs),
        "encoded_unique_pairs": sum(kind_counts_raw.values()),
        "encoded_pairs_with_oversample": len(encoded_pairs),
        "skipped_pairs": len(skipped),
        "boundary_oversample": args.boundary_oversample,
        "kind_counts_raw": dict(sorted(kind_counts_raw.items())),
        "kind_counts_used": dict(sorted(kind_counts_used.items())),
        "training": {
            "beta": args.beta,
            "gamma": args.gamma,
            "sft_weight": args.sft_weight,
            "learning_rate": args.learning_rate,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "gradient_accumulation_steps": args.gradient_accumulation_steps,
            "effective_batch_size": args.batch_size * args.gradient_accumulation_steps,
            "total_steps": total_steps,
            "warmup_ratio": args.warmup_ratio,
            "warmup_steps": warmup_steps,
            "weight_decay": args.weight_decay,
            "max_grad_norm": args.max_grad_norm,
            "max_length": args.max_length,
            "seed": args.seed,
            "trainable_parameters": sum(p.numel() for p in trainable_params),
        },
        "runtime": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "gpu": torch.cuda.get_device_name(0),
            "elapsed_seconds": time.perf_counter() - started,
            "gpu_peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
            "gpu_peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
        },
        "saved_model_dir": str(save_dir),
        "saved_file_sha256": {p.name: _sha256_file(p) for p in weight_files},
    }
    _write_json(output_dir / "training_run_config.json", run_config)
    _write_json(output_dir / "trainer_log_history.json", {"history": log_history})
    if skipped:
        _write_json(output_dir / "skipped_pairs.json", {"count": len(skipped), "rows": skipped})
    return run_config


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--init-adapter-path", type=Path, required=True)
    parser.add_argument("--pairs-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--beta", type=float, default=2.0)
    parser.add_argument("--gamma", type=float, default=0.5)
    parser.add_argument("--sft-weight", type=float, default=0.1)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=4)
    parser.add_argument("--boundary-oversample", type=int, default=1)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=20261224)
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--disable-fast-sdpa", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        report = train_simpo(args)
    except (SimPOTrainingError, EncodingError, OSError, ValueError, RuntimeError) as exc:
        parser.exit(2, f"error: {exc}\n")
    summary = {
        "saved_model_dir": report["saved_model_dir"],
        "total_steps": report["training"]["total_steps"],
        "encoded_pairs_with_oversample": report["encoded_pairs_with_oversample"],
        "elapsed_seconds": round(report["runtime"]["elapsed_seconds"], 2),
        "gpu_peak_allocated_gib": round(
            report["runtime"]["gpu_peak_allocated_bytes"] / (1024**3), 3
        ),
    }
    print("SIMPO_RUN_SUMMARY " + json.dumps(summary, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
