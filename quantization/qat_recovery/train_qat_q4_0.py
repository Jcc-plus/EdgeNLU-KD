"""Q4_0 block-32 STE QAT recovery and matched-step FP16 control trainer (Step 4B).

Starts BOTH runs from the exact same merged mother model (``mother_05b_best_merged``),
with identical Train data order, seed, learning rate, batch size, and step count.
The ONLY difference between ``--mode qat_q4_0`` and ``--mode fp16_control`` is
wrapping the 168 transformer projection layers in ``Q40Linear``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import random
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from training.encoding import TEACHER_PROMPT_VERSION, EncodingError, encode_sft_example

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TRAIN_DATA = PROJECT_ROOT / "artifacts" / "datasets" / "edge_nlu_v1" / "train.jsonl"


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


def _load_train_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("split") != "train":
                raise ValueError(f"{path}:{line_number}: non-Train split={row.get('split')!r}")
            rows.append(row)
    if not rows:
        raise ValueError("train data is empty")
    return rows


def train_recovery(args: argparse.Namespace) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

    from quantization.qat_recovery.fake_quant_q4_0 import (
        replace_linears_with_q4_0,
        unwrap_q4_0_linears,
    )
    from training.fast_attention import enable_fast_gqa_sdpa

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")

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

    rows = _load_train_rows(args.train_data)
    rng = random.Random(args.seed)
    rows = list(rows)
    rng.shuffle(rows)
    # Only encode enough rows for max_steps * eff_bs (+ small margin) to save startup time.
    eff_bs = args.batch_size * args.gradient_accumulation_steps
    needed = min(len(rows), args.max_steps * eff_bs + 64)
    encoded: list[tuple[list[int], list[int]]] = []
    skipped = 0
    for row in rows:
        if len(encoded) >= needed:
            break
        try:
            input_ids, labels, _ = encode_sft_example(tokenizer, row, max_length=args.max_length)
        except EncodingError:
            skipped += 1
            continue
        encoded.append((input_ids, labels))
    if len(encoded) < args.batch_size:
        raise ValueError("insufficient encoded rows for recovery training")

    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map="cuda:0",
        low_cpu_mem_usage=True,
        attn_implementation="sdpa",
    )
    model.config.use_cache = False
    enable_fast_gqa_sdpa()

    replaced_layers: list[str] = []
    if args.mode == "qat_q4_0":
        replaced_layers = replace_linears_with_q4_0(model)
        if not replaced_layers:
            raise RuntimeError("no Linear layers replaced by Q40Linear")
        print(f"Replaced {len(replaced_layers)} Linear layers with Q40Linear", flush=True)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
        fused=True,
    )
    warmup_steps = max(1, round(args.max_steps * args.warmup_ratio)) if args.warmup_ratio > 0 else 0
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=args.max_steps,
    )
    vocab_size = int(model.config.vocab_size)
    torch.cuda.reset_peak_memory_stats()
    model.train()

    log_history: list[dict[str, Any]] = []
    cursor = 0
    pad_id = tokenizer.pad_token_id
    for step in range(1, args.max_steps + 1):
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(args.gradient_accumulation_steps):
            batch = []
            for _ in range(args.batch_size):
                batch.append(encoded[cursor % len(encoded)])
                cursor += 1
            width = max(len(ids) for ids, _ in batch)
            input_ids = torch.full((len(batch), width), pad_id, dtype=torch.long)
            attention_mask = torch.zeros((len(batch), width), dtype=torch.long)
            labels = torch.full((len(batch), width), -100, dtype=torch.long)
            for idx, (ids, lbl) in enumerate(batch):
                length = len(ids)
                input_ids[idx, :length] = torch.tensor(ids, dtype=torch.long)
                attention_mask[idx, :length] = 1
                labels[idx, :length] = torch.tensor(lbl, dtype=torch.long)
            input_ids = input_ids.to("cuda:0")
            attention_mask = attention_mask.to("cuda:0")
            labels = labels.to("cuda:0")

            valid_mask = labels[:, 1:] != -100
            target_tokens = labels[:, 1:][valid_mask]
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                hidden = model.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    use_cache=False,
                ).last_hidden_state
                hidden_valid = hidden[:, :-1, :][valid_mask]
                logits_valid = model.get_output_embeddings()(hidden_valid)
                loss = F.cross_entropy(logits_valid[..., :vocab_size].float(), target_tokens)
            (loss / args.gradient_accumulation_steps).backward()
            step_loss += float(loss.detach().item()) / args.gradient_accumulation_steps

        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm))
        optimizer.step()
        scheduler.step()

        if step % args.logging_steps == 0 or step == 1 or step == args.max_steps:
            entry = {
                "step": step,
                "max_steps": args.max_steps,
                "loss": round(step_loss, 6),
                "grad_norm": round(grad_norm, 4),
                "lr": scheduler.get_last_lr()[0],
            }
            log_history.append(entry)
            print(json.dumps(entry, ensure_ascii=False), flush=True)

    unwrapped_count = 0
    if args.mode == "qat_q4_0":
        unwrapped_count = unwrap_q4_0_linears(model)

    save_dir = args.output_dir / "final_model"
    save_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(save_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(save_dir))

    saved_files = sorted(
        p for p in save_dir.iterdir() if p.is_file() and p.suffix in (".safetensors", ".json")
    )
    report = {
        "schema_version": 1,
        "stage": "step4b_qat_recovery",
        "mode": args.mode,
        "prompt_version": TEACHER_PROMPT_VERSION,
        "started_at_utc": started_utc,
        "finished_at_utc": datetime.now(UTC).isoformat(),
        "model_path": str(args.model_path),
        "train_data": str(args.train_data),
        "train_data_sha256": _sha256_file(args.train_data),
        "encoded_pool": len(encoded),
        "skipped_rows": skipped,
        "replaced_q4_0_layers": len(replaced_layers),
        "unwrapped_q4_0_layers": unwrapped_count,
        "training": {
            "max_steps": args.max_steps,
            "batch_size": args.batch_size,
            "gradient_accumulation_steps": args.gradient_accumulation_steps,
            "effective_batch_size": eff_bs,
            "learning_rate": args.learning_rate,
            "warmup_ratio": args.warmup_ratio,
            "warmup_steps": warmup_steps,
            "weight_decay": args.weight_decay,
            "max_grad_norm": args.max_grad_norm,
            "max_length": args.max_length,
            "seed": args.seed,
            "total_samples_seen": args.max_steps * eff_bs,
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
        "final_loss": log_history[-1]["loss"] if log_history else None,
        "saved_model_dir": str(save_dir),
        "saved_file_sha256": {p.name: _sha256_file(p) for p in saved_files},
    }
    _write_json(args.output_dir / "training_run_config.json", report)
    _write_json(args.output_dir / "trainer_log_history.json", {"history": log_history})
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["qat_q4_0", "fp16_control"], required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--train-data", type=Path, default=DEFAULT_TRAIN_DATA)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--logging-steps", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20261224)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        report = train_recovery(args)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(2, f"error: {exc}\n")
    summary = {
        "mode": report["mode"],
        "max_steps": report["training"]["max_steps"],
        "replaced_q4_0_layers": report["replaced_q4_0_layers"],
        "final_loss": report["final_loss"],
        "elapsed_seconds": round(report["runtime"]["elapsed_seconds"], 2),
        "saved_model_dir": report["saved_model_dir"],
    }
    print("RECOVERY_RUN_SUMMARY " + json.dumps(summary, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
