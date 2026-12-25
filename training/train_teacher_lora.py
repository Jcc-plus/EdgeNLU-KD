"""Train the Qwen2.5-7B-Instruct teacher with BF16 LoRA on Train only."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch
import transformers
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)

from training.encoding import (
    PROMPT_VERSION,
    TEACHER_PROMPT_VERSION,
    EncodingError,
    encode_sft_example,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TRAIN_DATA = PROJECT_ROOT / "artifacts" / "datasets" / "edge_nlu_v1" / "train.jsonl"


class TeacherTrainingError(RuntimeError):
    """Raised when teacher data, prompt rendering, or configuration is invalid."""


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(4 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _load_train_rows(path: Path, *, limit: int | None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                raise TeacherTrainingError(f"{path}:{line_number}: blank line")
            row = json.loads(line)
            if not isinstance(row, dict):
                raise TeacherTrainingError(f"{path}:{line_number}: expected object")
            rows.append(row)
    if not rows:
        raise TeacherTrainingError("training data is empty")
    non_train = [row.get("sample_id") for row in rows if row.get("split") != "train"]
    if non_train:
        raise TeacherTrainingError(
            f"teacher training is Train-only; non-train rows: {non_train[:5]}"
        )
    return rows[:limit] if limit is not None else rows


def _encode_example(
    tokenizer: Any,
    row: dict[str, Any],
    *,
    max_length: int,
) -> tuple[list[int], list[int], int]:
    try:
        return encode_sft_example(tokenizer, row, max_length=max_length)
    except EncodingError as exc:
        raise TeacherTrainingError(str(exc)) from exc


@dataclass
class SupervisedCollator:
    pad_token_id: int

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
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def train_teacher(args: argparse.Namespace) -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise TeacherTrainingError("CUDA is unavailable")
    rows = _load_train_rows(args.train_data, limit=args.limit)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    started = time.perf_counter()
    encoded_records: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    prompt_lengths: list[int] = []
    total_lengths: list[int] = []
    for row in rows:
        try:
            input_ids, labels, prompt_length = _encode_example(
                tokenizer,
                row,
                max_length=args.max_length,
            )
        except TeacherTrainingError as exc:
            skipped.append({"sample_id": row["sample_id"], "reason": str(exc)})
            continue
        encoded_records.append(
            {
                "sample_id": row["sample_id"],
                "input_ids": input_ids,
                "labels": labels,
            }
        )
        prompt_lengths.append(prompt_length)
        total_lengths.append(len(input_ids))
    if not encoded_records:
        raise TeacherTrainingError("no training examples survived tokenization")
    dataset = Dataset.from_list(encoded_records)
    tokenizer_seconds = time.perf_counter() - started

    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        local_files_only=True,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        attn_implementation="sdpa",
    ).to("cuda:0")
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    lora_config = LoraConfig(
        r=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )
    model = get_peft_model(model, lora_config)
    trainable_params = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    total_params = sum(parameter.numel() for parameter in model.parameters())

    args.output_dir.mkdir(parents=True, exist_ok=True)
    run_config = {
        "schema_version": 1,
        "prompt_version": TEACHER_PROMPT_VERSION,
        "shared_prompt_base": PROMPT_VERSION,
        "started_at_utc": datetime.now(UTC).isoformat(),
        "model_path": str(args.model_path),
        "model_snapshot_sha256": (
            _sha256_file(args.model_path / "modelscope_snapshot.json")
            if (args.model_path / "modelscope_snapshot.json").is_file()
            else None
        ),
        "train_data": str(args.train_data),
        "train_data_sha256": _sha256_file(args.train_data),
        "source_rows": len(rows),
        "encoded_rows": len(encoded_records),
        "skipped_rows": len(skipped),
        "max_length": args.max_length,
        "prompt_tokens": {
            "min": min(prompt_lengths),
            "max": max(prompt_lengths),
            "mean": sum(prompt_lengths) / len(prompt_lengths),
        },
        "total_tokens": {
            "min": min(total_lengths),
            "max": max(total_lengths),
            "mean": sum(total_lengths) / len(total_lengths),
        },
        "tokenizer_seconds": tokenizer_seconds,
        "lora": {
            "rank": args.lora_rank,
            "alpha": args.lora_alpha,
            "dropout": args.lora_dropout,
            "target_modules": list(lora_config.target_modules),
            "trainable_parameters": trainable_params,
            "total_parameters": total_params,
            "trainable_percent": 100.0 * trainable_params / total_params,
        },
        "training": {
            "batch_size": args.batch_size,
            "gradient_accumulation_steps": args.gradient_accumulation_steps,
            "epochs": args.epochs,
            "max_steps": args.max_steps,
            "effective_max_steps": args.max_steps if args.max_steps > 0 else -1,
            "learning_rate": args.learning_rate,
            "warmup_ratio": args.warmup_ratio,
            "weight_decay": args.weight_decay,
            "max_grad_norm": args.max_grad_norm,
            "optim": "adamw_torch_fused",
            "seed": args.seed,
            "limit": args.limit,
        },
        "runtime": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "gpu": torch.cuda.get_device_name(0),
        },
    }
    _write_json(args.output_dir / "training_run_config.json", run_config)
    if skipped:
        (args.output_dir / "skipped_rows.json").write_text(
            json.dumps(skipped, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
            newline="\n",
        )

    if args.max_steps > 0:
        estimated_total_steps = args.max_steps
    else:
        steps_per_epoch = math.ceil(
            len(encoded_records) / (args.batch_size * args.gradient_accumulation_steps)
        )
        estimated_total_steps = math.ceil(steps_per_epoch * args.epochs)
    warmup_steps = max(1, round(estimated_total_steps * args.warmup_ratio))
    run_config["training"]["warmup_steps"] = warmup_steps

    training_args = TrainingArguments(
        output_dir=str(args.output_dir / "checkpoints"),
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps if args.max_steps > 0 else -1,
        learning_rate=args.learning_rate,
        warmup_steps=warmup_steps,
        weight_decay=args.weight_decay,
        max_grad_norm=args.max_grad_norm,
        lr_scheduler_type="cosine",
        optim="adamw_torch_fused",
        bf16=True,
        tf32=True,
        logging_strategy="steps",
        logging_steps=args.logging_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=2,
        report_to="none",
        remove_unused_columns=False,
        dataloader_num_workers=2,
        seed=args.seed,
        data_seed=args.seed,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=SupervisedCollator(tokenizer.pad_token_id),
        processing_class=tokenizer,
    )
    train_result = trainer.train(
        resume_from_checkpoint=str(args.resume_from_checkpoint)
        if args.resume_from_checkpoint
        else None
    )
    final_adapter = args.output_dir / "final_adapter"
    trainer.save_model(str(final_adapter))
    tokenizer.save_pretrained(final_adapter)
    run_config["finished_at_utc"] = datetime.now(UTC).isoformat()
    run_config["train_metrics"] = train_result.metrics
    run_config["gpu_peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
    run_config["gpu_peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
    run_config["total_elapsed_seconds"] = time.perf_counter() - started
    _write_json(args.output_dir / "training_run_config.json", run_config)
    return run_config


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--train-data", type=Path, default=DEFAULT_TRAIN_DATA)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=16)
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--save-steps", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20261224)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--resume-from-checkpoint", type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        result = train_teacher(args)
    except (TeacherTrainingError, OSError, ValueError) as exc:
        parser.exit(2, f"error: {exc}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
