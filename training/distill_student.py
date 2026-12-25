"""Unified Qwen2.5-0.5B student trainer for SFT and Top-K + Tail KD (Step 3).

Supports controlled comparisons:
- ``--mode sft --finetune-type lora``   -> LoRA SFT candidate
- ``--mode sft --finetune-type full``   -> Full SFT candidate
- ``--mode forward_kl``                 -> Forward-KL KD candidate
- ``--mode reverse_kl``                 -> Reverse-KL KD candidate
- ``--mode skew_kl``                    -> Skew-KL (P1 optional, non-P0-selection)

All modes share ``training.encoding.encode_sft_example`` and identical data
sampling / batching settings, differing only in the training objective and
parameter-efficient wrapper explicitly selected.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import random
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
import transformers
from peft import LoraConfig, PeftModel, get_peft_model
from torch.utils.data import Dataset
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
from training.fast_attention import enable_fast_gqa_sdpa
from training.kd_loss import (
    KDLossError,
    whitebox_topk_kd_loss_from_valid_logits,
)
from training.logits_cache import LogitsCache, LogitsCacheError, StudentCollator

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TRAIN_DATA = PROJECT_ROOT / "artifacts" / "datasets" / "edge_nlu_v1" / "train.jsonl"
DEFAULT_CACHE_DIR = Path("/root/rivermind-data/kd_cache/teacher_e1_top64_t2_v1")
LORA_TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


class StudentTrainingError(RuntimeError):
    """Raised when student configuration or data prerequisites are invalid."""


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(4 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(
        json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    tmp_path.replace(path)


def _load_train_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                raise StudentTrainingError(f"{path}:{line_number}: blank line")
            row = json.loads(line)
            if not isinstance(row, dict):
                raise StudentTrainingError(f"{path}:{line_number}: expected object")
            rows.append(row)
    if not rows:
        raise StudentTrainingError("training data is empty")
    non_train = [row.get("sample_id") for row in rows if row.get("split") != "train"]
    if non_train:
        raise StudentTrainingError(
            f"student training is Train-only; non-train rows found: {non_train[:5]}"
        )
    return rows


class StudentDataset(Dataset):
    """Lightweight in-memory dataset avoiding Arrow round-trips of Top-K lists."""

    def __init__(
        self,
        encoded_records: list[dict[str, Any]],
        cache: LogitsCache | None,
    ) -> None:
        self.encoded_records = encoded_records
        self.cache = cache

    def __len__(self) -> int:
        return len(self.encoded_records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        record = self.encoded_records[index]
        item: dict[str, Any] = {
            "sample_id": record["sample_id"],
            "input_ids": record["input_ids"],
            "labels": record["labels"],
        }
        if self.cache is not None:
            cached = self.cache.get(record["sample_id"])
            item["teacher_target_ids"] = torch.from_numpy(cached.target_ids.astype("int64")).long()
            item["teacher_topk_ids"] = torch.from_numpy(cached.topk_ids.astype("int64")).long()
            item["teacher_topk_logp"] = torch.from_numpy(cached.topk_logp)
            item["teacher_tail_logp"] = torch.from_numpy(cached.tail_logp)
        return item


class StudentTrainer(Trainer):
    """Trainer computing FP32 CE + Top-K/Tail KD on supervised output tokens."""

    def __init__(
        self,
        *args: Any,
        objective: str,
        kd_mode: str,
        kd_temp: float,
        kd_alpha: float,
        skew_lam: float,
        vocab_size: int,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.objective = objective
        self.kd_mode = kd_mode
        self.kd_temp = float(kd_temp)
        self.kd_alpha = float(kd_alpha)
        self.skew_lam = float(skew_lam)
        self.vocab_size = int(vocab_size)
        self._window_ce_sum = 0.0
        self._window_kd_sum = 0.0
        self._window_count = 0

    def compute_loss(
        self,
        model: Any,
        inputs: dict[str, torch.Tensor],
        return_outputs: bool = False,
        num_items_in_batch: Any = None,
    ) -> Any:
        labels = inputs["labels"]
        input_ids = inputs["input_ids"]
        attention_mask = inputs["attention_mask"]

        # Compute lm_head ONLY on supervised answer positions. Prompt positions
        # (labels == -100, ~95% of tokens) never contribute to CE or KD, so this
        # avoids materializing [B, L, V] full-sequence logits while keeping
        # gradients mathematically identical.
        base = model
        while hasattr(base, "module"):
            base = base.module
        causal = base.get_base_model() if isinstance(base, PeftModel) else base
        valid_mask = labels[:, 1:] != -100
        target_tokens = labels[:, 1:][valid_mask]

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

        if self.objective == "sft":
            if int(target_tokens.numel()) == 0:
                raise StudentTrainingError("batch has zero supervised tokens")
            shift_slice = logits_valid[..., : self.vocab_size].float()
            ce_loss = F.cross_entropy(shift_slice, target_tokens)
            loss = ce_loss
            kd_loss_det = None
            ce_loss_det = ce_loss.detach()
        else:
            loss, ce_loss_det, kd_loss_det = whitebox_topk_kd_loss_from_valid_logits(
                logits_valid,
                target_tokens,
                inputs["teacher_topk_ids"],
                inputs["teacher_topk_logp"],
                inputs["teacher_tail_logp"],
                teacher_target_ids=inputs["teacher_target_ids"],
                temp=self.kd_temp,
                alpha=self.kd_alpha,
                mode=self.kd_mode,
                skew_lam=self.skew_lam,
                vocab_size=self.vocab_size,
            )

        self._window_ce_sum += float(ce_loss_det.item())
        self._window_count += 1
        if kd_loss_det is not None:
            self._window_kd_sum += float(kd_loss_det.item())

        return (loss, {"valid_logits": logits_valid}) if return_outputs else loss

    def log(self, logs: dict[str, float], *args: Any, **kwargs: Any) -> None:
        if self._window_count > 0:
            logs = dict(logs)
            logs["ce_loss_raw"] = round(self._window_ce_sum / self._window_count, 6)
            if self.objective != "sft":
                logs["kd_loss_raw"] = round(self._window_kd_sum / self._window_count, 6)
            self._window_ce_sum = 0.0
            self._window_kd_sum = 0.0
            self._window_count = 0
        return super().log(logs, *args, **kwargs)


def train_student(args: argparse.Namespace) -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise StudentTrainingError("CUDA is unavailable")
    if args.mode not in ("sft", "forward_kl", "reverse_kl", "skew_kl"):
        raise StudentTrainingError(f"unsupported mode: {args.mode}")
    if args.finetune_type not in ("lora", "full"):
        raise StudentTrainingError(f"unsupported finetune_type: {args.finetune_type}")
    if args.epochs <= 0:
        raise StudentTrainingError("epochs must be positive")

    learning_rate = (
        float(args.learning_rate)
        if args.learning_rate is not None
        else (1e-4 if args.finetune_type == "lora" else 2e-5)
    )
    started_utc = datetime.now(UTC).isoformat()
    started = time.perf_counter()
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    rows = _load_train_rows(args.train_data)
    total_source_rows = len(rows)
    if args.shuffle_subset and args.limit is not None:
        rng = random.Random(args.seed)
        rows = list(rows)
        rng.shuffle(rows)
    if args.limit is not None:
        rows = rows[: args.limit]

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    encoded_records: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    prompt_lengths: list[int] = []
    total_lengths: list[int] = []
    for row in rows:
        try:
            input_ids, labels, prompt_length = encode_sft_example(
                tokenizer, row, max_length=args.max_length
            )
        except EncodingError as exc:
            skipped.append({"sample_id": row["sample_id"], "reason": str(exc)})
            continue
        encoded_records.append(
            {
                "sample_id": str(row["sample_id"]),
                "input_ids": input_ids,
                "labels": labels,
            }
        )
        prompt_lengths.append(prompt_length)
        total_lengths.append(len(input_ids))
    if not encoded_records:
        raise StudentTrainingError("no training examples survived tokenization")

    cache: LogitsCache | None = None
    alignment_info: dict[str, Any] = {"required": args.mode != "sft"}
    if args.mode != "sft":
        if args.cache_dir is None:
            raise StudentTrainingError("--cache-dir is required for KD modes")
        cache = LogitsCache(args.cache_dir, verify_hashes=not args.skip_cache_hash_check)
        try:
            alignment_info = cache.validate_training_alignment(
                encoded_records,
                train_data_path=args.train_data,
                expected_temp=args.temp,
                allow_subset=args.allow_cache_subset
                or args.limit is not None
                or args.max_steps > 0,
            )
        except LogitsCacheError as exc:
            raise StudentTrainingError(str(exc)) from exc
        alignment_info["required"] = True
        vocab_size = int(cache.vocab_size)
        if cache.prompt_version != TEACHER_PROMPT_VERSION:
            raise StudentTrainingError(
                f"cache prompt_version {cache.prompt_version} != {TEACHER_PROMPT_VERSION}"
            )
    else:
        vocab_size = 0  # filled from model config below

    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        local_files_only=True,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        attn_implementation="sdpa",
    ).to("cuda:0")
    model.config.use_cache = False
    model_vocab_size = int(model.config.vocab_size)
    if vocab_size == 0:
        vocab_size = model_vocab_size
    if model_vocab_size < vocab_size:
        raise StudentTrainingError(
            f"student model vocab_size={model_vocab_size} < required KD vocab_size={vocab_size}"
        )
    if len(tokenizer) > model_vocab_size:
        raise StudentTrainingError(
            f"tokenizer length {len(tokenizer)} exceeds model vocab_size={model_vocab_size}"
        )

    if args.finetune_type == "lora":
        lora_config = LoraConfig(
            r=args.lora_rank,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=list(LORA_TARGET_MODULES),
        )
        model = get_peft_model(model, lora_config)
        if args.gradient_checkpointing:
            model.enable_input_require_grads()
    else:
        lora_config = None

    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    if not args.disable_fast_sdpa:
        enable_fast_gqa_sdpa()

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.max_steps > 0:
        estimated_total_steps = args.max_steps
    else:
        steps_per_epoch = math.ceil(
            len(encoded_records) / (args.batch_size * args.gradient_accumulation_steps)
        )
        estimated_total_steps = max(1, math.ceil(steps_per_epoch * args.epochs))
    warmup_steps = (
        max(1, round(estimated_total_steps * args.warmup_ratio)) if args.warmup_ratio > 0 else 0
    )

    smoke_only = bool(
        args.limit is not None
        or args.max_steps > 0
        or (args.mode != "sft" and (args.allow_cache_subset or (args.epochs < 1.0)))
    )

    run_config: dict[str, Any] = {
        "schema_version": 1,
        "stage": "step3_student_training",
        "smoke_only": smoke_only,
        "objective": args.mode,
        "kd_mode": args.mode if args.mode != "sft" else None,
        "finetune_type": args.finetune_type,
        "prompt_version": TEACHER_PROMPT_VERSION,
        "shared_prompt_base": PROMPT_VERSION,
        "started_at_utc": started_utc,
        "model_path": str(args.model_path),
        "train_data": str(args.train_data),
        "train_data_sha256": _sha256_file(args.train_data),
        "cache_dir": str(args.cache_dir) if args.cache_dir else None,
        "cache_manifest": (
            {
                "path": str(args.cache_dir / "manifest.json"),
                "sha256": _sha256_file(args.cache_dir / "manifest.json"),
                "top_k": cache.k,
                "vocab_size": cache.vocab_size,
                "temperature": cache.temperature,
                "total_samples": cache.total_samples,
            }
            if cache is not None and args.cache_dir is not None
            else None
        ),
        "source_rows_in_file": total_source_rows,
        "selected_rows_before_encoding": len(rows),
        "encoded_rows": len(encoded_records),
        "skipped_rows": len(skipped),
        "shuffle_subset": bool(args.shuffle_subset),
        "limit": args.limit,
        "max_length": args.max_length,
        "vocab_size": vocab_size,
        "alignment": alignment_info,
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
        "lora": (
            {
                "rank": args.lora_rank,
                "alpha": args.lora_alpha,
                "dropout": args.lora_dropout,
                "target_modules": list(LORA_TARGET_MODULES),
                "trainable_parameters": trainable_params,
                "total_parameters": total_params,
                "trainable_percent": 100.0 * trainable_params / total_params,
            }
            if lora_config is not None
            else None
        ),
        "training": {
            "batch_size": args.batch_size,
            "gradient_accumulation_steps": args.gradient_accumulation_steps,
            "effective_batch_size": args.batch_size * args.gradient_accumulation_steps,
            "epochs": args.epochs,
            "max_steps": args.max_steps,
            "estimated_total_steps": estimated_total_steps,
            "learning_rate": learning_rate,
            "warmup_ratio": args.warmup_ratio,
            "warmup_steps": warmup_steps,
            "weight_decay": args.weight_decay,
            "max_grad_norm": args.max_grad_norm,
            "lr_scheduler_type": "cosine",
            "optim": "adamw_torch_fused",
            "bf16": True,
            "attn_implementation": "sdpa",
            "gradient_checkpointing": args.gradient_checkpointing,
            "fast_gqa_sdpa_enabled": not args.disable_fast_sdpa,
            "selected_token_lm_head": True,
            "save_steps": args.save_steps,
            "save_only_model": True,
            "seed": args.seed,
            "kd_temp": args.temp if args.mode != "sft" else None,
            "kd_alpha": args.alpha if args.mode != "sft" else None,
            "ce_weight": (1.0 - args.alpha) if args.mode != "sft" else 1.0,
            "skew_lam": args.skew_lam if args.mode == "skew_kl" else None,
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

    training_args = TrainingArguments(
        output_dir=str(args.output_dir / "checkpoints"),
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps if args.max_steps > 0 else -1,
        learning_rate=learning_rate,
        warmup_steps=warmup_steps,
        weight_decay=args.weight_decay,
        max_grad_norm=args.max_grad_norm,
        lr_scheduler_type="cosine",
        optim="adamw_torch_fused",
        bf16=True,
        tf32=True,
        logging_strategy="steps",
        logging_steps=args.logging_steps,
        save_strategy="steps" if args.save_steps > 0 else "no",
        save_steps=args.save_steps if args.save_steps > 0 else 500,
        save_total_limit=2,
        save_only_model=True,
        report_to="none",
        remove_unused_columns=False,
        dataloader_num_workers=args.dataloader_num_workers,
        seed=args.seed,
        data_seed=args.seed,
        gradient_checkpointing=args.gradient_checkpointing,
        gradient_checkpointing_kwargs=(
            {"use_reentrant": False} if args.gradient_checkpointing else None
        ),
    )

    train_dataset = StudentDataset(encoded_records, cache)
    collator = StudentCollator(
        tokenizer.pad_token_id,
        include_teacher=args.mode != "sft",
    )
    trainer = StudentTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=collator,
        processing_class=tokenizer,
        objective=args.mode,
        kd_mode=args.mode if args.mode != "sft" else "reverse_kl",
        kd_temp=args.temp,
        kd_alpha=args.alpha,
        skew_lam=args.skew_lam,
        vocab_size=vocab_size,
    )

    torch.cuda.reset_peak_memory_stats()
    train_result = trainer.train(
        resume_from_checkpoint=(
            str(args.resume_from_checkpoint) if args.resume_from_checkpoint else None
        )
    )

    save_dir = args.output_dir / (
        "final_adapter" if args.finetune_type == "lora" else "final_model"
    )
    trainer.save_model(str(save_dir))
    tokenizer.save_pretrained(str(save_dir))

    weight_files = sorted(
        p for p in save_dir.iterdir() if p.is_file() and p.suffix in (".safetensors", ".json")
    )
    weight_hashes = {p.name: _sha256_file(p) for p in weight_files}

    run_config["finished_at_utc"] = datetime.now(UTC).isoformat()
    run_config["global_steps"] = int(trainer.state.global_step)
    run_config["train_metrics"] = train_result.metrics
    train_runtime = float(train_result.metrics.get("train_runtime", 0.0) or 0.0)
    run_config["seconds_per_optimizer_step"] = (
        train_runtime / trainer.state.global_step
        if trainer.state.global_step > 0 and train_runtime > 0
        else None
    )
    run_config["train_runtime_seconds"] = train_runtime
    run_config["gpu_peak_allocated_bytes"] = int(torch.cuda.max_memory_allocated())
    run_config["gpu_peak_reserved_bytes"] = int(torch.cuda.max_memory_reserved())
    run_config["total_elapsed_seconds"] = time.perf_counter() - started
    run_config["saved_model_dir"] = str(save_dir)
    run_config["saved_file_sha256"] = weight_hashes
    _write_json(args.output_dir / "training_run_config.json", run_config)
    _write_json(args.output_dir / "trainer_log_history.json", trainer.state.log_history)
    return run_config


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--train-data", type=Path, default=DEFAULT_TRAIN_DATA)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument(
        "--mode", default="sft", choices=["sft", "forward_kl", "reverse_kl", "skew_kl"]
    )
    parser.add_argument("--finetune-type", default="lora", choices=["lora", "full"])
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=2)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--save-steps", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20261224)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--shuffle-subset", action="store_true")
    parser.add_argument("--allow-cache-subset", action="store_true")
    parser.add_argument("--skip-cache-hash-check", action="store_true")
    parser.add_argument("--temp", type=float, default=2.0)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--skew-lam", type=float, default=0.1)
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--disable-fast-sdpa", action="store_true")
    parser.add_argument("--dataloader-num-workers", type=int, default=2)
    parser.add_argument("--resume-from-checkpoint", type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        report = train_student(args)
    except (StudentTrainingError, KDLossError, LogitsCacheError, OSError, ValueError) as exc:
        parser.exit(2, f"error: {exc}\n")
    summary = {
        "objective": report["objective"],
        "finetune_type": report["finetune_type"],
        "smoke_only": report["smoke_only"],
        "encoded_rows": report["encoded_rows"],
        "global_steps": report["global_steps"],
        "train_runtime_seconds": round(report["train_runtime_seconds"], 3),
        "seconds_per_optimizer_step": (
            round(report["seconds_per_optimizer_step"], 4)
            if report["seconds_per_optimizer_step"] is not None
            else None
        ),
        "train_loss": report["train_metrics"].get("train_loss"),
        "gpu_peak_allocated_gib": round(report["gpu_peak_allocated_bytes"] / (1024**3), 3),
        "gpu_peak_reserved_gib": round(report["gpu_peak_reserved_bytes"] / (1024**3), 3),
        "saved_model_dir": report["saved_model_dir"],
    }
    print("STUDENT_RUN_SUMMARY " + json.dumps(summary, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
