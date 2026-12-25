"""Train the MiniRBT-H256 intent and BIO slot baseline on the supported subset."""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import BertTokenizerFast, get_cosine_schedule_with_warmup

from eval.nlu_contract import normalize_output
from training.minirbt_data import (
    SLOT_LABEL_TO_ID,
    extract_supported_examples,
    load_jsonl,
)
from training.minirbt_model import (
    MiniRBTNLU,
    canonical_json,
    predict_raw,
    valid_normalized_prediction,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TRAIN_DATA = PROJECT_ROOT / "artifacts" / "datasets" / "edge_nlu_v1" / "train.jsonl"
DEFAULT_DEV_DATA = PROJECT_ROOT / "artifacts" / "datasets" / "edge_nlu_v1" / "dev.jsonl"


class MiniRBTTrainError(RuntimeError):
    """Raised when MiniRBT training or evaluation inputs are invalid."""


class ListDataset(Dataset):
    def __init__(self, records: list[dict[str, Any]]) -> None:
        self.records = records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self.records[index]


class NLUCollator:
    def __init__(self, pad_token_id: int) -> None:
        self.pad_token_id = pad_token_id

    def __call__(self, batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        width = max(len(item["input_ids"]) for item in batch)
        size = len(batch)
        input_ids = torch.full((size, width), self.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((size, width), dtype=torch.long)
        token_type_ids = torch.zeros((size, width), dtype=torch.long)
        intent_labels = torch.zeros(size, dtype=torch.long)
        slot_labels = torch.full((size, width), -100, dtype=torch.long)
        for index, item in enumerate(batch):
            length = len(item["input_ids"])
            input_ids[index, :length] = torch.tensor(item["input_ids"], dtype=torch.long)
            attention_mask[index, :length] = torch.tensor(item["attention_mask"], dtype=torch.long)
            token_type_ids[index, :length] = torch.tensor(item["token_type_ids"], dtype=torch.long)
            intent_labels[index] = int(item["intent_label"])
            slot_labels[index, :length] = torch.tensor(item["slot_labels"], dtype=torch.long)
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "token_type_ids": token_type_ids,
            "intent_labels": intent_labels,
            "slot_labels": slot_labels,
        }


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(
        json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    tmp_path.replace(path)


def _atomic_torch_save(payload: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    tmp_path.replace(path)


@torch.inference_mode()
def evaluate_model(
    model: MiniRBTNLU,
    records: list[dict[str, Any]],
    collator: NLUCollator,
    tokenizer: BertTokenizerFast,
    device: torch.device,
) -> dict[str, Any]:
    model.eval()
    loader = DataLoader(records, batch_size=32, shuffle=False, collate_fn=collator)
    intent_correct = 0
    total = 0
    slot_tp = slot_fp = slot_fn = 0
    for batch in loader:
        intent_labels = batch.pop("intent_labels").to(device)
        slot_labels = batch.pop("slot_labels").to(device)
        model_inputs = {key: value.to(device) for key, value in batch.items()}
        with torch.amp.autocast(
            device_type=device.type,
            dtype=torch.bfloat16,
            enabled=device.type == "cuda",
        ):
            intent_logits, slot_logits = model(**model_inputs)
        intent_predictions = intent_logits.argmax(dim=-1)
        intent_correct += int((intent_predictions == intent_labels).sum().item())
        total += len(intent_labels)
        slot_predictions = slot_logits.argmax(dim=-1)
        true_non_o = (slot_labels != -100) & (slot_labels != SLOT_LABEL_TO_ID["O"])
        predicted_non_o = (slot_labels != -100) & (slot_predictions != SLOT_LABEL_TO_ID["O"])
        slot_tp += int((true_non_o & predicted_non_o & (slot_labels == slot_predictions)).sum())
        slot_fp += int((predicted_non_o & (slot_labels != slot_predictions)).sum())
        slot_fn += int((true_non_o & (slot_labels != slot_predictions)).sum())

    exact = 0
    for record in records:
        _, raw_output, _, _ = predict_raw(
            model,
            tokenizer,
            record["query"],
            device=device,
        )
        if raw_output is not None and valid_normalized_prediction(raw_output):
            exact += normalize_output(raw_output) == normalize_output(record["gold"])
    slot_precision = slot_tp / (slot_tp + slot_fp) if slot_tp + slot_fp else 0.0
    slot_recall = slot_tp / (slot_tp + slot_fn) if slot_tp + slot_fn else 0.0
    slot_f1 = (
        2 * slot_precision * slot_recall / (slot_precision + slot_recall)
        if slot_precision + slot_recall
        else 0.0
    )
    return {
        "examples": len(records),
        "intent_accuracy": intent_correct / total if total else 0.0,
        "slot_token_f1": slot_f1,
        "slot_token_precision": slot_precision,
        "slot_token_recall": slot_recall,
        "exact_match": exact,
        "em_percent": 100.0 * exact / len(records) if records else 0.0,
    }


def train(args: argparse.Namespace) -> dict[str, Any]:
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    started_at = datetime.now(UTC).isoformat()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise MiniRBTTrainError("CUDA requested but unavailable")
    if device.type == "cpu":
        torch.set_num_threads(args.threads)

    tokenizer = BertTokenizerFast.from_pretrained(args.model_path, local_files_only=True)
    train_rows = load_jsonl(args.train_data)
    dev_rows = load_jsonl(args.dev_data)
    train_records, train_summary, train_skipped = extract_supported_examples(
        train_rows,
        tokenizer,
        max_length=args.max_length,
        expected_split="train",
    )
    dev_records, dev_summary, dev_skipped = extract_supported_examples(
        dev_rows,
        tokenizer,
        max_length=args.max_length,
        expected_split="dev",
    )
    if args.limit is not None:
        train_records = train_records[: args.limit]
        dev_records = dev_records[: max(1, min(len(dev_records), args.limit))]
    if not train_records or not dev_records:
        raise MiniRBTTrainError("supported train or dev subset is empty")

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_json(output_dir / "train_subset_summary.json", train_summary)
    _write_json(output_dir / "dev_subset_summary.json", dev_summary)
    _write_json(output_dir / "train_skipped.json", train_skipped)
    _write_json(output_dir / "dev_skipped.json", dev_skipped)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    collator = NLUCollator(tokenizer.pad_token_id)
    generator = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(
        ListDataset(train_records),
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collator,
        generator=generator,
    )
    model = MiniRBTNLU(str(args.model_path), dropout=args.dropout).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    total_steps = math.ceil(len(train_records) / args.batch_size) * args.epochs
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, round(total_steps * args.warmup_ratio)),
        num_training_steps=total_steps,
    )
    intent_loss_fn = nn.CrossEntropyLoss()
    slot_loss_fn = nn.CrossEntropyLoss(ignore_index=-100)

    history: list[dict[str, Any]] = []
    best_metric: tuple[float, float, float] | None = None
    best_evaluation: dict[str, Any] | None = None
    best_state: dict[str, torch.Tensor] | None = None
    start_epoch = 1
    checkpoint_path = output_dir / "last_checkpoint.pt"
    if args.resume_from is not None:
        if not args.resume_from.is_file():
            raise MiniRBTTrainError(f"resume checkpoint not found: {args.resume_from}")
        ckpt = torch.load(args.resume_from, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        scheduler.load_state_dict(ckpt["scheduler_state"])
        start_epoch = int(ckpt["epoch"]) + 1
        history = list(ckpt["history"])
        best_metric = tuple(ckpt["best_metric"]) if ckpt["best_metric"] is not None else None
        best_evaluation = ckpt.get("best_evaluation")
        best_state = ckpt.get("best_state")
        if ckpt.get("python_rng_state") is not None:
            random.setstate(ckpt["python_rng_state"])
        if ckpt.get("torch_rng_state") is not None:
            torch.set_rng_state(ckpt["torch_rng_state"])
        if ckpt.get("loader_rng_state") is not None:
            generator.set_state(ckpt["loader_rng_state"])
        if device.type == "cuda" and ckpt.get("cuda_rng_state") is not None:
            torch.cuda.set_rng_state(ckpt["cuda_rng_state"], device=device)

    started = time.perf_counter()
    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        running_loss = 0.0
        batches = 0
        epoch_start = time.perf_counter()
        for batch in loader:
            intent_labels = batch.pop("intent_labels").to(device)
            slot_labels = batch.pop("slot_labels").to(device)
            model_inputs = {key: value.to(device) for key, value in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=device.type == "cuda",
            ):
                intent_logits, slot_logits = model(**model_inputs)
                intent_loss = intent_loss_fn(intent_logits, intent_labels)
                slot_loss = slot_loss_fn(
                    slot_logits.reshape(-1, slot_logits.size(-1)),
                    slot_labels.reshape(-1),
                )
                loss = intent_loss + slot_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            optimizer.step()
            scheduler.step()
            running_loss += float(loss.detach().item())
            batches += 1
        evaluation = evaluate_model(
            model,
            dev_records,
            collator,
            tokenizer,
            device,
        )
        entry = {
            "epoch": epoch,
            "train_loss": running_loss / batches,
            "epoch_seconds": time.perf_counter() - epoch_start,
            "eval": evaluation,
        }
        history.append(entry)
        print(json.dumps(entry, ensure_ascii=False), flush=True)
        metric = (
            evaluation["em_percent"],
            evaluation["slot_token_f1"],
            evaluation["intent_accuracy"],
        )
        if best_metric is None or metric > best_metric:
            best_metric = metric
            best_evaluation = evaluation
            best_state = {
                key: value.detach().cpu().clone() for key, value in model.state_dict().items()
            }
            _atomic_torch_save(best_state, output_dir / "best_model.pt")
            _write_json(output_dir / "best_metrics.json", evaluation)
        _atomic_torch_save(
            {
                "epoch": epoch,
                "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
                "history": history,
                "best_metric": list(best_metric) if best_metric is not None else None,
                "best_evaluation": best_evaluation,
                "best_state": best_state,
                "python_rng_state": random.getstate(),
                "torch_rng_state": torch.get_rng_state(),
                "loader_rng_state": generator.get_state(),
                "cuda_rng_state": torch.cuda.get_rng_state(device)
                if device.type == "cuda"
                else None,
            },
            checkpoint_path,
        )

    if best_state is None or best_evaluation is None:
        raise MiniRBTTrainError("training produced no best checkpoint")
    _atomic_torch_save(best_state, output_dir / "best_model.pt")
    model.load_state_dict(best_state)
    model.eval()

    predictions_path = output_dir / "dev_predictions.jsonl"
    support_path = output_dir / "dev_support_ids.txt"
    with predictions_path.open("w", encoding="utf-8", newline="\n") as output:
        for record in dev_records:
            intent, raw_output, _, _ = predict_raw(
                model,
                tokenizer,
                record["query"],
                device=device,
                max_length=args.max_length,
            )
            raw_text = canonical_json(raw_output)
            output.write(
                json.dumps(
                    {
                        "sample_id": record["sample_id"],
                        "raw_output": raw_text,
                        "predicted_intent": intent,
                        "group_id": record["group_id"],
                        "subset": record["subset"],
                    },
                    ensure_ascii=False,
                    allow_nan=False,
                )
                + "\n"
            )
    support_path.write_text(
        "".join(record["sample_id"] + "\n" for record in dev_records),
        encoding="utf-8",
        newline="\n",
    )

    config = {
        "schema_version": 1,
        "baseline": "MiniRBT-H256-intent-bio",
        "started_at_utc": started_at,
        "finished_at_utc": datetime.now(UTC).isoformat(),
        "model_path": str(args.model_path),
        "device": str(device),
        "threads": args.threads,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "dropout": args.dropout,
        "max_length": args.max_length,
        "seed": args.seed,
        "train_examples": len(train_records),
        "dev_supported_examples": len(dev_records),
        "limit": args.limit,
        "resumed_from": str(args.resume_from) if args.resume_from is not None else None,
        "elapsed_seconds": time.perf_counter() - started,
        "gpu_peak_allocated_bytes": (
            torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
        ),
        "gpu_peak_reserved_bytes": (
            torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None
        ),
        "best_metric_order": ["em_percent", "slot_token_f1", "intent_accuracy"],
        "best_metrics": best_evaluation,
        "history": history,
        "train_subset_summary": train_summary,
        "dev_subset_summary": dev_summary,
        "outputs": {
            "model": str(output_dir / "best_model.pt"),
            "last_checkpoint": str(checkpoint_path),
            "predictions": str(predictions_path),
            "support_ids": str(support_path),
        },
    }
    _write_json(output_dir / "training_report.json", config)
    return config


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--train-data", type=Path, default=DEFAULT_TRAIN_DATA)
    parser.add_argument("--dev-data", type=Path, default=DEFAULT_DEV_DATA)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-length", type=int, default=192)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--threads", type=int, default=10)
    parser.add_argument("--seed", type=int, default=20261224)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--limit", type=int, help="Optional subset cap for smoke tests only.")
    parser.add_argument("--resume-from", type=Path, help="Resume from last_checkpoint.pt.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        report = train(args)
    except (MiniRBTTrainError, OSError, ValueError) as exc:
        parser.exit(2, f"error: {exc}\n")
    print(json.dumps(report["best_metrics"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
