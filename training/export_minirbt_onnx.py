"""Export MiniRBT-H256 intent+BIO model to ONNX and verify against PyTorch."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import transformers
from transformers import BertTokenizerFast

from training.minirbt_data import (
    INTENT_TO_ID,
    SLOT_LABEL_TO_ID,
    extract_supported_examples,
    load_jsonl,
)
from training.minirbt_model import MiniRBTNLU


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(4 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _export_and_verify(args: argparse.Namespace) -> dict[str, Any]:
    import onnx
    import onnxruntime as ort

    if not args.smoke_untrained and (args.checkpoint is None or not args.checkpoint.is_file()):
        raise FileNotFoundError("checkpoint is required unless --smoke-untrained is passed")

    tokenizer = BertTokenizerFast.from_pretrained(args.model_path, local_files_only=True)
    model = MiniRBTNLU(str(args.model_path), dropout=0.0)
    if args.checkpoint is not None:
        state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(state)
    model.eval()

    dev_rows = load_jsonl(args.dev_data)
    dev_records, _, _ = extract_supported_examples(
        dev_rows,
        tokenizer,
        max_length=args.max_length,
        expected_split="dev",
    )
    if not dev_records:
        raise ValueError("no supported dev records found for ONNX verification")
    sample_records = dev_records[: args.verify_samples]

    static_mode = args.static_seq_len is not None
    dummy_seq = args.static_seq_len if static_mode else min(args.max_length, 32)
    dummy_input_ids = torch.full((1, dummy_seq), tokenizer.pad_token_id, dtype=torch.long)
    dummy_attention_mask = torch.zeros((1, dummy_seq), dtype=torch.long)
    dummy_token_type_ids = torch.zeros((1, dummy_seq), dtype=torch.long)
    dummy_ids = sample_records[0]["input_ids"][:dummy_seq]
    dummy_input_ids[0, : len(dummy_ids)] = torch.tensor(dummy_ids, dtype=torch.long)
    dummy_attention_mask[0, : len(dummy_ids)] = 1

    args.output_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = args.output_dir / args.onnx_name
    dynamic_axes: dict[str, dict[int, str]] | None = None
    if not static_mode:
        dynamic_axes = {
            "input_ids": {0: "batch", 1: "seq"},
            "attention_mask": {0: "batch", 1: "seq"},
            "token_type_ids": {0: "batch", 1: "seq"},
            "intent_logits": {0: "batch"},
            "slot_logits": {0: "batch", 1: "seq"},
        }

    with torch.inference_mode():
        torch.onnx.export(
            model,
            (dummy_input_ids, dummy_attention_mask, dummy_token_type_ids),
            str(onnx_path),
            input_names=["input_ids", "attention_mask", "token_type_ids"],
            output_names=["intent_logits", "slot_logits"],
            dynamic_axes=dynamic_axes,
            opset_version=args.opset,
            do_constant_folding=True,
            dynamo=False,
        )

    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    intent_max_diff = 0.0
    slot_max_diff = 0.0
    intent_mean_diffs: list[float] = []
    slot_mean_diffs: list[float] = []
    intent_matches = 0
    slot_token_total = 0
    slot_token_matches = 0
    io_samples: list[dict[str, Any]] = []

    for record in sample_records:
        raw_ids = record["input_ids"]
        raw_mask = record["attention_mask"]
        raw_types = record["token_type_ids"]
        if static_mode:
            seq_len = args.static_seq_len
            if len(raw_ids) > seq_len:
                raise ValueError(
                    f"sample {record['sample_id']} length {len(raw_ids)} "
                    f"exceeds static_seq_len {seq_len}"
                )
            pad = seq_len - len(raw_ids)
            raw_ids = raw_ids + [tokenizer.pad_token_id] * pad
            raw_mask = raw_mask + [0] * pad
            raw_types = raw_types + [0] * pad
        input_ids_np = np.asarray([raw_ids], dtype=np.int64)
        mask_np = np.asarray([raw_mask], dtype=np.int64)
        types_np = np.asarray([raw_types], dtype=np.int64)
        with torch.inference_mode():
            pt_intent, pt_slot = model(
                torch.from_numpy(input_ids_np),
                torch.from_numpy(mask_np),
                torch.from_numpy(types_np),
            )
        ort_intent, ort_slot = session.run(
            None,
            {
                "input_ids": input_ids_np,
                "attention_mask": mask_np,
                "token_type_ids": types_np,
            },
        )
        pt_intent_np = pt_intent.numpy()
        pt_slot_np = pt_slot.numpy()
        i_diff = np.abs(pt_intent_np - ort_intent)
        s_diff = np.abs(pt_slot_np - ort_slot)
        intent_max_diff = max(intent_max_diff, float(i_diff.max()))
        slot_max_diff = max(slot_max_diff, float(s_diff.max()))
        intent_mean_diffs.append(float(i_diff.mean()))
        slot_mean_diffs.append(float(s_diff.mean()))

        pt_i_arg = int(pt_intent_np[0].argmax())
        ort_i_arg = int(ort_intent[0].argmax())
        intent_matches += int(pt_i_arg == ort_i_arg)

        valid_len = int(sum(record["attention_mask"]))
        pt_s_arg = pt_slot_np[0, :valid_len].argmax(axis=-1)
        ort_s_arg = ort_slot[0, :valid_len].argmax(axis=-1)
        slot_token_total += valid_len
        slot_token_matches += int((pt_s_arg == ort_s_arg).sum())

        if len(io_samples) < 5:
            io_samples.append(
                {
                    "sample_id": record["sample_id"],
                    "query": record["query"],
                    "seq_len": int(input_ids_np.shape[1]),
                    "input_ids": input_ids_np[0].tolist(),
                    "attention_mask": mask_np[0].tolist(),
                    "token_type_ids": types_np[0].tolist(),
                    "pt_intent_argmax": pt_i_arg,
                    "ort_intent_argmax": ort_i_arg,
                    "pt_slot_argmax": pt_s_arg.tolist(),
                    "ort_slot_argmax": ort_s_arg.tolist(),
                    "intent_max_abs_diff": float(i_diff.max()),
                    "slot_max_abs_diff": float(s_diff.max()),
                }
            )

    if intent_max_diff > args.max_abs_tol or slot_max_diff > args.max_abs_tol:
        raise ValueError(
            f"ONNX drift exceeded tolerance {args.max_abs_tol}: "
            f"intent_max_diff={intent_max_diff:.6g}, slot_max_diff={slot_max_diff:.6g}"
        )

    io_path = args.output_dir / "onnx_io_samples.json"
    io_path.write_text(
        json.dumps(io_samples, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    report = {
        "schema_version": 1,
        "exported_at_utc": datetime.now(UTC).isoformat(),
        "smoke_untrained": bool(args.smoke_untrained),
        "model_path": str(args.model_path),
        "checkpoint_path": str(args.checkpoint) if args.checkpoint else None,
        "checkpoint_sha256": _sha256_file(args.checkpoint) if args.checkpoint else None,
        "onnx_path": str(onnx_path),
        "onnx_bytes": onnx_path.stat().st_size,
        "onnx_sha256": _sha256_file(onnx_path),
        "opset": args.opset,
        "shape_mode": "static" if static_mode else "dynamic",
        "static_seq_len": args.static_seq_len,
        "num_intents": len(INTENT_TO_ID),
        "num_slot_bio_labels": len(SLOT_LABEL_TO_ID),
        "io_samples_path": str(io_path),
        "verified_samples": len(sample_records),
        "max_abs_tol": args.max_abs_tol,
        "intent_max_abs_diff": intent_max_diff,
        "intent_mean_abs_diff": float(np.mean(intent_mean_diffs)),
        "slot_max_abs_diff": slot_max_diff,
        "slot_mean_abs_diff": float(np.mean(slot_mean_diffs)),
        "intent_argmax_match_rate": intent_matches / len(sample_records),
        "slot_argmax_match_rate": (
            slot_token_matches / slot_token_total if slot_token_total else 0.0
        ),
        "versions": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "onnx": onnx.__version__,
            "onnxruntime": ort.__version__,
        },
        "inputs": [
            {"name": item.name, "shape": list(item.shape), "type": item.type}
            for item in session.get_inputs()
        ],
        "outputs": [
            {"name": item.name, "shape": list(item.shape), "type": item.type}
            for item in session.get_outputs()
        ],
    }
    report_path = args.output_dir / "onnx_export_report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--dev-data", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--onnx-name", default="minirbt_h256.onnx")
    parser.add_argument("--max-length", type=int, default=192)
    parser.add_argument("--opset", type=int, default=14)
    parser.add_argument("--static-seq-len", type=int)
    parser.add_argument("--verify-samples", type=int, default=32)
    parser.add_argument("--max-abs-tol", type=float, default=1e-3)
    parser.add_argument("--smoke-untrained", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        report = _export_and_verify(args)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(2, f"error: {exc}\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
