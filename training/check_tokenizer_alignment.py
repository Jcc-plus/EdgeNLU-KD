"""Verify tokenizer, special tokens, chat template, and vocab alignment across Qwen2.5 models."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer

from training.encoding import encode_sft_example
from training.prompting import load_few_shot_examples, render_prompt

SPECIAL_TOKENS_TO_CHECK = ("<|im_start|>", "<|im_end|>", "<|endoftext|>")
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TRAIN_DATA = PROJECT_ROOT / "artifacts" / "datasets" / "edge_nlu_v1" / "train.jsonl"
DEFAULT_DEV_DATA = PROJECT_ROOT / "artifacts" / "datasets" / "edge_nlu_v1" / "dev.jsonl"


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _read_model_vocab_dims(model_dir: Path) -> dict[str, Any]:
    config_path = model_dir / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    dims: dict[str, Any] = {
        "config_vocab_size": config.get("vocab_size"),
        "tie_word_embeddings": config.get("tie_word_embeddings"),
        "embed_tokens_shape": None,
        "lm_head_shape": None,
    }
    try:
        from safetensors import safe_open
    except ImportError:
        return dims

    index_path = model_dir / "model.safetensors.index.json"
    if index_path.is_file():
        weight_map: dict[str, str] = json.loads(index_path.read_text(encoding="utf-8"))[
            "weight_map"
        ]
        targets = {
            "embed_tokens_shape": "model.embed_tokens.weight",
            "lm_head_shape": "lm_head.weight",
        }
        for field, tensor_name in targets.items():
            shard = weight_map.get(tensor_name)
            if shard and (model_dir / shard).is_file():
                with safe_open(str(model_dir / shard), framework="pt", device="cpu") as handle:
                    dims[field] = list(handle.get_slice(tensor_name).get_shape())
    elif (model_dir / "model.safetensors").is_file():
        with safe_open(
            str(model_dir / "model.safetensors"), framework="pt", device="cpu"
        ) as handle:
            keys = set(handle.keys())
            if "model.embed_tokens.weight" in keys:
                dims["embed_tokens_shape"] = list(
                    handle.get_slice("model.embed_tokens.weight").get_shape()
                )
            if "lm_head.weight" in keys:
                dims["lm_head_shape"] = list(handle.get_slice("lm_head.weight").get_shape())
    return dims


def _select_probe_rows(train_path: Path, dev_path: Path | None) -> list[tuple[str, dict[str, Any]]]:
    train_rows = _load_jsonl(train_path)
    probes: list[tuple[str, dict[str, Any]]] = []
    picked: set[str] = set()

    def add_first(label: str, predicate: Any, rows: list[dict[str, Any]]) -> None:
        for row in rows:
            if row["sample_id"] in picked:
                continue
            if predicate(row):
                probes.append((label, row))
                picked.add(row["sample_id"])
                return

    add_first(
        "single_crosswoz",
        lambda r: (
            r.get("source") == "crosswoz"
            and not r.get("history")
            and isinstance(r.get("gold"), dict)
        ),
        train_rows,
    )
    add_first("multi_action", lambda r: isinstance(r.get("gold"), list), train_rows)
    add_first("with_history", lambda r: bool(r.get("history")), train_rows)
    add_first(
        "synthetic_device",
        lambda r: (
            r.get("source") == "self_authored"
            and r.get("gold", {}).get("intent") not in {"reject", "clarify"}
        ),
        train_rows,
    )
    add_first(
        "reject",
        lambda r: isinstance(r.get("gold"), dict) and r["gold"].get("intent") == "reject",
        train_rows,
    )
    add_first(
        "clarify",
        lambda r: isinstance(r.get("gold"), dict) and r["gold"].get("intent") == "clarify",
        train_rows,
    )
    if dev_path and dev_path.is_file():
        dev_rows = _load_jsonl(dev_path)
        add_first("dev_ood", lambda r: r.get("schema_id") == "dev_ood", dev_rows)
    return probes


def _summarize_model(
    label: str,
    model_dir: Path,
    probes: list[tuple[str, dict[str, Any]]],
    few_shot: tuple[dict[str, Any], ...],
    max_length: int,
) -> tuple[dict[str, Any], dict[int, str], dict[str, list[int]]]:
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    vocab = tokenizer.get_vocab()
    id_to_token = {int(token_id): token for token, token_id in vocab.items()}
    special_ids = {
        "bos_token": tokenizer.bos_token,
        "bos_token_id": tokenizer.bos_token_id,
        "eos_token": tokenizer.eos_token,
        "eos_token_id": tokenizer.eos_token_id,
        "pad_token": tokenizer.pad_token,
        "pad_token_id": tokenizer.pad_token_id,
        "unk_token": tokenizer.unk_token,
        "unk_token_id": tokenizer.unk_token_id,
        "extra_tokens": {
            token: tokenizer.convert_tokens_to_ids(token) for token in SPECIAL_TOKENS_TO_CHECK
        },
        "all_special_tokens": list(getattr(tokenizer, "all_special_tokens", []) or []),
        "all_special_ids": [int(x) for x in (getattr(tokenizer, "all_special_ids", []) or [])],
    }
    chat_template = getattr(tokenizer, "chat_template", None)
    encoded_probes: dict[str, list[int]] = {}
    probe_details: dict[str, Any] = {}
    for probe_name, row in probes:
        full_ids, labels, prompt_len = encode_sft_example(tokenizer, row, max_length=max_length)
        target_ids = full_ids[prompt_len:]
        few_shot_text = render_prompt(tokenizer, row, few_shot)
        few_shot_ids = list(tokenizer(few_shot_text, add_special_tokens=False).input_ids)
        encoded_probes[f"sft_full:{probe_name}"] = full_ids
        encoded_probes[f"sft_target:{probe_name}"] = target_ids
        encoded_probes[f"fewshot_prompt:{probe_name}"] = few_shot_ids
        probe_details[probe_name] = {
            "sample_id": row["sample_id"],
            "schema_id": row.get("schema_id", "base"),
            "sft_prompt_len": prompt_len,
            "sft_full_len": len(full_ids),
            "sft_target_len": len(target_ids),
            "sft_labels_masked_prefix_ok": all(v == -100 for v in labels[:prompt_len])
            and all(v != -100 for v in labels[prompt_len:]),
            "sft_target_tail_ids": target_ids[-3:],
            "sft_target_tail_tokens": [id_to_token.get(tid) for tid in target_ids[-3:]],
            "fewshot_prompt_len": len(few_shot_ids),
        }

    dims = _read_model_vocab_dims(model_dir)
    info = {
        "label": label,
        "model_path": str(model_dir),
        "tokenizer_class": tokenizer.__class__.__name__,
        "tokenizer_vocab_size": tokenizer.vocab_size,
        "tokenizer_len": len(tokenizer),
        "get_vocab_len": len(vocab),
        "chat_template_sha256": _sha256_text(chat_template)
        if isinstance(chat_template, str)
        else None,
        "special_tokens": special_ids,
        "model_dims": dims,
        "probes": probe_details,
    }
    return info, id_to_token, encoded_probes


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--student", type=Path, required=True)
    parser.add_argument("--comparison", type=Path, help="Optional third model (e.g. 1.5B).")
    parser.add_argument("--train-data", type=Path, default=DEFAULT_TRAIN_DATA)
    parser.add_argument("--dev-data", type=Path, default=DEFAULT_DEV_DATA)
    parser.add_argument("--max-length", type=int, default=1536)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    few_shot = load_few_shot_examples(args.train_data)
    probes = _select_probe_rows(args.train_data, args.dev_data)
    teacher_info, teacher_vocab, teacher_enc = _summarize_model(
        "teacher", args.teacher, probes, few_shot, args.max_length
    )
    student_info, student_vocab, student_enc = _summarize_model(
        "student", args.student, probes, few_shot, args.max_length
    )

    models_summary: dict[str, Any] = {"teacher": teacher_info, "student": student_info}
    comparisons: dict[str, Any] = {}

    def compare_pair(
        name: str,
        a_info: dict[str, Any],
        a_vocab: dict[int, str],
        a_enc: dict[str, list[int]],
        b_info: dict[str, Any],
        b_vocab: dict[int, str],
        b_enc: dict[str, list[int]],
    ) -> dict[str, Any]:
        vocab_keys_match = a_vocab.keys() == b_vocab.keys()
        mismatched_tokens = [
            tid for tid in a_vocab.keys() | b_vocab.keys() if a_vocab.get(tid) != b_vocab.get(tid)
        ]
        probe_mismatches = [
            probe_key for probe_key in sorted(a_enc) if a_enc[probe_key] != b_enc.get(probe_key)
        ]
        special_match = a_info["special_tokens"] == b_info["special_tokens"]
        template_match = a_info["chat_template_sha256"] == b_info["chat_template_sha256"]
        a_out_dim = (
            a_info["model_dims"]["lm_head_shape"][0]
            if a_info["model_dims"]["lm_head_shape"]
            else a_info["model_dims"]["embed_tokens_shape"][0]
            if a_info["model_dims"]["embed_tokens_shape"]
            else None
        )
        b_out_dim = (
            b_info["model_dims"]["lm_head_shape"][0]
            if b_info["model_dims"]["lm_head_shape"]
            else b_info["model_dims"]["embed_tokens_shape"][0]
            if b_info["model_dims"]["embed_tokens_shape"]
            else None
        )
        output_dim_match = (
            a_out_dim is not None and b_out_dim is not None and a_out_dim == b_out_dim
        )
        shared_vocab_len = max(a_info["tokenizer_len"], b_info["tokenizer_len"])
        shared_prefix_aligned = (
            vocab_keys_match
            and not mismatched_tokens
            and special_match
            and template_match
            and not probe_mismatches
            and a_out_dim is not None
            and b_out_dim is not None
            and shared_vocab_len <= min(a_out_dim, b_out_dim)
        )
        aligned = shared_prefix_aligned and output_dim_match
        return {
            "pair": name,
            "aligned": aligned,
            "shared_vocab_prefix_aligned": shared_prefix_aligned,
            "recommended_kd_vocab_size": (
                min(a_out_dim, b_out_dim)
                if a_out_dim is not None and b_out_dim is not None
                else None
            ),
            "vocab_keys_match": vocab_keys_match,
            "mismatched_token_count": len(mismatched_tokens),
            "mismatched_token_ids_sample": sorted(mismatched_tokens)[:10],
            "special_tokens_match": special_match,
            "chat_template_match": template_match,
            "probe_token_ids_match": not probe_mismatches,
            "probe_mismatches": probe_mismatches,
            "a_output_dim": a_out_dim,
            "b_output_dim": b_out_dim,
            "output_dim_match": output_dim_match,
            "extra_padding_rows_a_minus_b": (
                a_out_dim - b_out_dim if a_out_dim is not None and b_out_dim is not None else None
            ),
            "tokenizer_covers_output_dim_a": (
                a_out_dim is not None and a_info["tokenizer_len"] <= a_out_dim
            ),
            "tokenizer_covers_output_dim_b": (
                b_out_dim is not None and b_info["tokenizer_len"] <= b_out_dim
            ),
        }

    comparisons["teacher_vs_student"] = compare_pair(
        "teacher_vs_student",
        teacher_info,
        teacher_vocab,
        teacher_enc,
        student_info,
        student_vocab,
        student_enc,
    )

    if args.comparison:
        comp_info, comp_vocab, comp_enc = _summarize_model(
            "comparison_15b", args.comparison, probes, few_shot, args.max_length
        )
        models_summary["comparison_15b"] = comp_info
        comparisons["student_vs_15b"] = compare_pair(
            "student_vs_15b",
            student_info,
            student_vocab,
            student_enc,
            comp_info,
            comp_vocab,
            comp_enc,
        )

    report = {
        "schema_version": 1,
        "checked_at_utc": datetime.now(UTC).isoformat(),
        "aligned_for_kd": comparisons["teacher_vs_student"]["shared_vocab_prefix_aligned"],
        "raw_output_dim_exact_match": comparisons["teacher_vs_student"]["output_dim_match"],
        "recommended_kd_vocab_size": comparisons["teacher_vs_student"]["recommended_kd_vocab_size"],
        "models": models_summary,
        "comparisons": comparisons,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(
        json.dumps(
            {"aligned_for_kd": report["aligned_for_kd"], "comparisons": comparisons},
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0 if report["aligned_for_kd"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
