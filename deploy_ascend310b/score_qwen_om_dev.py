#!/usr/bin/env python3
"""Decode Ascend NPU Dev outputs, score with eval.eval_nlu, and compare vs FP16 GGUF baseline."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from tokenizers import Tokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_GOLD = PROJECT_ROOT / "artifacts" / "datasets" / "edge_nlu_v1" / "dev.jsonl"
DEFAULT_REF_PER_SAMPLE = (
    PROJECT_ROOT
    / "artifacts"
    / "step4"
    / "dev_quant"
    / "step4_dev_quant"
    / "dev_05b_best_f16"
    / "per_sample.jsonl"
)
DEFAULT_REF_EVAL_REPORT = (
    PROJECT_ROOT
    / "artifacts"
    / "step4"
    / "dev_quant"
    / "step4_dev_quant"
    / "dev_05b_best_f16"
    / "eval_report.json"
)
DEFAULT_TOKENIZER = (
    PROJECT_ROOT
    / "artifacts"
    / "step3"
    / "backup"
    / "student_05b_reverse_kl_kd_v1"
    / "final_adapter"
    / "tokenizer.json"
)
SUBSET_ORDER = ("id", "multi_turn", "asr", "ood", "boundary")


def _assert_not_locked(path: Path) -> None:
    low = str(path).lower()
    if "locked" in low or path.name.lower() == "test.jsonl":
        raise ValueError(f"Refusing to read locked/test path: {path}")


def _strip_eos(ids: list[int], eos_ids: set[int]) -> list[int]:
    out: list[int] = []
    for token_id in ids:
        if token_id in eos_ids:
            break
        out.append(token_id)
    return out


def _extract_overall(report: dict[str, Any]) -> dict[str, Any]:
    ov = report["overall"]
    return {
        "n": ov["n"],
        "em_correct": ov["em_correct"],
        "em_percent": ov["em_percent"],
        "slot_micro_f1": ov["slot_micro"]["f1"],
        "id_intent_accuracy": ov["id_intent_accuracy"],
        "reject_f1": ov["reject"]["f1"],
        "clarify_f1": ov["clarify"]["f1"],
        "json_parse_success_rate": ov["json_parse_success_rate"],
        "schema_valid_rate": ov["schema_valid_rate"],
    }


def _extract_subset(subset_report: dict[str, Any]) -> dict[str, Any]:
    return {
        "n": subset_report["n"],
        "em_correct": subset_report["em_correct"],
        "em_percent": subset_report["em_percent"],
        "slot_micro_f1": subset_report["slot_micro"]["f1"],
        "json_parse_success_rate": subset_report["json_parse_success_rate"],
        "schema_valid_rate": subset_report["schema_valid_rate"],
    }


def _load_per_sample_em(path: Path) -> dict[str, bool]:
    out: dict[str, bool] = {}
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            out[str(row["sample_id"])] = bool(row["em"])
    return out


def _write_filtered_jsonl(src: Path, dst: Path, keep_ids: set[str]) -> int:
    written = 0
    with src.open(encoding="utf-8") as fin, dst.open("w", encoding="utf-8", newline="\n") as fout:
        for line in fin:
            if not line.strip():
                continue
            row = json.loads(line)
            if str(row["sample_id"]) in keep_ids:
                fout.write(line if line.endswith("\n") else line + "\n")
                written += 1
    return written


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--inputs-json", type=Path, required=True)
    ap.add_argument("--npu-outputs", type=Path, required=True)
    ap.add_argument("--gold", type=Path, default=DEFAULT_GOLD)
    ap.add_argument("--ref-per-sample", type=Path, default=DEFAULT_REF_PER_SAMPLE)
    ap.add_argument("--ref-eval-report", type=Path, default=DEFAULT_REF_EVAL_REPORT)
    ap.add_argument("--tokenizer-path", type=Path, default=DEFAULT_TOKENIZER)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--prefix", type=str, default="dev500")
    ap.add_argument("--model-id", type=str, default="ascend_05b_l24_extemb_scaled_mm_fp16_om")
    args = ap.parse_args()

    for path in (args.inputs_json, args.npu_outputs, args.gold, args.ref_per_sample):
        _assert_not_locked(path)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(str(args.tokenizer_path))

    inputs_payload = json.loads(args.inputs_json.read_text(encoding="utf-8"))
    npu_payload = json.loads(args.npu_outputs.read_text(encoding="utf-8"))
    eos_ids = {int(x) for x in inputs_payload["eos_token_ids"]}

    input_samples = inputs_payload["samples"]
    npu_samples = npu_payload["samples"]
    input_ids_set = {str(s["sample_id"]) for s in input_samples}
    npu_ids_set = {str(s["sample_id"]) for s in npu_samples}
    if len(npu_samples) != len(input_samples) or npu_ids_set != input_ids_set:
        raise ValueError(
            f"Sample ID mismatch: inputs={len(input_samples)} npu={len(npu_samples)} "
            f"missing={sorted(input_ids_set - npu_ids_set)[:5]} "
            f"extra={sorted(npu_ids_set - input_ids_set)[:5]}"
        )

    ref_by_id = {str(s["sample_id"]): str(s["ref_f16_raw_output"]) for s in input_samples}
    subset_by_id = {str(s["sample_id"]): str(s.get("subset")) for s in input_samples}
    npu_by_id = {str(s["sample_id"]): s for s in npu_samples}

    pred_path = args.out_dir / f"{args.prefix}_npu_predictions.jsonl"
    npu_raw_by_id: dict[str, str] = {}
    with pred_path.open("w", encoding="utf-8", newline="\n") as fout:
        for s in input_samples:
            sid = str(s["sample_id"])
            cleaned = _strip_eos([int(t) for t in npu_by_id[sid]["output_ids"]], eos_ids)
            text = tok.decode(cleaned, skip_special_tokens=False)
            npu_raw_by_id[sid] = text
            fout.write(
                json.dumps(
                    {
                        "sample_id": sid,
                        "raw_output": text,
                        "prompt_version": "teacher_sft_zero_shot_v1",
                        "model_id": args.model_id,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    gold_total = sum(1 for line in args.gold.open(encoding="utf-8") if line.strip())
    eval_gold_path = args.gold
    ref_ps_path = args.ref_per_sample
    if len(input_ids_set) < gold_total:
        eval_gold_path = args.out_dir / f"{args.prefix}_gold_subset.jsonl"
        _write_filtered_jsonl(args.gold, eval_gold_path, input_ids_set)
        ref_ps_path = args.out_dir / f"{args.prefix}_ref_per_sample_subset.jsonl"
        _write_filtered_jsonl(args.ref_per_sample, ref_ps_path, input_ids_set)

    npu_eval_path = args.out_dir / f"{args.prefix}_eval_npu_om.json"
    npu_ps_path = args.out_dir / f"{args.prefix}_per_sample_npu_om.jsonl"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "eval.eval_nlu",
            "--gold",
            str(eval_gold_path),
            "--predictions",
            str(pred_path),
            "--output",
            str(npu_eval_path),
            "--per-sample-output",
            str(npu_ps_path),
        ],
        check=True,
    )

    pair_spec_path = args.out_dir / f"{args.prefix}_pair_spec.json"
    pair_spec_path.write_text(
        json.dumps(
            {
                "pairs": [
                    {
                        "name": "ascend_om_fp16_vs_gguf_fp16",
                        "candidate": str(npu_ps_path.resolve()),
                        "baseline": str(ref_ps_path.resolve()),
                    }
                ]
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
    compare_path = args.out_dir / f"{args.prefix}_compare_vs_ref_f16.json"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "eval.compare_runs",
            "--pair-spec",
            str(pair_spec_path),
            "--output",
            str(compare_path),
        ],
        check=True,
    )

    npu_report = json.loads(npu_eval_path.read_text(encoding="utf-8"))
    ref_report = json.loads(args.ref_eval_report.read_text(encoding="utf-8"))
    compare_report = json.loads(compare_path.read_text(encoding="utf-8"))
    pair = compare_report["pairs"][0]

    npu_em_by_id = _load_per_sample_em(npu_ps_path)
    ref_em_by_id = _load_per_sample_em(ref_ps_path)

    exact_text_matches = 0
    text_diff_count = 0
    em_flip_count = 0
    diffs: list[dict[str, Any]] = []
    for s in input_samples:
        sid = str(s["sample_id"])
        ref_raw = ref_by_id[sid]
        npu_raw = npu_raw_by_id[sid]
        same_text = npu_raw == ref_raw
        ref_em = ref_em_by_id[sid]
        npu_em = npu_em_by_id[sid]
        flipped = npu_em != ref_em
        if same_text:
            exact_text_matches += 1
        else:
            text_diff_count += 1
        if flipped:
            em_flip_count += 1
        if not same_text or flipped:
            diffs.append(
                {
                    "sample_id": sid,
                    "subset": subset_by_id[sid],
                    "ref_em": ref_em,
                    "npu_em": npu_em,
                    "em_flipped": flipped,
                    "ref_raw_output": ref_raw,
                    "npu_raw_output": npu_raw,
                }
            )

    by_subset: dict[str, Any] = {}
    for key in SUBSET_ORDER:
        if key in npu_report["by_subset"]:
            entry: dict[str, Any] = {"npu_om": _extract_subset(npu_report["by_subset"][key])}
            if key in ref_report["by_subset"]:
                entry["ref_f16"] = _extract_subset(ref_report["by_subset"][key])
            by_subset[key] = entry

    summary = {
        "n": len(input_samples),
        "model_id": args.model_id,
        "om_path": npu_payload.get("om_path"),
        "om_sha256": npu_payload.get("om_sha256"),
        "exact_text_matches": exact_text_matches,
        "exact_text_match_rate": round(exact_text_matches / len(input_samples), 6),
        "text_diff_count": text_diff_count,
        "em_flip_count": em_flip_count,
        "npu_overall": _extract_overall(npu_report),
        "ref_overall": _extract_overall(ref_report),
        "by_subset": by_subset,
        "paired_comparison": {
            "name": pair["name"],
            "n_samples": pair["n_samples"],
            "n_groups": pair["n_groups"],
            "difference_pp": pair["difference_pp"],
            "both_correct": pair["both_correct"],
            "both_wrong": pair["both_wrong"],
            "b": pair["b"],
            "c": pair["c"],
            "mcnemar_exact_two_sided_p": pair["mcnemar_exact_two_sided_p"],
            "bootstrap_ci95_pp": pair["bootstrap_ci95_pp"],
        },
        "npu_runtime_summary": npu_payload.get("summary"),
        "npu_telemetry": npu_payload.get("telemetry"),
        "load_file_ms": npu_payload.get("load_file_ms"),
        "load_total_ms": npu_payload.get("load_total_ms"),
        "mem_after_load": npu_payload.get("mem_after_load"),
        "mem_after_dev": npu_payload.get("mem_after_dev"),
        "diffs": diffs,
    }
    summary_path = args.out_dir / f"{args.prefix}_comparison_summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    npu_ov = summary["npu_overall"]
    ref_ov = summary["ref_overall"]
    print(f"=== {args.prefix.upper()} COMPARISON SUMMARY ({summary['n']} samples) ===")
    print(
        f"Exact raw-text match vs dev_05b_best_f16: "
        f"{exact_text_matches}/{summary['n']} ({summary['exact_text_match_rate'] * 100:.2f}%)"
    )
    print(f"Text diffs: {text_diff_count} | EM flips: {em_flip_count}")
    print(
        f"NPU OM : EM={npu_ov['em_percent']:.2f}% ({npu_ov['em_correct']}/{npu_ov['n']}) "
        f"SlotF1={npu_ov['slot_micro_f1']:.4f} "
        f"ID_Intent={npu_ov['id_intent_accuracy']:.4f} "
        f"RejectF1={npu_ov['reject_f1']:.4f} ClarifyF1={npu_ov['clarify_f1']:.4f} "
        f"JSON={npu_ov['json_parse_success_rate'] * 100:.2f}% "
        f"Schema={npu_ov['schema_valid_rate'] * 100:.2f}%"
    )
    print(
        f"REF F16: EM={ref_ov['em_percent']:.2f}% ({ref_ov['em_correct']}/{ref_ov['n']}) "
        f"SlotF1={ref_ov['slot_micro_f1']:.4f} "
        f"ID_Intent={ref_ov['id_intent_accuracy']:.4f} "
        f"RejectF1={ref_ov['reject_f1']:.4f} ClarifyF1={ref_ov['clarify_f1']:.4f} "
        f"JSON={ref_ov['json_parse_success_rate'] * 100:.2f}% "
        f"Schema={ref_ov['schema_valid_rate'] * 100:.2f}%"
    )
    print(
        f"Paired : diff={pair['difference_pp']:+.2f}pp "
        f"95%CI=[{pair['bootstrap_ci95_pp'][0]:+.2f}, {pair['bootstrap_ci95_pp'][1]:+.2f}] "
        f"b={pair['b']} c={pair['c']} p={pair['mcnemar_exact_two_sided_p']:.4g}"
    )
    print(f"Summary saved: {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
