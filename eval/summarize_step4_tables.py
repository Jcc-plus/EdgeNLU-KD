"""Generate reproducible Table 1, Table 2, and confirmatory summaries from saved reports."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _pct(value: float | None) -> str:
    return "N/A" if value is None else f"{100.0 * value:.2f}%"


def _pct_direct(value: float | None) -> str:
    return "N/A" if value is None else f"{value:.2f}%"


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _subset_em(report: dict[str, Any], name: str) -> float | None:
    sub = report.get("by_subset", {}).get(name)
    return float(sub["em_percent"]) if sub else None


def _subset_slot_f1(report: dict[str, Any], name: str) -> float | None:
    sub = report.get("by_subset", {}).get(name)
    return float(sub["slot_micro"]["f1"]) if sub else None


def build_summary(
    manifest: dict[str, Any],
    results_root: Path,
    confirmatory: dict[str, Any] | None,
) -> tuple[dict[str, Any], str]:
    t1_rows: list[dict[str, Any]] = []
    t2_rows: list[dict[str, Any]] = []

    for entry in manifest["locked_test_runs"]:
        run_id = entry["run_id"]
        report_path = results_root / run_id / "eval_report.json"
        summary_path = results_root / run_id / "eval_summary.json"
        if not report_path.is_file():
            continue
        report = _load_json(report_path)
        run_summary = _load_json(summary_path) if summary_path.is_file() else {}
        overall = report["overall"]
        id_em = _subset_em(report, "id")
        asr_em = _subset_em(report, "asr")
        id_intent = report.get("by_subset", {}).get("id", {}).get("id_intent_accuracy")
        record = {
            "run_id": run_id,
            "label": entry.get("label", run_id),
            "table": entry.get("table"),
            "note": entry.get("note", ""),
            "evaluated_n": report["evaluated_n"],
            "overall_em_percent": overall["em_percent"],
            "overall_em_correct": overall["em_correct"],
            "id_intent_accuracy": id_intent,
            "id_slot_f1": _subset_slot_f1(report, "id"),
            "id_em_percent": id_em,
            "mt_em_percent": _subset_em(report, "multi_turn"),
            "asr_em_percent": asr_em,
            "asr_minus_id_pp": (asr_em - id_em)
            if (asr_em is not None and id_em is not None)
            else None,
            "ood_em_percent": _subset_em(report, "ood"),
            "reject_f1": overall["reject"]["f1"],
            "clarify_f1": overall["clarify"]["f1"],
            "json_parse_success_rate": overall["json_parse_success_rate"],
            "schema_valid_rate": overall["schema_valid_rate"],
            "json_parse_fail_count": overall["json_parse_fail_count"],
            "gguf_mb": run_summary.get("gguf_mb"),
            "gbnf_enabled": run_summary.get("gbnf_enabled", False),
            "support_applied": report.get("support_applied", False),
        }
        if entry.get("table") == 1 or entry.get("tables") and 1 in entry["tables"]:
            t1_rows.append(record)
        if entry.get("table") == 2 or entry.get("tables") and 2 in entry["tables"]:
            t2_rows.append(record)

    lines: list[str] = []
    lines.append("## 表 1｜后训练与白盒蒸馏消融表（Locked Test n=800 统一终评）")
    lines.append("")
    lines.append(
        "| 模型 / 方法 | 全集 EM | ID Intent Acc | ID Slot F1 | ID EM | 多意图/短多轮 EM "
        "| 合成 ASR EM (较 ID) | OOD EM | Reject F1 | Clarify F1 | JSON 合法率 | 备注 |"
    )
    lines.append(
        "| :--- | :---: | :---: | :---: | :---: | :---: | "
        ":---: | :---: | :---: | :---: | :---: | :--- |"
    )
    for row in t1_rows:
        if row["support_applied"]:
            all_em_s = "N/A"
            mt_s = ood_s = rej_s = cla_s = "N/A"
            asr_s = _pct_direct(row["asr_em_percent"])
            note = f"{row['note']} (supported n={row['evaluated_n']})"
        else:
            all_em_s = f"{row['overall_em_percent']:.2f}% ({row['overall_em_correct']})"
            mt_s = _pct_direct(row["mt_em_percent"])
            ood_s = _pct_direct(row["ood_em_percent"])
            rej_s = _pct(row["reject_f1"])
            cla_s = _pct(row["clarify_f1"])
            delta_s = (
                f"{row['asr_minus_id_pp']:+.2f} pp" if row["asr_minus_id_pp"] is not None else "N/A"
            )
            asr_s = f"{_pct_direct(row['asr_em_percent'])} ({delta_s})"
            note = row["note"]
        lines.append(
            f"| {row['label']} | {all_em_s} | {_pct(row['id_intent_accuracy'])} "
            f"| {_pct(row['id_slot_f1'])} | {_pct_direct(row['id_em_percent'])} | {mt_s} "
            f"| {asr_s} | {ood_s} | {rej_s} | {cla_s} | {_pct(row['json_parse_success_rate'])} "
            f"| {note} |"
        )

    lines.append("")
    lines.append("## 表 2｜低比特量化掉点与恢复对比表（Locked Test n=800 统一终评）")
    lines.append("")
    lines.append(
        "| 量化 / 恢复方案 | 体积 (MB) | 全集 EM | ID EM | ID Slot F1 | 合成 ASR EM "
        "| OOD EM | Reject F1 | Clarify F1 | JSON 合法率 | 备注 |"
    )
    lines.append(
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |"
    )
    for row in t2_rows:
        vol_s = f"{row['gguf_mb']:.1f}" if row["gguf_mb"] is not None else "—"
        lines.append(
            f"| {row['label']} | {vol_s} | {row['overall_em_percent']:.2f}% "
            f"({row['overall_em_correct']}) "
            f"| {_pct_direct(row['id_em_percent'])} | {_pct(row['id_slot_f1'])} "
            f"| {_pct_direct(row['asr_em_percent'])} | {_pct_direct(row['ood_em_percent'])} "
            f"| {_pct(row['reject_f1'])} | {_pct(row['clarify_f1'])} "
            f"| {_pct(row['json_parse_success_rate'])} | {row['note']} |"
        )

    for skipped_gbnf in manifest.get("gbnf_not_admitted", []):
        lines.append(
            f"| {skipped_gbnf['label']} | — | 未启用 | — | — | — | — | — | — | — "
            f"| {skipped_gbnf['reason']} |"
        )

    if confirmatory is not None:
        lines.append("")
        lines.append(
            "## 四组预注册确认性配对检验（GBNF OFF，Holm-Bonferroni α=0.05，10k 组 Bootstrap）"
        )
        lines.append("")
        lines.append(
            "| 对比组 | EM 差值 (pp) | 95% CI (pp) | 胜/负 (`b/c`) | 原始 McNemar `p` "
            "| Holm 校正 `p` | 正向显著 |"
        )
        lines.append("| :--- | ---: | :---: | :---: | ---: | ---: | :---: |")
        for pair in confirmatory.get("pairs", []):
            ci = pair["bootstrap_ci95_pp"]
            lines.append(
                f"| `{pair['name']}` | {pair['difference_pp']:+.2f} "
                f"| `[{ci[0]:+.2f}, {ci[1]:+.2f}]` | {pair['b']} / {pair['c']} "
                f"| `{pair['mcnemar_exact_two_sided_p']:.6g}` | `{pair['holm_adjusted_p']:.6g}` "
                f"| {'是' if pair['positive_and_significant'] else '否'} |"
            )

    payload = {
        "schema_version": 1,
        "table1": t1_rows,
        "table2": t2_rows,
        "gbnf_not_admitted": manifest.get("gbnf_not_admitted", []),
        "confirmatory": confirmatory,
    }
    return payload, "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--results-root", type=Path, required=True)
    parser.add_argument("--confirmatory", type=Path)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-md", type=Path, required=True)
    args = parser.parse_args(argv)
    manifest = _load_json(args.manifest)
    confirmatory = (
        _load_json(args.confirmatory) if args.confirmatory and args.confirmatory.is_file() else None
    )
    payload, md = build_summary(manifest, args.results_root, confirmatory)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.write_text(md, encoding="utf-8", newline="\n")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
