#!/usr/bin/env python3
"""Generate publication-grade Step 6 figures from verified JSON summaries.

Reads ONLY:
  - results/step4_table1_table2_summary.json
  - results/step5_ascend_summary.json

Emits 3 PNG figures into --out-dir (default: results/figures):
  1. fig1_posttrain_ablation.png
  2. fig2_quantization_recovery.png
  3. fig3_ascend_pareto.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_STEP4_JSON = PROJECT_ROOT / "results" / "step4_table1_table2_summary.json"
DEFAULT_STEP5_JSON = PROJECT_ROOT / "results" / "step5_ascend_summary.json"
DEFAULT_OUT_DIR = PROJECT_ROOT / "results" / "figures"

# Colorblind-safe restrained academic palette
PALETTE = {
    "slate": "#475569",
    "muted": "#94a3b8",
    "blue": "#2563eb",
    "sky": "#0284c7",
    "teal": "#0d9488",
    "amber": "#d97706",
    "coral": "#e11d48",
    "violet": "#7c3aed",
    "dark": "#0f172a",
    "grid": "#e2e8f0",
    "bg": "#ffffff",
}


def _configure_style() -> str:
    """Pick an installed CJK font when available and apply clean figure defaults."""
    candidates = [
        "Microsoft YaHei",
        "SimHei",
        "Noto Sans CJK SC",
        "PingFang SC",
        "Source Han Sans SC",
        "DejaVu Sans",
    ]
    installed = {f.name for f in fm.fontManager.ttflist}
    chosen = next((name for name in candidates if name in installed), "DejaVu Sans")
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [chosen, "DejaVu Sans"],
            "axes.unicode_minus": False,
            "figure.facecolor": PALETTE["bg"],
            "axes.facecolor": PALETTE["bg"],
            "axes.edgecolor": "#cbd5e1",
            "axes.linewidth": 0.9,
            "axes.grid": True,
            "grid.color": PALETTE["grid"],
            "grid.linewidth": 0.7,
            "grid.linestyle": "--",
            "axes.axisbelow": True,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": "#334155",
            "ytick.color": "#334155",
            "text.color": PALETTE["dark"],
            "legend.frameon": True,
            "legend.facecolor": "#f8fafc",
            "legend.edgecolor": "#cbd5e1",
        }
    )
    return chosen


def _by_id(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {r["run_id"]: r for r in rows}


def plot_fig1_posttrain_ablation(step4: dict[str, Any], out_path: Path, dpi: int) -> None:
    t1 = _by_id(step4["table1"])
    order = [
        ("t1_05b_base_fs5", "0.5B\n未微调", PALETTE["muted"]),
        ("t1_15b_base_fs5", "1.5B\n未微调", PALETTE["muted"]),
        ("t1_05b_lora_sft", "0.5B\nLoRA SFT", PALETTE["sky"]),
        ("t1_05b_full_sft", "0.5B\nFull SFT", PALETTE["sky"]),
        ("t1_05b_forward_kl_kd", "0.5B\nFwd-KL KD", PALETTE["teal"]),
        ("t1_05b_reverse_kl_kd", "0.5B\nRev-KL KD", PALETTE["teal"]),
        ("t1_05b_best_kd_simpo", "0.5B\nKD+SimPO v3", PALETTE["blue"]),
    ]
    teacher_em = t1["t1_teacher_7b_lora"]["overall_em_percent"]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.8, 5.4), gridspec_kw={"width_ratios": [1.12, 1.18]}
    )
    fig.subplots_adjust(top=0.80, bottom=0.19, left=0.06, right=0.98, wspace=0.22)

    # Panel A: Overall EM on Locked Test (n=800)
    labels = [x[1] for x in order]
    ems = [t1[x[0]]["overall_em_percent"] for x in order]
    colors = [x[2] for x in order]
    x = np.arange(len(order))
    bars = ax1.bar(x, ems, width=0.64, color=colors, edgecolor="white", linewidth=0.6)
    ax1.axhline(teacher_em, color=PALETTE["coral"], linestyle="--", linewidth=1.4)
    ax1.text(
        0.02,
        teacher_em + 1.8,
        f"7B 教师参考：{teacher_em:.2f}%",
        color=PALETTE["coral"],
        fontsize=8.8,
        fontweight="bold",
        transform=ax1.get_yaxis_transform(),
    )
    for bar, val in zip(bars, ems, strict=True):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            val + 1.2,
            f"{val:.2f}%",
            ha="center",
            va="bottom",
            fontsize=8.3,
            fontweight="bold" if val > 70 else "normal",
        )
    # Highlight confirmed SimPO gain
    simpo_pair = next(
        p for p in step4["confirmatory"]["pairs"] if p["name"] == "kd_simpo_vs_best_kd"
    )
    ax1.annotate(
        f"+{simpo_pair['difference_pp']:.2f} pp\nHolm p={simpo_pair['holm_adjusted_p']:.4f}",
        xy=(6, ems[6] - 0.5),
        xytext=(4.35, 86.0),
        ha="center",
        fontsize=8.0,
        fontweight="bold",
        color=PALETTE["blue"],
        bbox={"boxstyle": "round,pad=0.3", "fc": "#eff6ff", "ec": PALETTE["blue"], "lw": 0.8},
        arrowprops={"arrowstyle": "->", "color": PALETTE["blue"], "lw": 1.1},
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.3)
    ax1.set_ylabel("全集规范化 EM（%，n=800）", fontsize=9.8)
    ax1.set_ylim(0, 96)
    ax1.set_title("(a) Locked Test 全集 EM 消融", fontsize=11, fontweight="bold", pad=10)

    # Panel B: Subset breakdown showing SimPO trade-off
    metrics = [
        ("ID EM", "id_em_percent", 1.0),
        ("多轮 EM", "mt_em_percent", 1.0),
        ("ASR EM", "asr_em_percent", 1.0),
        ("OOD EM", "ood_em_percent", 1.0),
        ("Reject F1", "reject_f1", 100.0),
        ("Clarify F1", "clarify_f1", 100.0),
    ]
    comp_models = [
        ("t1_05b_lora_sft", "LoRA SFT", PALETTE["slate"]),
        ("t1_05b_reverse_kl_kd", "Reverse-KL KD", PALETTE["teal"]),
        ("t1_05b_best_kd_simpo", "KD + SimPO v3", PALETTE["blue"]),
        ("t1_teacher_7b_lora", "7B Teacher", PALETTE["coral"]),
    ]
    mx = np.arange(len(metrics))
    w = 0.19
    for idx, (rid, mlabel, col) in enumerate(comp_models):
        vals = [float(t1[rid][k]) * scale for _, k, scale in metrics]
        offset = (idx - 1.5) * w
        ax2.bar(mx + offset, vals, width=w, label=mlabel, color=col, edgecolor="white", lw=0.4)
    ax2.set_xticks(mx)
    ax2.set_xticklabels([m[0] for m in metrics], fontsize=8.8)
    ax2.set_ylabel("得分（%）", fontsize=9.8)
    ax2.set_ylim(0, 108)
    ax2.set_title(
        "(b) 子集与边界权衡（单意图提升 vs 多轮/OOD 回落）", fontsize=11, fontweight="bold", pad=10
    )
    ax2.legend(loc="upper right", ncol=2, fontsize=8.2)

    fig.suptitle(
        "图 1｜后训练与白盒蒸馏消融对比（Locked Test n=800，PyTorch BF16，rep_pen=1.0）",
        fontsize=13,
        fontweight="bold",
        y=0.95,
    )
    fig.text(
        0.5,
        0.025,
        "注：MiniRBT-H256 仅支持 n=143 子集（ID EM 88.76% / Slot F1 95.74%），"
        "不纳入全集柱状图；best_kd_vs_best_sft 差值 +0.00 pp（p=1.0）；"
        "kd_simpo_vs_best_kd 是唯一 Holm 显著正向提升。",
        ha="center",
        fontsize=8.2,
        color="#475569",
    )
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def plot_fig2_quantization_recovery(step4: dict[str, Any], out_path: Path, dpi: int) -> None:
    t2 = _by_id(step4["table2"])
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.6, 5.4), gridspec_kw={"width_ratios": [1.10, 1.15]}
    )
    fig.subplots_adjust(top=0.80, bottom=0.19, left=0.065, right=0.98, wspace=0.22)

    # Panel A: Size (MB) vs Overall EM (%) with non-overlapping leader arrows
    points = [
        (
            "t2_05b_best_fp16",
            "0.5B FP16\n948 MB | 72.12%",
            (948.1, 72.125),
            (890, 56),
            PALETTE["dark"],
            "o",
            95,
            "center",
        ),
        (
            "t2_05b_q8_0",
            "0.5B Q8_0\n506 MB | 71.75%",
            (506.47, 71.75),
            (645, 72),
            PALETTE["sky"],
            "o",
            85,
            "center",
        ),
        (
            "t2_05b_q4_k_m",
            "Q4_K_M (379 MB)\n71.38%",
            (379.38, 71.375),
            (510, 48),
            PALETTE["teal"],
            "s",
            95,
            "center",
        ),
        (
            "t2_05b_q4_k_m_imatrix",
            "Q4_K_M+imatrix\n379 MB | 72.38%",
            (379.38, 72.375),
            (420, 81),
            PALETTE["blue"],
            "*",
            220,
            "center",
        ),
        (
            "t2_05b_q4_0_rtn",
            "Q4_0 RTN\n336 MB | 67.62%",
            (335.85, 67.625),
            (340, 42),
            PALETTE["amber"],
            "^",
            95,
            "center",
        ),
        (
            "t2_05b_q4_0_qat_to_q4_0",
            "Q4_0 QAT\n336 MB | 67.75%",
            (335.85, 67.75),
            (275, 59),
            PALETTE["coral"],
            "D",
            80,
            "left",
        ),
        (
            "t2_15b_base_q4_k_m",
            "1.5B 未微调 Q4_K_M\n940 MB | 5.88%",
            (940.38, 5.875),
            (760, 14),
            PALETTE["muted"],
            "X",
            105,
            "center",
        ),
    ]
    # Connect main PTQ curve for 0.5B
    ptq_ids = ["t2_05b_best_fp16", "t2_05b_q8_0", "t2_05b_q4_k_m", "t2_05b_q4_0_rtn"]
    ax1.plot(
        [t2[i]["gguf_mb"] for i in ptq_ids],
        [t2[i]["overall_em_percent"] for i in ptq_ids],
        color="#cbd5e1",
        linestyle="--",
        linewidth=1.3,
        zorder=1,
    )
    for rid, txt, xy, xytext, col, marker, size, ha in points:
        row = t2[rid]
        ax1.scatter(
            row["gguf_mb"],
            row["overall_em_percent"],
            s=size,
            color=col,
            marker=marker,
            edgecolor="white",
            linewidth=0.8,
            zorder=3,
        )
        ax1.annotate(
            txt,
            xy=xy,
            xytext=xytext,
            textcoords="data",
            fontsize=7.8,
            color=col if col != PALETTE["muted"] else "#475569",
            fontweight="bold" if rid == "t2_05b_q4_k_m_imatrix" else "normal",
            ha=ha,
            va="center",
            arrowprops={"arrowstyle": "-", "color": "#94a3b8", "lw": 0.8},
        )
    ax1.set_xlim(250, 1050)
    ax1.set_ylim(0, 90)
    ax1.set_xlabel("GGUF 模型体积（MB）", fontsize=9.8)
    ax1.set_ylabel("全集规范化 EM（%，n=800）", fontsize=9.8)
    ax1.set_title(
        "(a) 模型体积 vs 精度（2.5× 压缩近乎无损）", fontsize=11, fontweight="bold", pad=10
    )

    # Panel B: Resilience across key subsets / boundary F1
    metrics = [
        ("全集 EM", "overall_em_percent", 1.0),
        ("ID EM", "id_em_percent", 1.0),
        ("ASR EM", "asr_em_percent", 1.0),
        ("Reject F1", "reject_f1", 100.0),
        ("Clarify F1", "clarify_f1", 100.0),
    ]
    comp = [
        ("t2_05b_best_fp16", "FP16 (948 MB)", PALETTE["slate"]),
        ("t2_05b_q4_0_rtn", "Q4_0 RTN (336 MB)", PALETTE["amber"]),
        ("t2_05b_q4_0_qat_to_q4_0", "Q4_0 QAT (336 MB)", PALETTE["coral"]),
        ("t2_05b_q4_k_m", "Q4_K_M (379 MB)", PALETTE["teal"]),
        ("t2_05b_q4_k_m_imatrix", "Q4_K_M+imatrix", PALETTE["blue"]),
    ]
    mx = np.arange(len(metrics))
    w = 0.16
    for idx, (rid, mlabel, col) in enumerate(comp):
        vals = [float(t2[rid][k]) * scale for _, k, scale in metrics]
        ax2.bar(
            mx + (idx - 2.0) * w, vals, width=w, label=mlabel, color=col, edgecolor="white", lw=0.4
        )
    ax2.set_xticks(mx)
    ax2.set_xticklabels([m[0] for m in metrics], fontsize=8.8)
    ax2.set_ylabel("得分（%）", fontsize=9.8)
    ax2.set_ylim(0, 110)
    ax2.set_title("(b) 低比特掉点定位与边界 F1 保护效果", fontsize=11, fontweight="bold", pad=10)
    ax2.legend(loc="upper center", ncol=3, fontsize=7.6)

    fig.suptitle(
        "图 2｜低比特量化掉点与恢复对比（Locked Test n=800，llama.cpp GGUF）",
        fontsize=13,
        fontweight="bold",
        y=0.95,
    )
    fig.text(
        0.5,
        0.025,
        "注：q4_0_qat_vs_q4_0_ptq +0.12 pp（p=1.0）；"
        "q4_k_m_imatrix_vs_q4_k_m +1.00 pp（Holm p=0.874），均未达统计显著；"
        "GBNF 在 Dev 上因重复 JSON 键（PF=2）未通过准入，故未启用。",
        ha="center",
        fontsize=8.1,
        color="#475569",
    )
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def plot_fig3_ascend_pareto(step5: dict[str, Any], out_path: Path, dpi: int) -> None:
    mr = step5["minirbt_h256_npu_fp16_om"]
    qwen = step5["qwen25_05b_l24_npu_fp16_om"]["phase_c_stress100"]
    probes = step5["llama_cpp_arm_cpu_probes"]
    pa = probes["probe_a_05b_q4_k_m_off"]
    pb = probes["probe_b_05b_q4_k_m_on"]
    pc = probes["probe_c_15b_q4_k_m_on"]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.8, 5.5), gridspec_kw={"width_ratios": [1.15, 1.05]}
    )
    fig.subplots_adjust(top=0.80, bottom=0.20, left=0.065, right=0.97, wspace=0.27)

    # Panel A: E2E P50 (log ms) vs Accuracy (%) with clean non-overlapping callouts
    pts = [
        (
            mr["e2e_p50_ms_mean"],
            mr["locked_test_id_em_percent"],
            "MiniRBT NPU .om\n9.1 ms | ID EM 88.8%*",
            (18, 76),
            PALETTE["violet"],
            "D",
            100,
            "left",
        ),
        (
            qwen["on"]["e2e_p50_ms"],
            72.125,
            "0.5B 24L NPU .om (Cache ON)\n2.65 s | 全集 EM 72.1%",
            (130, 56),
            PALETTE["blue"],
            "*",
            220,
            "center",
        ),
        (
            qwen["off"]["e2e_p50_ms"],
            72.125,
            "0.5B 24L NPU .om (OFF)\n4.01 s",
            (1600, 89),
            PALETTE["sky"],
            "o",
            95,
            "center",
        ),
        (
            pb["e2e_p50_ms"],
            71.375,
            "0.5B Q4_K_M CPU (ON, 探针)\n11.3 s | 全集 EM 71.4%",
            (12000, 46),
            PALETTE["teal"],
            "s",
            95,
            "center",
        ),
        (
            pa["e2e_p50_ms"],
            71.375,
            "0.5B Q4_K_M CPU (OFF, 探针)\n41.7 s",
            (28000, 89),
            PALETTE["amber"],
            "^",
            95,
            "center",
        ),
        (
            pc["e2e_p50_ms"],
            5.875,
            "1.5B 未微调 Q4_K_M CPU (ON, 探针)\n27.8 s | 全集 EM 5.9%",
            (2000, 18),
            PALETTE["muted"],
            "X",
            105,
            "center",
        ),
    ]
    for lat, acc, txt, xytext, col, marker, size, ha in pts:
        ax1.scatter(lat, acc, s=size, color=col, marker=marker, edgecolor="white", lw=0.8, zorder=3)
        ax1.annotate(
            txt,
            xy=(lat, acc),
            xytext=xytext,
            textcoords="data",
            fontsize=7.6,
            color=col if col != PALETTE["muted"] else "#475569",
            fontweight="bold" if "Cache ON" in txt else "normal",
            ha=ha,
            va="center",
            arrowprops={"arrowstyle": "-", "color": "#94a3b8", "lw": 0.8},
        )
    ax1.set_xscale("log")
    ax1.set_xlim(5, 110000)
    ax1.set_ylim(0, 102)
    ax1.set_xlabel("端到端延迟 P50（ms，对数坐标）", fontsize=9.8)
    ax1.set_ylabel("Locked Test 准确率（%）", fontsize=9.8)
    ax1.set_title("(a) 昇腾 310B4 跨架构延迟–精度 Pareto", fontsize=11, fontweight="bold", pad=10)

    # Panel B: TTFT P50 comparison
    cats = [
        "0.5B NPU .om\nCache ON",
        "0.5B NPU .om\nCache OFF",
        "0.5B CPU\nON (探针)",
        "0.5B CPU\nOFF (探针)",
        "1.5B CPU\nON (探针)",
    ]
    ttfts = [
        qwen["on"]["ttft_p50_ms"],
        qwen["off"]["ttft_p50_ms"],
        pb["ttft_p50_ms"],
        pa["ttft_p50_ms"],
        pc["ttft_p50_ms"],
    ]
    bcols = [PALETTE["blue"], PALETTE["sky"], PALETTE["teal"], PALETTE["amber"], PALETTE["muted"]]
    bx = np.arange(len(cats))
    bars = ax2.bar(bx, ttfts, width=0.58, color=bcols, edgecolor="white", lw=0.6)
    ax2.set_yscale("log")
    ax2.set_ylim(100, 380000)
    for bar, val in zip(bars, ttfts, strict=True):
        label = f"{val:.0f} ms" if val < 1000 else f"{val / 1000:.2f} s"
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            val * 1.22,
            label,
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
        )
    # Place summary callout cleanly in upper-left empty space above short NPU bars
    ax2.text(
        0.04,
        0.95,
        "NPU 相对 CPU Prefill 加速：22.6× (OFF) / 26.4× (ON)\n"
        "NPU Prefix Cache：TTFT 5.29× | J/q 总 36.4→24.6（净 7.2→4.7）",
        transform=ax2.transAxes,
        ha="left",
        va="top",
        fontsize=7.7,
        color=PALETTE["dark"],
        bbox={"boxstyle": "round,pad=0.35", "fc": "#f1f5f9", "ec": "#cbd5e1", "lw": 0.8},
    )
    ax2.set_xticks(bx)
    ax2.set_xticklabels(cats, fontsize=8.0)
    ax2.set_ylabel("首 Token 时延 TTFT P50（ms，对数坐标）", fontsize=9.8)
    ax2.set_title(
        "(b) Prefill 时延对比（NPU .om vs ARM CPU）", fontsize=11, fontweight="bold", pad=10
    )

    fig.suptitle(
        "图 3｜昇腾 310B4 真机部署性能、精度与 Prefix Cache 收益（TW-T609 暂停未测）",
        fontsize=13,
        fontweight="bold",
        y=0.95,
    )
    fig.text(
        0.5,
        0.025,
        "*MiniRBT 仅支持单/多轮子集（n=143，ID EM 88.76%），不与其他生成式全集 EM 直接混比；"
        "NPU 24L .om 精度由 Dev-500 与 FP16 GGUF 99.40% 逐字符对齐验证；\n"
        "CPU 行来自 n=3–5 短探针（长压测已停）；npu-smi 仅反映 NPU 设备轨能耗"
        "（MiniRBT 0.075 J/q 总 / 0.011 J/q 净），不含 CPU/整板功耗。",
        ha="center",
        fontsize=7.9,
        color="#475569",
    )
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--step4-json", type=Path, default=DEFAULT_STEP4_JSON)
    ap.add_argument("--step5-json", type=Path, default=DEFAULT_STEP5_JSON)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--dpi", type=int, default=200)
    args = ap.parse_args()

    font = _configure_style()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    step4 = json.loads(args.step4_json.read_text(encoding="utf-8"))
    step5 = json.loads(args.step5_json.read_text(encoding="utf-8"))

    f1 = args.out_dir / "fig1_posttrain_ablation.png"
    f2 = args.out_dir / "fig2_quantization_recovery.png"
    f3 = args.out_dir / "fig3_ascend_pareto.png"
    plot_fig1_posttrain_ablation(step4, f1, args.dpi)
    plot_fig2_quantization_recovery(step4, f2, args.dpi)
    plot_fig3_ascend_pareto(step5, f3, args.dpi)
    print(f"PLOTS_OK font={font!r} -> {f1.name}, {f2.name}, {f3.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
