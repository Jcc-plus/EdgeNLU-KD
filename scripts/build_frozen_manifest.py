"""Build results/frozen_runs.json deterministically from Dev reports and on-disk SHA-256s."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(4 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def build_manifest(llama_cpp_commit: str) -> dict[str, Any]:
    ds_dir = PROJECT_ROOT / "artifacts" / "datasets" / "edge_nlu_v1"
    dev_quant_dir = Path("/root/rivermind-data/runs/step4_dev_quant")
    gguf_dir = Path("/root/rivermind-data/quant/gguf")
    models_dir = Path("/root/rivermind-data/models")
    runs_dir = Path("/root/rivermind-data/runs")
    mother_dir = runs_dir / "mother_05b_best_merged"
    minirbt_dir = runs_dir / "dev_minirbt_h256_e30"
    om_dir = Path("/root/rivermind-data/deploy/ascend310b")
    gbnf_path = PROJECT_ROOT / "quantization" / "nlu_schema.gbnf"

    best_q4_tag = (dev_quant_dir / "best_q4_winner.txt").read_text(encoding="utf-8").strip()
    q4_map = {
        "q4_k_m": ("Q4_K_M", "dev_05b_q4_k_m", gguf_dir / "05b_best_q4_k_m.gguf"),
        "q4_k_m_imatrix": (
            "Q4_K_M + imatrix",
            "dev_05b_q4_k_m_imatrix",
            gguf_dir / "05b_best_q4_k_m_imatrix.gguf",
        ),
        "q4_0_rtn": ("Q4_0 (RTN)", "dev_05b_q4_0_rtn", gguf_dir / "05b_best_q4_0.gguf"),
        "q4_0_qat": (
            "Q4_0-QAT → Q4_0",
            "dev_05b_q4_0_qat_to_q4_0",
            gguf_dir / "05b_qat_q4_0_to_q4_0.gguf",
        ),
    }
    best_q4_label, best_q4_dev_id, best_q4_gguf = q4_map[best_q4_tag]

    # Check GBNF admission strictly on Dev 500.
    gbnf_sha = sha256_file(gbnf_path)
    q4km_base = load_json(dev_quant_dir / "dev_05b_q4_k_m" / "eval_summary.json")
    q4km_gbnf = load_json(dev_quant_dir / "dev_05b_q4_k_m_gbnf" / "eval_summary.json")
    q4km_gbnf_ok = (
        q4km_gbnf["json_parse_fail_count"] == 0
        and q4km_gbnf["overall_em_percent"] >= q4km_base["overall_em_percent"]
    )
    q4km_delta = q4km_gbnf["overall_em_percent"] - q4km_base["overall_em_percent"]

    if best_q4_tag == "q4_k_m":
        best_gbnf_ok = q4km_gbnf_ok
        best_delta = q4km_delta
        best_gbnf_summary = q4km_gbnf
    else:
        best_base = load_json(dev_quant_dir / best_q4_dev_id / "eval_summary.json")
        best_gbnf_summary = load_json(dev_quant_dir / "dev_05b_best_q4_gbnf" / "eval_summary.json")
        best_gbnf_ok = (
            best_gbnf_summary["json_parse_fail_count"] == 0
            and best_gbnf_summary["overall_em_percent"] >= best_base["overall_em_percent"]
        )
        best_delta = best_gbnf_summary["overall_em_percent"] - best_base["overall_em_percent"]

    gbnf_not_admitted: list[dict[str, Any]] = []
    admitted_gbnf_runs: list[dict[str, Any]] = []

    if best_gbnf_ok:
        admitted_gbnf_runs.append(
            {
                "run_id": "t2_05b_best_q4_gbnf",
                "label": f"`0.5B` 最佳 Q4 ({best_q4_label}) + GBNF",
                "table": 2,
                "backend": "llama_cpp_gguf",
                "gguf_path": str(best_q4_gguf),
                "gguf_sha256": sha256_file(best_q4_gguf),
                "tokenizer_path": str(mother_dir),
                "prompt_mode": "zero_shot",
                "gbnf_path": "quantization/nlu_schema.gbnf",
                "gbnf_sha256": gbnf_sha,
                "ngl": 99,
                "ctx_size": 4096,
                "max_new_tokens": 128,
                "note": f"Dev 准入通过 (ΔEM {best_delta:+.2f} pp, PF=0)",
            }
        )
    else:
        gbnf_not_admitted.append(
            {
                "label": f"`0.5B` 最佳 Q4 ({best_q4_label}) + GBNF",
                "reason": (
                    f"Dev 未通过准入 (PF={best_gbnf_summary['json_parse_fail_count']}, "
                    f"ΔEM={best_delta:+.2f} pp)"
                ),
            }
        )

    if best_q4_tag != "q4_k_m":
        if q4km_gbnf_ok:
            admitted_gbnf_runs.append(
                {
                    "run_id": "t2_05b_q4_k_m_gbnf",
                    "label": "`0.5B` 公共 Q4_K_M + GBNF",
                    "table": 2,
                    "backend": "llama_cpp_gguf",
                    "gguf_path": str(gguf_dir / "05b_best_q4_k_m.gguf"),
                    "gguf_sha256": sha256_file(gguf_dir / "05b_best_q4_k_m.gguf"),
                    "tokenizer_path": str(mother_dir),
                    "prompt_mode": "zero_shot",
                    "gbnf_path": "quantization/nlu_schema.gbnf",
                    "gbnf_sha256": gbnf_sha,
                    "ngl": 99,
                    "ctx_size": 4096,
                    "max_new_tokens": 128,
                    "note": f"Dev 准入通过 (ΔEM {q4km_delta:+.2f} pp, PF=0)",
                }
            )
        else:
            gbnf_not_admitted.append(
                {
                    "label": "`0.5B` 公共 Q4_K_M + GBNF",
                    "reason": (
                        f"Dev 未通过准入 (PF={q4km_gbnf['json_parse_fail_count']}, "
                        f"ΔEM={q4km_delta:+.2f} pp)"
                    ),
                }
            )

    def adp_sha(run_name: str) -> str:
        return sha256_file(runs_dir / run_name / "final_adapter" / "adapter_model.safetensors")

    locked_test_runs: list[dict[str, Any]] = [
        # ---- Table 1 (9 runs) ----
        {
            "run_id": "t1_teacher_7b_lora",
            "label": "`Qwen2.5-7B` Teacher (LoRA)",
            "table": 1,
            "backend": "pytorch_zeroshot",
            "model_path": str(models_dir / "Qwen2.5-7B-Instruct"),
            "adapter_path": str(runs_dir / "teacher_lora_e1_b2_ga8_v2" / "final_adapter"),
            "adapter_sha256": adp_sha("teacher_lora_e1_b2_ga8_v2"),
            "batch_size": 16,
            "max_new_tokens": 128,
            "note": "教师参考值 (BF16+SDPA, rep_pen=1.0)",
        },
        {
            "run_id": "t1_minirbt_h256",
            "label": "判别式基线 (`MiniRBT-H256` 30ep)",
            "table": 1,
            "backend": "minirbt_pytorch",
            "model_path": str(models_dir / "minirbt-h256"),
            "checkpoint_path": str(minirbt_dir / "best_model.pt"),
            "checkpoint_sha256": sha256_file(minirbt_dir / "best_model.pt"),
            "device": "cuda",
            "note": "仅比较共同支持的子集",
        },
        {
            "run_id": "t1_05b_base_fs5",
            "label": "`Qwen2.5-0.5B-Instruct` 未微调 (Few-shot)",
            "table": 1,
            "backend": "pytorch_fewshot5",
            "model_path": str(models_dir / "Qwen2.5-0.5B-Instruct"),
            "batch_size": 32,
            "max_new_tokens": 128,
            "note": "未微调学生基线 (step2_fewshot5_v1)",
        },
        {
            "run_id": "t1_15b_base_fs5",
            "label": "`Qwen2.5-1.5B-Instruct` 未微调 (Few-shot)",
            "table": 1,
            "backend": "pytorch_fewshot5",
            "model_path": str(models_dir / "Qwen2.5-1.5B-Instruct"),
            "batch_size": 16,
            "max_new_tokens": 128,
            "note": "跨尺寸未微调基线 (step2_fewshot5_v1)",
        },
        {
            "run_id": "t1_05b_lora_sft",
            "label": "`Qwen2.5-0.5B` LoRA SFT",
            "table": 1,
            "backend": "pytorch_zeroshot",
            "model_path": str(models_dir / "Qwen2.5-0.5B-Instruct"),
            "adapter_path": str(runs_dir / "student_05b_lora_sft_v1" / "final_adapter"),
            "adapter_sha256": adp_sha("student_05b_lora_sft_v1"),
            "batch_size": 32,
            "max_new_tokens": 128,
            "note": "Best SFT (Dev 选型)",
        },
        {
            "run_id": "t1_05b_full_sft",
            "label": "`Qwen2.5-0.5B` Full SFT",
            "table": 1,
            "backend": "pytorch_zeroshot",
            "model_path": str(runs_dir / "student_05b_full_sft_v1" / "final_model"),
            "batch_size": 32,
            "max_new_tokens": 128,
            "note": "全参 SFT 对照",
        },
        {
            "run_id": "t1_05b_forward_kl_kd",
            "label": "`Qwen2.5-0.5B` Forward-KL KD",
            "table": 1,
            "backend": "pytorch_zeroshot",
            "model_path": str(models_dir / "Qwen2.5-0.5B-Instruct"),
            "adapter_path": str(runs_dir / "student_05b_forward_kl_kd_v1" / "final_adapter"),
            "adapter_sha256": adp_sha("student_05b_forward_kl_kd_v1"),
            "batch_size": 32,
            "max_new_tokens": 128,
            "note": "Top-64 + Tail (T=2.0, α=0.5)",
        },
        {
            "run_id": "t1_05b_reverse_kl_kd",
            "label": "`Qwen2.5-0.5B` Reverse-KL KD",
            "table": 1,
            "backend": "pytorch_zeroshot",
            "model_path": str(models_dir / "Qwen2.5-0.5B-Instruct"),
            "adapter_path": str(runs_dir / "student_05b_reverse_kl_kd_v1" / "final_adapter"),
            "adapter_sha256": adp_sha("student_05b_reverse_kl_kd_v1"),
            "batch_size": 32,
            "max_new_tokens": 128,
            "note": "Best KD (Dev 选型)",
        },
        {
            "run_id": "t1_05b_best_kd_simpo",
            "label": "`Qwen2.5-0.5B` Best KD + SimPO (`v3`)",
            "table": 1,
            "backend": "pytorch_zeroshot",
            "model_path": str(models_dir / "Qwen2.5-0.5B-Instruct"),
            "adapter_path": str(runs_dir / "student_05b_reverse_kl_simpo_v3" / "final_adapter"),
            "adapter_sha256": adp_sha("student_05b_reverse_kl_simpo_v3"),
            "batch_size": 32,
            "max_new_tokens": 128,
            "note": "0.5B Best 量化母版 (bo=1, sft_w=1.0, lr=5e-6)",
        },
        # ---- Table 2 (9 unconstrained + admitted GBNF) ----
        {
            "run_id": "t2_05b_best_fp16",
            "label": "`0.5B` Best FP16",
            "table": 2,
            "backend": "llama_cpp_gguf",
            "gguf_path": str(gguf_dir / "05b_best_f16.gguf"),
            "gguf_sha256": sha256_file(gguf_dir / "05b_best_f16.gguf"),
            "tokenizer_path": str(mother_dir),
            "prompt_mode": "zero_shot",
            "ngl": 99,
            "ctx_size": 4096,
            "max_new_tokens": 128,
            "note": "GGUF 无损参考基准",
        },
        {
            "run_id": "t2_05b_matched_fp16_ctrl",
            "label": "`0.5B` 同步数 FP16 对照",
            "table": 2,
            "backend": "llama_cpp_gguf",
            "gguf_path": str(gguf_dir / "05b_matched_fp16_ctrl_f16.gguf"),
            "gguf_sha256": sha256_file(gguf_dir / "05b_matched_fp16_ctrl_f16.gguf"),
            "tokenizer_path": str(mother_dir),
            "prompt_mode": "zero_shot",
            "ngl": 99,
            "ctx_size": 4096,
            "max_new_tokens": 128,
            "note": "同起点 100 步 lr=1.5e-6 无伪量化",
        },
        {
            "run_id": "t2_05b_matched_fp16_to_q4_0",
            "label": "`0.5B` 同步数 FP16 对照 → Q4_0",
            "table": 2,
            "backend": "llama_cpp_gguf",
            "gguf_path": str(gguf_dir / "05b_matched_fp16_ctrl_to_q4_0.gguf"),
            "gguf_sha256": sha256_file(gguf_dir / "05b_matched_fp16_ctrl_to_q4_0.gguf"),
            "tokenizer_path": str(mother_dir),
            "prompt_mode": "zero_shot",
            "ngl": 99,
            "ctx_size": 4096,
            "max_new_tokens": 128,
            "note": "与 QAT → Q4_0 区分训练与伪量化贡献",
        },
        {
            "run_id": "t2_05b_q8_0",
            "label": "`0.5B` Q8_0",
            "table": 2,
            "backend": "llama_cpp_gguf",
            "gguf_path": str(gguf_dir / "05b_best_q8_0.gguf"),
            "gguf_sha256": sha256_file(gguf_dir / "05b_best_q8_0.gguf"),
            "tokenizer_path": str(mother_dir),
            "prompt_mode": "zero_shot",
            "ngl": 99,
            "ctx_size": 4096,
            "max_new_tokens": 128,
            "note": "8-bit PTQ 对照",
        },
        {
            "run_id": "t2_05b_q4_0_rtn",
            "label": "`0.5B` Q4_0 (RTN)",
            "table": 2,
            "backend": "llama_cpp_gguf",
            "gguf_path": str(gguf_dir / "05b_best_q4_0.gguf"),
            "gguf_sha256": sha256_file(gguf_dir / "05b_best_q4_0.gguf"),
            "tokenizer_path": str(mother_dir),
            "prompt_mode": "zero_shot",
            "ngl": 99,
            "ctx_size": 4096,
            "max_new_tokens": 128,
            "note": "朴素 INT4 基线",
        },
        {
            "run_id": "t2_05b_q4_0_qat_to_q4_0",
            "label": "`0.5B` Q4_0-QAT → Q4_0",
            "table": 2,
            "backend": "llama_cpp_gguf",
            "gguf_path": str(gguf_dir / "05b_qat_q4_0_to_q4_0.gguf"),
            "gguf_sha256": sha256_file(gguf_dir / "05b_qat_q4_0_to_q4_0.gguf"),
            "tokenizer_path": str(mother_dir),
            "prompt_mode": "zero_shot",
            "ngl": 99,
            "ctx_size": 4096,
            "max_new_tokens": 128,
            "note": "block-32 比特级对齐 STE QAT (100 步 lr=1.5e-6)",
        },
        {
            "run_id": "t2_05b_q4_k_m",
            "label": "`0.5B` Q4_K_M",
            "table": 2,
            "backend": "llama_cpp_gguf",
            "gguf_path": str(gguf_dir / "05b_best_q4_k_m.gguf"),
            "gguf_sha256": sha256_file(gguf_dir / "05b_best_q4_k_m.gguf"),
            "tokenizer_path": str(mother_dir),
            "prompt_mode": "zero_shot",
            "ngl": 99,
            "ctx_size": 4096,
            "max_new_tokens": 128,
            "note": "双板公共量化基线",
        },
        {
            "run_id": "t2_05b_q4_k_m_imatrix",
            "label": "`0.5B` Q4_K_M + `imatrix`",
            "table": 2,
            "backend": "llama_cpp_gguf",
            "gguf_path": str(gguf_dir / "05b_best_q4_k_m_imatrix.gguf"),
            "gguf_sha256": sha256_file(gguf_dir / "05b_best_q4_k_m_imatrix.gguf"),
            "tokenizer_path": str(mother_dir),
            "prompt_mode": "zero_shot",
            "ngl": 99,
            "ctx_size": 4096,
            "max_new_tokens": 128,
            "note": "Train 衍生 200 条校准矩阵",
        },
        *admitted_gbnf_runs,
        {
            "run_id": "t2_15b_base_q4_k_m",
            "label": "`1.5B` 未微调 Instruct Q4_K_M",
            "table": 2,
            "backend": "llama_cpp_gguf",
            "gguf_path": str(gguf_dir / "15b_base_q4_k_m.gguf"),
            "gguf_sha256": sha256_file(gguf_dir / "15b_base_q4_k_m.gguf"),
            "tokenizer_path": str(models_dir / "Qwen2.5-1.5B-Instruct"),
            "prompt_mode": "few_shot5",
            "ngl": 99,
            "ctx_size": 4096,
            "max_new_tokens": 128,
            "note": "跨尺寸端侧精度参考 (step2_fewshot5_v1)",
        },
    ]

    om_path = om_dir / "minirbt_h256_fp16.om"
    eval_files = [
        "eval/eval_nlu.py",
        "eval/nlu_contract.py",
        "eval/compare_runs.py",
        "eval/run_locked_test.py",
        "training/prompting.py",
        "training/encoding.py",
        "quantization/nlu_schema.gbnf",
    ]
    return {
        "schema_version": 1,
        "frozen_at_utc": datetime.now(UTC).isoformat(),
        "dataset": {
            "name": "edge_nlu_v1",
            "train_path": "artifacts/datasets/edge_nlu_v1/train.jsonl",
            "train_sha256": sha256_file(ds_dir / "train.jsonl"),
            "dev_path": "artifacts/datasets/edge_nlu_v1/dev.jsonl",
            "dev_sha256": sha256_file(ds_dir / "dev.jsonl"),
            "locked_test_path": "artifacts/datasets/edge_nlu_v1/locked_test.jsonl",
            "locked_test_sha256": sha256_file(ds_dir / "locked_test.jsonl"),
            "locked_test_n": 800,
            "calibration_sha256": sha256_file(ds_dir / "calibration.jsonl"),
        },
        "eval_code_sha256": {f: sha256_file(PROJECT_ROOT / f) for f in eval_files},
        "llama_cpp_commit": llama_cpp_commit,
        "decoding": {
            "do_sample": False,
            "temperature": 0.0,
            "top_k": 1,
            "top_p": 1.0,
            "repetition_penalty": 1.0,
            "max_new_tokens": 128,
            "seed": 0,
            "cache_prompt": False,
            "stop_strings": ["<|im_end|>", "<|endoftext|>"],
        },
        "dev_selections": {
            "best_sft": "student_05b_lora_sft_v1",
            "best_kd": "student_05b_reverse_kl_kd_v1",
            "best_simpo": "student_05b_reverse_kl_simpo_v3",
            "mother_05b_best": "student_05b_reverse_kl_simpo_v3",
            "best_q4_tag": best_q4_tag,
            "best_q4_label": best_q4_label,
            "gbnf_admitted_best_q4": best_gbnf_ok,
            "gbnf_best_q4_dev_delta_pp": round(best_delta, 4),
            "gbnf_admitted_q4_k_m": q4km_gbnf_ok,
            "gbnf_q4_k_m_dev_delta_pp": round(q4km_delta, 4),
        },
        "gbnf_not_admitted": gbnf_not_admitted,
        "confirmatory_pairs": [
            {
                "name": "best_kd_vs_best_sft",
                "candidate": "t1_05b_reverse_kl_kd",
                "baseline": "t1_05b_lora_sft",
            },
            {
                "name": "kd_simpo_vs_best_kd",
                "candidate": "t1_05b_best_kd_simpo",
                "baseline": "t1_05b_reverse_kl_kd",
            },
            {
                "name": "q4_0_qat_vs_q4_0_ptq",
                "candidate": "t2_05b_q4_0_qat_to_q4_0",
                "baseline": "t2_05b_q4_0_rtn",
            },
            {
                "name": "q4_k_m_imatrix_vs_q4_k_m",
                "candidate": "t2_05b_q4_k_m_imatrix",
                "baseline": "t2_05b_q4_k_m",
            },
        ],
        "locked_test_runs": locked_test_runs,
        "table3_board_configs": {
            "minirbt_onnx_dynamic": {
                "file": "minirbt_h256.onnx",
                "sha256": sha256_file(minirbt_dir / "onnx_dynamic" / "minirbt_h256.onnx"),
            },
            "minirbt_onnx_static192": {
                "file": "minirbt_h256_static192.onnx",
                "sha256": sha256_file(
                    minirbt_dir / "onnx_static192" / "minirbt_h256_static192.onnx"
                ),
            },
            "minirbt_ascend_fp16_om": {
                "file": "minirbt_h256_fp16.om",
                "sha256": sha256_file(om_path) if om_path.is_file() else None,
            },
            "05b_f16_gguf": {
                "file": "05b_best_f16.gguf",
                "sha256": sha256_file(gguf_dir / "05b_best_f16.gguf"),
            },
            "05b_q8_0_gguf": {
                "file": "05b_best_q8_0.gguf",
                "sha256": sha256_file(gguf_dir / "05b_best_q8_0.gguf"),
            },
            "05b_q4_k_m_gguf": {
                "file": "05b_best_q4_k_m.gguf",
                "sha256": sha256_file(gguf_dir / "05b_best_q4_k_m.gguf"),
                "gbnf_enabled_default": False,
                "gbnf_admitted_extra_row": q4km_gbnf_ok,
            },
            "15b_q4_k_m_gguf": {
                "file": "15b_base_q4_k_m.gguf",
                "sha256": sha256_file(gguf_dir / "15b_base_q4_k_m.gguf"),
            },
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--llama-cpp-commit", default="9c6a37dab2ee86d34a054ec69a984fc26c108d56")
    parser.add_argument(
        "--output", type=Path, default=PROJECT_ROOT / "results" / "frozen_runs.json"
    )
    args = parser.parse_args()
    manifest = build_manifest(args.llama_cpp_commit)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(manifest, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(f"FROZEN MANIFEST WRITTEN: {args.output} ({len(manifest['locked_test_runs'])} runs)")
    print("DEV SELECTIONS:", json.dumps(manifest["dev_selections"], ensure_ascii=False))
    print("GBNF NOT ADMITTED:", json.dumps(manifest["gbnf_not_admitted"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
