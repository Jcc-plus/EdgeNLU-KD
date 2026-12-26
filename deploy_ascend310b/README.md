# `deploy_ascend310b/`｜昇腾 310B4（Atlas 200I A2）部署与评测脚本

本目录分为**生产核心脚本**（顶层）与**两层原型及 CANN 7.0.RC1 底层排障脚本**（`poc_debug/`）。所有板端 Python 脚本仅依赖标准库、`acl` 与 `numpy`，兼容板端 Python 3.10。

## 1. 顶层生产核心脚本

| 脚本 | 用途 | 运行环境 |
| :--- | :--- | :--- |
| `ascendcl_smoke.cpp` | C++ AscendCL 判别式 `.om` 最小推理烟雾程序（`dev_asr_0003`） | 昇腾 310B4 |
| `smoke_minirbt_acl.py` | pyACL 判别式 `.om` 最小推理烟雾验证 | 昇腾 310B4 |
| `benchmark_minirbt_acl.py` | `MiniRBT-H256` NPU `.om` 三轮正式压测（H2D/execute/D2H/功耗/内存） | 昇腾 310B4 |
| `prepare_llama_stress_prompts.py` | 从 `stress.jsonl` 构造 100 条压测 prompt 与 5 步 Schema 切换探针 | 本机 / Linux |
| `benchmark_llama_cpu.py` | `llama-server` ARM CPU 推理与 Prefix Cache 基准脚本 | 昇腾 310B4 |
| `export_qwen25_static_kv_onnx.py` | 从 FP16 GGUF 导出单 OM 动态档位 `S=1/S=64` Qwen2.5 ONNX（默认 `--rmsnorm-mean-op scaled_matmul` + `--external-embed`） | 本机 / x86 Linux |
| `prepare_qwen_om_eval_inputs.py` | 预分词 Dev-32、全量 Dev-500（`--dev-all-only`）、Stress-100 与外部 `token_embd_fp16.npy` | 本机 |
| `qwen_om_engine.py` | 24 层 Qwen2.5-0.5B 动态 `.om` pyACL 推理引擎（分块 Prefill 因果尾部掩码 + 2 槽精确 LCP `PrefixCache`） | 昇腾 310B4 |
| `run_qwen_om_24l_eval.py` | 统一入口：`--mode parity \| dev \| benchmark`（支持 `--checkpoint-every` / `--resume` / `npu-smi` 遥测） | 昇腾 310B4 |
| `score_qwen_om_dev.py` | 解码板端 NPU Dev token ID，调用 `eval.eval_nlu` 与 `eval.compare_runs` 对照 FP16 GGUF 基线 | 本机 |

## 2. `poc_debug/`｜两层原型与 CANN 7.0.RC1 排障归档

存放 2 层 `Qwen2.5-0.5B` 原型导出、13 组单 token 扰动、`FRACTAL_NZ` 融合 `Square+ReduceMean`（`82221dd9`）Dump 分析、`MatMulMean` 等价改写、三链路连续 KV Decode 验证与动态档位回归脚本，供复盘与昇腾社区工单复现使用，不参与 24 层主推理流程。

## 3. 常用复现命令

```bash
# 1) 判别式 MiniRBT NPU .om 三轮正式压测（板端）
python3 deploy_ascend310b/benchmark_minirbt_acl.py \
  --model minirbt_h256_fp16.om \
  --dev-inputs minirbt_dev_5_with_logits.json \
  --stress-inputs minirbt_stress_100_inputs.json \
  --rounds 3 --round-seconds 30 --min-requests 1000 --output-dir results/

# 2) 导出 24 层 Qwen2.5-0.5B L1-Scaled MatMulMean 外部 Embedding ONNX（x86 Linux）
python -m deploy_ascend310b.export_qwen25_static_kv_onnx \
  --gguf 05b_best_f16.gguf --num-layers 24 --max-kv-len 1024 \
  --rmsnorm-mean-op scaled_matmul --external-embed --out-dir out_l24_scaled

# 3) 板端运行 24 层 .om（parity / dev / benchmark）
python3 run_qwen_om_24l_eval.py \
  --om-path qwen25_05b_l24_dyn_s_extemb_scaled_mm.om \
  --emb-npy token_embd_fp16.npy \
  --mode dev --dev-use-prefix-cache --checkpoint-every 50 --resume \
  --num-layers 24 --max-kv-len 1024 \
  --inputs-json dev500_inputs.json --max-new-tokens 128 \
  --output-json dev500_npu_outputs_scaled.json
```

详见 [昇腾 Step 5 实测报告](../docs/21_ascend_step5_validation.md) 与 [24 层 Qwen2.5-0.5B 原生 NPU `.om` 部署报告](../docs/23_ascend_qwen25_05b_om_deployment.md)。
