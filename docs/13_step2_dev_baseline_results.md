# 13｜Step 2 未微调生成基线 Dev 结果

完成时间：2026-12-24 17:02（UTC+08:00）

## 1. 基线与纪律

Prompt 版本：`step2_fewshot5_v1`。

两个模型使用完全相同的：

- 统一 Schema 与输出协议；
- 5 条固定 Train few-shot 示例；
- BF16 PyTorch SDPA，不使用 FlashAttention；
- 贪婪解码、`batch_size=8`、`max_new_tokens=128`；
- Dev 全量 500 条顺序；
- 统一 `eval.eval_nlu` 指标与错误码。

固定 few-shot 来自 Train：

1. `train_clean_0009`：CrossWOZ 多动作；
2. `train_clean_0169`：CrossWOZ 单动作；
3. `syn_train_set_ac_02239eb2db`：自编设备控制；
4. `syn_train_train_reject_000`：reject；
5. `syn_train_train_clarify_000`：clarify。

`dev_ood` Schema 子集严格 zero-shot，不提供示例输入或答案，只在系统 Schema 中描述新增的 `book_flight`、`transfer_money`、`translate_text` 三类意图。

运行器拒绝任何 `split != dev` 的记录；Locked Test 没有参与此阶段。

## 2. Dev 总体结果

| 指标 | Qwen2.5-0.5B-Instruct | Qwen2.5-1.5B-Instruct |
| :--- | ---: | ---: |
| 全 Dev EM | 17/500，**3.4%** | 61/500，**12.2%** |
| Slot Micro-F1 | 9.45% | 24.62% |
| JSON 解析成功率 | 80.6% | 95.4% |
| Schema 合法率 | 56.8% | 94.0% |
| ID Intent Acc | 9.77% | 30.08% |
| Reject F1 | 0.0% | 51.85% |
| Clarify F1 | 0.0% | 18.18% |
| 生成耗时 | 196.50 s | 116.19 s |
| 请求吞吐 | 2.54 req/s | 4.30 req/s |
| GPU 峰值分配显存 | 1,326.1 MB | 3,673.6 MB |

0.5B 输出经常出现重复键、截断、额外字段或编造意图；1.5B 的格式遵循明显更好，但完整语义 EM 仍只有 12.2%。

## 3. 分项 EM 与 Slot F1

| 子集 | 样本数 | 0.5B EM | 0.5B Slot F1 | 1.5B EM | 1.5B Slot F1 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| ID | 256 | 6.64% | 10.68% | 16.80% | 26.19% |
| 多意图与短多轮 | 100 | 0.00% | 9.12% | 6.00% | 30.21% |
| 合成 ASR | 80 | 0.00% | 2.48% | 3.75% | 12.90% |
| OOD 新意图 | 24 | 0.00% | 0.00% | 0.00% | 8.70% |
| 边界 | 40 | 0.00% | 0.00% | 22.50% | 0.00% |

1.5B 在边界集得到 Reject F1 51.85%、Clarify F1 18.18%，主要问题仍是正常请求被错误映射到 Schema 内其他意图，以及拒识召回不足。

## 4. 错误归因计数

0.5B：

- `json_parse_fail`：97；
- `schema_violation`：119；
- `wrong_intent`：239（primary）；
- `hallucinated_slot`：223；
- `missing_slot`：227；
- `wrong_slot_value`：16。

1.5B：

- `json_parse_fail`：23；
- `schema_violation`：7；
- `wrong_intent`：339（primary）；
- `hallucinated_slot`：309；
- `missing_slot`：356；
- `wrong_slot_value`：50。

`asr_noise_error` 尚未自动归因；它需要干净父本与含噪子本配对分析，当前只保留代码和父本来源 ID。

## 5. 产物与完整性

云端运行目录：

```text
/root/rivermind-data/runs/dev_qwen25_05b_fewshot5_v1
/root/rivermind-data/runs/dev_qwen25_15b_fewshot5_v1
```

已归档到本机 `artifacts/step2/runs/`，每个完整运行包含：

- `predictions.jsonl`；
- `eval_report.json`；
- `per_sample.jsonl`；
- `run_config.json`；
- `generation_stats.json`。

云端归档 `step2_dev_baselines.tar.gz` 的 SHA-256 为：

```text
dafcd9187b1affeef348e3b8a63d2defc4d898c7416133d12ea9887e46573c14
```

本机下载后复算哈希一致。

## 6. 解释边界

- 这些是未微调 Instruct 少样本基线，用于检验 0.5B/1.5B 跨尺寸对照，不是最终最佳方案。
- Prompt 与 five-shot 在 Dev 开发，Locked Test 未运行；后续 Prompt 若因 Dev 诊断而改变，应提升版本并重跑所有对照。
- 当前 1.5B 比 0.5B 更好，但 12.2% EM 远不足以上板或作为最终性能结论。
- 结果证明完整 Dev 生成—评测链路可复现，并为后续 SFT/KD/偏好对齐提供了明确基线。

## 7. 下一步

1. 选一款可获得的判别式基线并完成训练、共同子集支持清单与 ONNX 导出。
2. 在 10,000 条 Train 上训练 Qwen2.5-7B-Instruct BF16 LoRA，使用 BF16、梯度检查点、SDPA、小 batch + 梯度累积。
3. 仅在 Dev 上执行教师准入：域内 EM 至少比 0.5B 高 5 个百分点、全 Dev EM 更高、配对 McNemar `p < 0.05`。
4. 准入通过后才提取 Top-64 + Tail 教师缓存；失败则最多诊断重试一次并转入既定 SFT-only 分支。
