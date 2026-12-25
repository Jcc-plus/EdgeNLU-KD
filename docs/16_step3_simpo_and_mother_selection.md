# 16｜Step 3B：`MiniRBT` 收敛重训、SimPO 偏好对齐与量化母版选型报告

完成时间：2026-12-25（UTC+08:00）

> 纪律说明：本报告中所有选型均严格基于 **Dev（n=500）** 与 **Train-only** 挖掘错例，未读取或使用 Locked Test。

## 1. `MiniRBT-H256` 30 轮收敛重训与双 ONNX 导出

Step 2 的 5 轮初版（`dev_minirbt_h256_v2`）因欠拟合仅获 **16.0% 严格 EM**（83/100 违反严格 BIO 转移）。重训至 **30 epoch**（`dev_minirbt_h256_e30`，CUDA、`bs=32, lr=5e-4, seed=20261224`）：

- **Dev 支持子集（`n=100`）**：严格 EM **75.00%（75/100，+59.0 pp）**，Slot Micro-F1 **85.53%**（ID `n=76`：EM **81.58%**、Slot F1 **89.92%**；多轮 `n=12`：EM **83.33%**、Slot F1 **92.31%**；ASR `n=12`：EM **25.00%**、Slot F1 **47.06%**）；JSON/Schema 合法率 **87.0%**（13 条 BIO 解码失败）。
- **权重哈希**：`best_model.pt` SHA-256 `b29f0c41b87710a1b911e44bcdaa0d001a1e5d08b640504cbc6f704868b05317`。
- **双 ONNX 导出与 ORT 校验（32 条 Dev 样本）**：
  - 动态形状 `minirbt_h256.onnx`（`41,334,935 B`，SHA-256 `4e4c5070f64c8ece9bd3a8c6e588d51ed908753486fdff38912f740de18c97f6`）：intent/slot argmax 匹配率 **100.0%**，最大绝对误差 `1.98e-5`。
  - 静态 192 `minirbt_h256_static192.onnx`（`41,281,532 B`，SHA-256 `02d1411d1899966e92f8fcdb22f990641befe55c9e24c84a85e99c4f36b9f9ad`）：intent/slot argmax 匹配率 **100.0%**，最大绝对误差 `2.00e-4`。
- **Ascend 310B4 交叉编译**：在 AutoDL x86_64 以 CANN `7.0.RC1`（隔离 `/tmp/cann_py39` + `runtime/lib64/stub/x86_64`）一次成功编译 `minirbt_h256_fp16.om`（`21,158,995 B`，`force_fp16`，SHA-256 `16f244bcd52b36197d1f450077793c7852bf2d76ab66f07d4840dc78c12d651f`）。

## 2. SimPO Train-Only 错例挖掘（`simpo_mining_reverse_kd_v1`）

使用 `student_05b_reverse_kl_kd_v1/final_adapter` 对 **Train 10,000 条**（`split == "train"` 硬校验）执行贪婪推理（`1,086.6 s`）：

- **Train EM**：**90.70%（9,070 / 10,000）**
- **挖出真实错例**：**`930` 对**（`pairs_sha256`: `787960cc7ca0481eca3aadb131e3d8a7276985bb924012587f1bb7c6e1ddc63f`），未伪造任何合成负例：
  - 按 `gold_kind`：`action` **476 / 3,830**、`multi` **423 / 6,099**、**`clarify` 27 / 27（100%）**、**`reject` 4 / 44**。
  - 按子集：`train` **771**、`asr` **159**。
  - 按主错误码：`wrong_intent` **681**、`hallucinated_slot` **82**、`wrong_slot_value` **79**、`missing_slot` **67**、`false_reject_or_miss_reject` **20**、`json_parse_fail` **1**。

## 3. SimPO 三轮消融与关键机制诊断（Dev n=500）

均从 `student_05b_reverse_kl_kd_v1/final_adapter` 继续 LoRA 训练（参考无模型 `SimPO + sft_weight * NLL`，`beta=2.0, gamma=0.5`）：

| 版本 | `lr` / `epochs` / `sft_w` / `bo` | 全集 EM (Dev) | ID EM | ASR EM | OOD EM | Reject F1 | Clarify F1 | JSON / Schema | 机制诊断 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `reverse_kd`（起点） | — | 67.80% (339) | 71.88% | 65.00% | 25.00% | 76.00% | 0.00% | 100.0% / 100.0% | `clarify` 0/20 |
| `simpo_v1` | `2e-5` / 2 / `0.1` / 1 | 30.00% (150) | 39.84% | 17.50% | 0.00% | 0.00% | 39.60% | 97.0% / 96.6% | **似然位移**：`chosen_avg_logp` 由 `-0.17` 跌至 `-0.88`，`clarify` 误触发 61 次 |
| `simpo_v2` | `5e-6` / 1 / `1.0` / 4 | 76.40% (382) | 85.55% | 83.75% | 12.50% | 0.00% | 45.98% | 99.8% / 99.8% | 反位移生效（+46.4 pp），但 `bo=4` 放大 `clarify:reject=108:16` 吞噬全部 `reject` |
| **`simpo_v3`（胜出）** | `5e-6` / 1 / `1.0` / 1 | **79.80% (399)*** | **89.06%** | **83.75%** | **33.33%** | **85.71%** | **66.67%** | **99.8% / 99.8%** | **自然分布 + 反位移 NLL 锚点**，全面修复且 `reject` 误拒清零（FP=0） |

> \*注：上表为 Step 3 统一默认 `transformers` 解码口径（模型自带 `generation_config.json` 中 `repetition_penalty=1.1`）。Step 4 排查后端对齐时发现该隐藏默认值后，在真正贪婪解码（`repetition_penalty=1.0`）下重测 `lora_sft` = **68.40%**、`forward_kd` = **69.20%**、`reverse_kd` = **69.60%**、`simpo_v3` = **77.80%**，选型排序完全不变（详见 [Step 4 报告](17_step4_quantization_and_locked_test_results.md)）。

## 4. 量化母版选型与 FP32 合并校验

按冻结 Dev 选型规则（全 Dev EM → ID Slot Micro-F1）：
- `Best SFT`：`student_05b_lora_sft_v1`
- `Best KD`：`student_05b_reverse_kl_kd_v1`
- **`0.5B Best` 量化母版**：**`student_05b_reverse_kl_simpo_v3`**

通过 `training/merge_lora.py` 在 **FP32** 中完成 `W + (alpha/r) B@A` 合并并存为 BF16（`mother_05b_best_merged`，`999,521,934 B`），**16/16（100.0%）** Dev 样本贪婪输出与未合并 LoRA 完全一致。
