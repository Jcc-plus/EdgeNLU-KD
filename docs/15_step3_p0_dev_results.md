# 15｜Step 3 P0 学生模型 Dev 500 评测与选型报告

完成时间：2026-12-24 20:50（核验与拉取：2026-12-25 01:41，UTC+08:00）

> 纪律说明：本报告所有结果均仅基于 **Dev（n=500）**，用于 Step 3 模型选型与误差诊断，**不构成** Locked Test 的最终确认性检验结论。Locked Test 全程未读取。

## 1. 选型结论

按 [项目目标与指标第 3.2 节](01_project_goals_and_metrics.md#evaluation) 冻结排序规则（全 Dev EM → 域内 Slot Micro-F1）：

- **Best SFT**：`student_05b_lora_sft_v1`（**65.60% EM**，略高于 `full_sft` 的 65.40%）。
- **Best KD**：`student_05b_reverse_kl_kd_v1`（**67.80% EM**，高于 `forward_kd` 的 66.40%）。
- **当前量化候选暂定（待 SimPO 对比后最终锁定）**：`reverse_kd`（**+2.20 pp vs Best SFT**，100.0% JSON / 100.0% Schema 合法率，保留 7B 教师 **87.6%** 的 EM）。

## 2. 总表与子集分解（Dev n=500）

统一协议：`teacher_sft_zero_shot_v1`（基线为 `step2_fewshot5_v1`），1 epoch、有效 batch = 16（`bs=8, ga=2`）、BF16 + Fast GQA SDPA、仅监督输出 token 过 `lm_head`、`T=2.0, α=0.5`、`valid_vocab_size=151936`、关闭 GBNF。

| 模型 / 方法 | 全集 EM (n=500) | Slot F1 | ID EM (256) | 多轮 EM (100) | ASR EM (80) | OOD EM (24) | 边界 EM (40) | Reject F1 | Clarify F1 | JSON / Schema | 训练耗时 (s) | 峰值分配显存 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0.5B` 未微调 few-shot | 3.40% (17) | 9.45% | 6.64% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 80.6% / 56.8% | — | — |
| `1.5B` 未微调 few-shot | 12.20% (61) | 24.62% | 16.80% | 6.00% | 3.75% | 0.00% | 22.50% | 51.85% | 18.18% | 95.4% / 94.0% | — | — |
| `0.5B` Full SFT (`lr=2e-5`) | 65.40% (327) | 82.91% | 69.53% | 78.00% | 65.00% | 4.17% | 45.00% | 90.00% | 0.00% | 99.4% / 99.2% | 232.7 | 14.04 GiB |
| `0.5B` LoRA SFT (`lr=1e-4`) | 65.60% (328) | 82.35% | 70.31% | 77.00% | 63.75% | 4.17% | 47.50% | 88.37% | 0.00% | 100.0% / 99.8% | 423.7 | 17.18 GiB |
| `0.5B` Forward-KL KD (LoRA) | 66.40% (332) | 82.45% | 70.31% | 77.00% | 65.00% | 16.67% | 47.50% | 88.37% | 0.00% | 100.0% / 100.0% | 438.3 | 17.32 GiB |
| **`0.5B` Reverse-KL KD (LoRA)** | **67.80% (339)** | **83.65%** | **71.88%** | **78.00%** | **65.00%** | **25.00%** | 47.50% | 76.00% | 0.00% | **100.0% / 100.0%** | 427.7 | 17.32 GiB |
| `7B` Teacher LoRA（参考） | 77.40% (387) | 89.49% | 76.95% | 83.00% | 68.75% | 62.50% | 92.50% | 95.24% | 87.18% | 100.0% / 100.0% | 3584.0 | 18.25 GiB |

### 子集 Slot Micro-F1 与 ID Intent Accuracy

| 模型 | ID Slot F1 | 多轮 Slot F1 | ASR Slot F1 | OOD Slot F1 | ID Intent Acc |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `0.5B` Full SFT | 87.05% | 93.48% | 80.15% | 17.98% | 71.09% |
| `0.5B` LoRA SFT | 86.82% | 92.64% | 82.13% | 14.29% | 72.66% |
| `0.5B` Forward-KL KD | 86.49% | 92.81% | 80.30% | 19.35% | 71.48% |
| `0.5B` Reverse-KL KD | 86.38% | 93.28% | 78.63% | **32.97%** | **73.44%** |
| `7B` Teacher LoRA | 90.65% | 94.37% | 87.60% | 64.00% | 77.34% |

## 3. Dev 配对统计比较（10,000 次组配对 Bootstrap，seed=`20261224`）

数据文件：[`artifacts/step3/dev_p0_paired_comparisons.json`](../artifacts/step3/dev_p0_paired_comparisons.json)。仅作 Dev 选型与诊断参考，不计入正式 Holm 确认族。

| 对比组 | EM 差值 (pp) | 95% CI (pp) | 胜/负 (`b/c`) | 双侧精确 McNemar `p` |
| :--- | ---: | :---: | :---: | ---: |
| `reverse_kd vs lora_sft` | **+2.20** | `[+0.80, +4.00]` | 14 / 3 | `0.01273` |
| `reverse_kd vs full_sft` | **+2.40** | `[+0.80, +4.20]` | 15 / 3 | `0.00754` |
| `reverse_kd vs forward_kd` | +1.40 | `[+0.00, +3.00]` | 11 / 4 | `0.1185` |
| `forward_kd vs lora_sft` | +0.80 | `[-0.80, +2.40]` | 10 / 6 | `0.4545` |
| `lora_sft vs full_sft` | +0.20 | `[-1.00, +1.60]` | 6 / 5 | `1.0` |
| `reverse_kd vs 1.5B_base_fs5` | **+55.60** | `[+50.00, +61.20]` | 317 / 39 | `2.82e-55` |
| `reverse_kd vs 7B_teacher` | -9.60 | `[-12.20, -7.00]` | 2 / 50 | `6.12e-13` |

## 4. 关键机制发现与误差归因

1. **白盒蒸馏的主要增量来自 OOD 泛化与语义稳定性**：
   - Zero-shot OOD EM（n=24）从 SFT 的 **4.17%** 跃升至 Forward-KL **16.67%**、Reverse-KL **25.00%**（6×），OOD Slot F1 从 14.29% 升至 **32.97%**。
   - `wrong_slot_value` 错误总数从 `lora_sft` 的 19 降至 `forward_kd` 11、`reverse_kd` **9**；两路 KD 均实现 **100.0% JSON + 100.0% Schema 合法**。
   - `alignment` 校验：两路 KD 均为 `10,000 / 10,000` 目标 token 序列 100% 精确对齐。
2. **最核心短板：`Clarify F1 = 0.00%`（所有 4 个 0.5B 模型均 0/20）且拉低 `reverse_kd` 的 `Reject F1`**：
   - 根因：Train 10,000 条中仅含 **24 条 `clarify`（0.24%）** 与 **40 条 `reject`（0.40%）**。7B 教师凭借先验学会了 `clarify`（F1 87.18%，边界 17/20），但 0.5B 在 1 epoch 下完全未学会触发 `clarify`。
   - `reverse_kd` 对 20 条 `gold=clarify` 的预测分布：`reject` **8 条**、`navigate` 3、`send_message` 3、`set_timer` 2、`set_alarm` 1、`play_music` 1、`get_weather` 1、`open_app` 1。
   - 正是这 8 条 `clarify → reject` 误拒（叠加 3 条非边界样本误拒，共 `FP=11`）把 `reverse_kd` 的 `Reject F1` 从 `lora_sft` / `forward_kd` 的 **88.37%** 拉低到 **76.00%**（`reject` 本身召回仍为 19/20 = 95%）。
   - 这 20 条 `clarify` 占了 `reverse_kd` 与 `7B Teacher` 总差距（50 条）的 **约 40%**。
3. **日志口径备忘**：`transformers 5.24` 进度日志中的 `loss` 为 `ga=2` 累积口径（约为 `ce_loss_raw` 或 `ce_loss_raw + kd_loss_raw` 的 2 倍），所有 4 组完全一致；末尾 `ce_loss_raw`：LoRA SFT `0.0099`、Full SFT `0.0099`、Forward-KL `0.0114`（`kd_loss_raw=0.0643`）、Reverse-KL `0.0121`（`kd_loss_raw=0.0610`）。

## 5. 产物与备份

- 报告/配置/预测/日志已拉回：[`artifacts/step3/runs/`](../artifacts/step3/runs/)（`step3_p0_reports.tar.gz`，SHA-256 `ecd3937b9d3538404094220bcb86b5b2e7359b6d0885ca8e7658ebc8b25d7bd7`）。
- 3 组 LoRA adapter（`lora_sft`、`forward_kd`、`reverse_kd`）已备份至 [`artifacts/step3/backup/`](../artifacts/step3/backup/)（`step3_p0_lora_adapters.tar.gz`，100 MB）。
- `full_sft` 完整权重（954 MB）目前暂留远端 `/root/rivermind-data/runs/student_05b_full_sft_v1/final_model`。

## 6. 下一步（完成 Step 3）

1. **Best KD + SimPO（P0 必做）**：用 `reverse_kd` 在 **Train** 上采样/推理挖掘真实错例，构造 `(chosen, rejected)` 偏好对（重点覆盖：`wrong_intent`、`hallucinated_slot`、`missing_slot` 以及 `clarify` 被误判为 `reject`/普通意图的边界错例），基于 `reverse_kd` 做 SimPO 对齐并在 Dev 500 评测，与 `reverse_kd` 决定量化母版。
2. *可选观察*：如预算与工期允许，可把 0.5B 的 `epochs` 或 `clarify` 欠采样分析单列记录；P0 主线保持与冻结数据集 `edge_nlu_v1` 严格一致，**不修改 Train/Dev/Test 数据文件**。
