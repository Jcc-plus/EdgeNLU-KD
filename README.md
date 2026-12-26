# EdgeNLU-KD：面向端侧 NLU 的轻量大模型蒸馏、量化与昇腾 310B4 部署

**状态：Step 0–4、Step 5 昇腾 310B4 分支与 Step 6 已完成（`TW-T600 / T609` 正式测试按排期暂停）。**

- **后训练与量化终评（Locked Test `n=800`，唯一一次运行）**：`0.5B Best KD + SimPO (v3)` 全集 EM **72.12%**（ID EM **94.33%**、ID Intent **98.33%**、ASR EM **88.50%**、Clarify F1 **75.32%**，相对 `reverse_kd` **`+7.37 pp`**, Holm **`p=0.000655`** 显著正向提升）；`0.5B Q4_K_M + imatrix`（379.4 MB）**72.38%**（2.5× 压缩近乎无损，较 FP16 零掉点）。
- **昇腾 310B4（4 GB）真机实测**：① 判别式 `MiniRBT-H256` NPU `.om` 三轮正式 **`9.14 ms P50`、`107.0 req/s`、`0.075 J/q`（NPU 轨）**；② 完整 **24 层 `Qwen2.5-0.5B` 原生 NPU `.om`** 修复两项 CANN `7.0.RC1` 底层精度缺陷后，全量 **Dev-500 与 FP16 GGUF `497/500 (99.40%)` 逐字对齐**（EM `78.00% vs 77.80%`, `p=1.0`），100-req 压测下双槽 Prefix Cache 将 `TTFT P50` 压至 **`329.5 ms`**（较关缓存 **5.29×**、较同板 ARM CPU `Q4_K_M` 短探针 **26.4×**），`Decode = 8.26 tok/s`，净能耗 **`4.73 J/q`（NPU 轨）**。

> **仓库内容边界**：本仓库公开代码、配置、冻结清单、脱敏统计摘要（`results/*.json`）与三张结果图（`results/figures/*.png`）。完整数据集、权重、GGUF/ONNX/OM、逐样本预测和原始机器日志位于被 Git 忽略的 `artifacts/` 中，其哈希与复现命令可追溯至 `results/frozen_runs.json` 与各专题报告。

---

## 核心结果图

![后训练与白盒蒸馏消融对比](results/figures/fig1_posttrain_ablation.png)

![低比特量化掉点与恢复对比](results/figures/fig2_quantization_recovery.png)

![昇腾 310B4 真机部署 Pareto 与 Prefill 对比](results/figures/fig3_ascend_pareto.png)

---

## 1. 四张核心实验汇总表（摘要）

完整分项、子集明细、统计检验参数与局限性分析见 [Step 6 最终汇总报告](docs/24_step6_final_summary.md)。

### 表 1｜后训练与白盒蒸馏（Locked Test `n=800`，`rep_pen=1.0`）

| 模型 / 方法 | 全集 EM | ID EM / Slot F1 | 多轮 EM | ASR EM | OOD EM | Reject / Clarify F1 | JSON 合法率 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen2.5-7B` Teacher (LoRA) | 79.00% | 84.00% / 93.90% | 90.00% | 76.00% | 38.75% | 90.91% / 87.10% | 100.00% |
| `MiniRBT-H256` 30ep (`n=143`) | N/A | 88.76% / 95.74% | — | 17.14% | N/A | N/A | 82.52% |
| `0.5B` 未微调 (`fewshot5`) | 1.88% | 4.33% / 11.50% | 0.00% | 1.00% | 0.00% | 0.00% / 0.00% | 83.12% |
| `1.5B` 未微调 (`fewshot5`) | 11.00% | 14.00% / 26.57% | 4.67% | 6.00% | 0.00% | 81.97% / 10.81% | 96.88% |
| `0.5B` LoRA SFT [Best SFT] | 64.75% | 73.67% / 89.43% | 84.00% | 68.00% | 0.00% | 81.48% / 10.53% | 100.00% |
| `0.5B` Full SFT | 64.75% | 74.00% / 89.51% | 84.67% | 67.50% | 1.25% | 88.00% / 0.00% | 99.75% |
| `0.5B` Forward-KL KD | 65.50% | 75.33% / 89.26% | 85.33% | 66.50% | 3.75% | 83.54% / 5.56% | 100.00% |
| `0.5B` Reverse-KL KD [Best KD] | 64.75% | 73.33% / 88.86% | 84.67% | 67.00% | 2.50% | 76.92% / 0.00% | 99.88% |
| **`0.5B` Best KD + SimPO (`v3`)** | **72.12%** | **94.33% / 97.34%** | 46.00% | **88.50%** | 0.00% | 75.86% / **75.32%** | 99.75% |

### 表 2｜低比特量化与恢复（Locked Test `n=800`，`llama.cpp` GGUF）

| 量化 / 恢复方案 | 体积 (MB) | 全集 EM | ID EM | ASR EM | Reject / Clarify F1 | 备注 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `0.5B` Best FP16 | 948.1 | 72.12% | 94.33% | 89.00% | 77.19% / 75.32% | 无损基准 |
| `0.5B` Q8_0 | 506.5 | 71.75% | 94.33% | 88.50% | 71.43% / 73.42% | 8-bit PTQ |
| `0.5B` Q4_0 (RTN) | 335.9 | 67.62% | 93.00% | 84.00% | 44.44% / 44.07% | 朴素 INT4 |
| `0.5B` Q4_0-QAT → Q4_0 | 335.9 | 67.75% | 93.33% | 85.00% | 44.44% / 39.29% | `p=1.0`（不显著） |
| `0.5B` Q4_K_M | 379.4 | 71.38% | 93.33% | 88.50% | 86.08% / 67.86% | 公共量化基线 |
| **`0.5B` Q4_K_M + `imatrix`** | **379.4** | **72.38%** | 93.33% | **89.50%** | **87.88%** / 68.75% | `+1.00 pp`（Holm `p=0.874`） |
| `1.5B` 未微调 `Q4_K_M` | 940.4 | 5.88% | 8.67% | 2.50% | 44.44% / 20.51% | 跨尺寸对照 |
| GBNF（Best Q4 / Q4_K_M） | — | 未启用 | — | — | — | Dev 重复键 `PF=2` 未过准入 |

### 表 3｜端侧真机性能、内存与功耗（昇腾 310B4 收口；TW-T609 暂停）

| 平台与路线 | 模型 / 后端 | 口径 | Prefix Cache | TTFT P50 | Decode | E2E P50 / P95 | RSS / Swap (MB) | NPU 轨功耗 / 总(净)能耗 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 昇腾 310B4 (NPU) | `MiniRBT-H256` `.om` (FP16) | 3 轮正式 | — | N/A | N/A | **9.14 / 9.24 ms** | `387.5 / 0` | `7.99 W` / **`0.075 (0.011) J/q`** |
| **昇腾 310B4 (NPU)** | **`0.5B` 24L `.om` (FP16)** | 100 req | 关 | 1744.0 ms | 8.25 tok/s | 4010.8 / 5486.9 ms | `2268.5 / 180.1` | `8.55 W` / `36.39 (7.21) J/q` |
| **昇腾 310B4 (NPU)** | **`0.5B` 24L `.om` (FP16)** | 100 req | **开** | **329.5 ms** | **8.26 tok/s** | **2648.3 / 4200.1 ms** | `2268.5 / 179.6` | **`8.49 W` / `24.64 (4.73) J/q`** |
| 昇腾 310B4 (CPU) | `0.5B Q4_K_M` (`llama.cpp`) | 探针 `n=3/5` | 关 / 开 | 39.39 / 8.69 s | 7.22 / 6.97 tok/s | 41.73 / 11.25 s | `638.1 / 0` | N/A（无 CPU 轨） |
| 昇腾 310B4 (CPU) | `1.5B Base Q4_K_M` | 探针 `n=3` | 开 | 12.94 s | 2.97 tok/s | 27.78 s | `1114.9 / 0` | N/A（无 CPU 轨） |
| TW-T600 / T609 | TRT / `llama.cpp` CUDA 10.2 | — | — | 暂停（未执行） | — | — | — | 无 `VDD_*` 轨 |

---

## 2. 文档导航

| 文档 | 重点内容 |
| :--- | :--- |
| [目标与指标](docs/01_project_goals_and_metrics.md) | 范围边界、Dev 选型与终评纪律、原始四张验收表模板 |
| [执行路线](docs/02_roadmap.md) | 阶段任务清单、算力预算与风险台账 |
| [技术设计](docs/03_technical_design.md) | 数据协议、蒸馏 Loss 与端侧测量协议 |
| [执行记录](docs/04_execution_log.md) | 当前进度总览、本机与目标硬件基线 |
| [昇腾体检报告](docs/05_step0_ascend310b.md) | Atlas 200I A2 / `Ascend310B4` 系统、CANN、遥测约束 |
| [数据源审计](docs/06_step1_data_source_audit.md) · [标注手册](docs/08_step1_labeling_manual.md) · [数据集 v1](docs/09_step1_dataset_v1_complete.md) | Step 1 数据合规、映射规则、冻结配额与防泄漏校验 |
| [执行日志](docs/10_execution_log.md) · [浓缩执行日志](docs/18_condensed_execution_log.md) | 逐次操作原稿与 Step 0–6 里程碑汇总 |
| [Step 2 环境](docs/11_step2_cloud_environment.md) · [模型依赖](docs/12_step2_models_and_dependencies.md) · [Dev 基线](docs/13_step2_dev_baseline_results.md) · [训练前就绪](docs/14_step2_ready_for_training.md) | AutoDL 4090 环境、词表对齐、教师准入与缓存 |
| [Step 3 P0 Dev](docs/15_step3_p0_dev_results.md) · [Step 3B SimPO](docs/16_step3_simpo_and_mother_selection.md) | SFT/KD 对比、`MiniRBT` 30ep、SimPO 三轮消融与母版合并 |
| [Step 4 量化与终评](docs/17_step4_quantization_and_locked_test_results.md) | `repetition_penalty` 修复、Q4_0 对齐、Locked Test 终评与检验 |
| [双板复检](docs/19_step5_board_preflight.md) · [最小烟雾](docs/20_step5_smoke_results.md) · [昇腾实测](docs/21_ascend_step5_validation.md) · [CANN 8.5 评估](docs/22_cann85_upgrade_assessment.md) | Step 5 前置体检、`MiniRBT` NPU 三轮、TRT 7.1 兼容诊断 |
| **[24L Qwen2.5-0.5B 原生 NPU `.om` 部署](docs/23_ascend_qwen25_05b_om_deployment.md)** | 双底层 Bug 修复、Gate 1–3、Phase C 压测与全量 Dev-500 99.40% 对齐 |
| **[Step 6 最终汇总报告](docs/24_step6_final_summary.md)** | **表 1–4 最终版、复现命令、局限性与负结果分析** |

---

## 3. 代码目录结构

```text
EdgeNLU-KD/
├── README.md
├── docs/                        # 01–24 号设计与实验报告、执行日志
├── data_pipeline/               # 数据清洗、切分、映射表、冻结 manifest 与校验器
├── training/                    # 教师 LoRA、LogProb 提取、SFT/KD 蒸馏、SimPO 与 MiniRBT
├── quantization/                # GGUF 导出、Q4_0 block-32 STE QAT 与 GBNF 语法
├── deploy_ascend310b/           # 昇腾 310B4 部署与压测脚本（见 README.md）
│   └── poc_debug/               # 2 层原型与 CANN 7.0.RC1 底层排障脚本归档（29 个）
├── deploy_tw_t600/              # TW-T609 / Jetson 分支（当前暂停，含 TRT 7.1 兼容重写脚本）
├── eval/                        # 严格评测、配对检验、表汇总与 plot_results.py 绘图
├── results/                     # frozen_runs.json、脱敏公开摘要 JSON 与 figures/*.png
├── scripts/                     # 云端训练、量化、终评与备份校验 Shell 脚本
└── tests/                       # pytest 单元测试套件
```
