# EdgeNLU-KD：面向端侧 NLU 的轻量大模型蒸馏、量化与异构部署

**状态：Step 1–4 已完成；Step 5 已完成双板环境复检、昇腾 NPU `.om` 三轮实测和 `0.5B Q4_K_M` ARM CPU 编译与最小生成烟雾，Jetson TensorRT 7.1 的 ONNX 兼容性待解决；下一步补齐昇腾 CPU 缓存/尾延迟正式测量并解决 Jetson 兼容 ONNX。**

**核心终评结果（Locked Test n=800，唯一一次运行）**：`0.5B Best KD + SimPO (v3)` 全集 EM **72.12%**（ID EM **94.33%**、ASR EM **88.50%**、Clarify F1 **75.32%**，相对 `reverse_kd` **`+7.37 pp`**, Holm **`p=0.000655`** 显著正向提升）；`0.5B Q4_K_M + imatrix`（379.4 MB）**72.38%**（较 FP16 零掉点）；`0.5B Q4_K_M` 公共基线 **71.38%**；`1.5B` 未微调 `Q4_K_M` **5.88%**。详见 [Step 3B 报告](docs/16_step3_simpo_and_mother_selection.md) 与 [Step 4 终评报告](docs/17_step4_quantization_and_locked_test_results.md)。

> **仓库内容边界**：本仓库公开代码、配置、冻结清单、统计摘要与脱敏执行记录。完整数据集、模型权重、GGUF/ONNX/OM、逐样本预测、压缩备份和原始机器日志体积较大或涉及第三方许可，因此不进入 Git；其版本、大小与 SHA-256 记录保留在 `data_pipeline/manifests/`、`results/frozen_runs.json` 和实验报告中。

## 1. 项目目标与边界

输入为中文文本和可选的短对话历史，输出为意图与槽位 JSON，或明确的拒识、追问结果。评测覆盖域内请求、多意图与短多轮、合成 ASR 噪声、未见意图和边界请求。合成噪声只验证文本鲁棒性。范围不含 Agent 编排、从零预训练或微调 1.5B 模型。

1. **后训练**：微调 `Qwen2.5-7B-Instruct` 教师，对 `Qwen2.5-0.5B-Instruct` 比较两种监督微调、Top-64 + Tail 白盒蒸馏与 SimPO。对照为未做本项目微调的 0.5B 和 1.5B Instruct 少样本基线，以及 MacBERT-tiny 或 MiniRBT。Skew-KL 和 DPO 分别列为 P1、P2。
2. **量化**：从 Dev 选出的同一 0.5B 模型导出 FP16、Q8_0、Q4_0 和 Q4_K_M。分别验证 imatrix 校准、Q4_0 量化感知训练（含相同步数的对照）与 GBNF 结构约束的作用。
3. **真机测量**：比较首 token 时延、生成速度、端到端延迟、峰值 RSS、系统内存增量和单次查询总能耗与净增量能耗。按电源轨分别报告，无法采集时注明原因。

## 2. 实验顺序与验收

```mermaid
flowchart TD
    A[Step 0 双板体检与预算核实] --> B[Step 1 固定映射、数据切分与评测规则]
    B --> C[Step 2 基线与教师准入]
    C -->|通过| D[Step 3 SFT、蒸馏与 SimPO，Dev 选型]
    C -->|复核仍未通过| X[只保留 SFT 路线，记录蒸馏受阻]
    D --> E[Step 4 量化和语法验证，冻结全部配置]
    X --> E
    E --> F[Locked Test 统一终评，表 1 和表 2]
    F --> G[交叉编译、校验并备份后退卡]
    G --> H[Step 5 双板实测，表 3 和表 4]
    H --> I[Step 6 结果图、复现命令与简历复盘]
```

Train 计划 8,000–12,000 条，Dev 500–800 条，Locked Test 800 条。**调参和选型只用 Dev**。Step 4 冻结后，同一配置只在 Locked Test 上评一次。Step 5 使用独立压测负载，不再读测试集。正式比较依据是全测试集规范化完全匹配率（EM），拒识和追问分别报告 F1。

## 3. 资源与任务分配

| 环境 | 主要工作 | 验收依据 |
| :--- | :--- | :--- |
| 本机 Windows 11，Ryzen 7 H 255，23 GB RAM，无 CUDA | 数据清洗、评测、假数据自测、绘图与文档 | 标签映射、切分清单、测试记录和结果图 |
| AutoDL RTX 4090，24 GB 显存 | 教师与学生训练、量化、统一终评、x86 交叉编译 | 表 1/2、配置与预测、模型文件及校验记录 |
| 昇腾 310B，4 GB 统一内存 | 判别式 `.om` 运行在 NPU；0.5B Q4_K_M 运行在 ARM CPU | **此组合满足 P0 部署要求**。大模型 NPU 卸载与静态 KV `.om` 为可选实验。 |
| TW-T600，32 GB LPDDR4x，Volta `sm_72`，512 核 GPU / 48 Tensor Cores，8 核 Carmel | TensorRT 判别式模型、`llama.cpp` CUDA 与 CPU 对照、0.5B 与 1.5B 比较 | 厂商标称 32 TOPS、核心板与主板额定 40 W、被动散热；JetPack/L4T、功率模式、温控和遥测以 Step 0 板端实测为准。 |

## 4. 文档导航

| 文档 | 重点内容 |
| :--- | :--- |
| [目标与指标](docs/01_project_goals_and_metrics.md) | [Dev 选型与终评](docs/01_project_goals_and_metrics.md#evaluation)、四张验收表、[双板测试组合](docs/01_project_goals_and_metrics.md#board-matrix) |
| [执行路线](docs/02_roadmap.md) | 排期与分工、Step 0–6 检查项、[云端费用核算](docs/02_roadmap.md#budget)、[风险与退出条件](docs/02_roadmap.md#risks) |
| [技术设计](docs/03_technical_design.md) | 数据协议、[指标定义](docs/03_technical_design.md#metrics)、蒸馏代码骨架、部署与测量方法、[双板体检命令](docs/03_technical_design.md#hardware-check)、面试复盘 |
| [执行记录](docs/04_execution_log.md) | 当前阶段、环境实测基线、待确认资源和 Step 0 检查表 |
| [昇腾体检报告](docs/05_step0_ascend310b.md) | Atlas 200I A2 / 310B4 的真实系统、CANN、遥测、存储与部署约束 |
| [数据源审计](docs/06_step1_data_source_audit.md) | CrossWOZ 许可与实测统计、RiSAWOZ 使用边界、暂不纳入的数据源 |
| [Step 1 基础底座](docs/07_step1_foundation_report.md) | Python 环境、评测/统计 CLI、63 项测试、20 条假数据闭环与剩余工作 |
| [Step 1 标注手册](docs/08_step1_labeling_manual.md) | 规范意图/槽位映射、拒识/追问口径与边界规则 |
| [Step 1 数据集 v1](docs/09_step1_dataset_v1_complete.md) | 冻结配额、分组防泄漏、OOD/ASR、双哈希 manifest、Oracle 与复现命令 |
| [执行日志](docs/10_execution_log.md) | 按时间记录每次实际操作、结果、异常、产物、验证与下一步 |
| [Step 2 云端环境](docs/11_step2_cloud_environment.md) | AutoDL RTX 4090、容器配额、CUDA/PyTorch、数据盘与 BF16 烟雾测试 |
| [Step 2 模型与依赖](docs/12_step2_models_and_dependencies.md) | 隔离环境、版本锁、Qwen2.5 三模型校验、显存与回退记录 |
| [Step 2 Dev 基线](docs/13_step2_dev_baseline_results.md) | 固定 five-shot Prompt、0.5B/1.5B Dev EM/错误码、资源与归档 |
| [Step 2 训练前就绪](docs/14_step2_ready_for_training.md) | 师生词表对齐（`152,064` vs `151,936`）、ONNX/提取烟雾与显存探测 |
| [USB Jetson 发现](docs/14_jetson_usb_discovery.md) | USB网络/串口枚举、L4T R32.5证据与待认证检查 |
| [Step 3 P0 Dev 结果](docs/15_step3_p0_dev_results.md) | 四组 P0 对比、配对统计、`clarify` 坍缩诊断与 SimPO 下一步 |
| [Step 3B SimPO 与母版选型](docs/16_step3_simpo_and_mother_selection.md) | MiniRBT 30 轮与双 ONNX、930 对 Train 错例挖掘、SimPO 三轮消融与 FP32 合并校验 |
| [Step 4 量化与终评报告](docs/17_step4_quantization_and_locked_test_results.md) | `repetition_penalty` 根因修复、Q4_0 比特级对齐、表 1/2 与四组确认性检验 |
| [浓缩执行日志](docs/18_condensed_execution_log.md) | Step 0–4 里程碑、终评核心数据、排障/事故摘要与下一步 |
| [Step 5 双板环境复检](docs/19_step5_board_preflight.md) | 昇腾 310B4 与 T609/AGX Xavier 32 GB 的现场环境、工具链、功耗模式、遥测与最小烟雾前检查 |
| [Step 5 最小烟雾结果](docs/20_step5_smoke_results.md) | 昇腾 `.om` 两例真机一致性与 Jetson TensorRT 7.1 ONNX 兼容性失败定位 |
| [昇腾 Step 5 实测](docs/21_ascend_step5_validation.md) | NPU `.om` 5 条 Dev 一致性、三轮时延/吞吐/内存/遥测与 `0.5B Q4_K_M` ARM CPU 编译/生成烟雾 |

> 简历标题可沿用项目名；偏硬件岗位可用“端侧轻量语言模型白盒蒸馏、量化与昇腾 310B / TW-T600 部署”。仅写入有日志支持的已完成工作。

## 5. 后续代码仓库标准目录规划

项目正式进入开发阶段后，建议在当前目录内逐步补齐如下代码结构：

```text
EdgeNLU-KD/
├── README.md
├── docs/
│   ├── 01_project_goals_and_metrics.md
│   ├── 02_roadmap.md
│   └── 03_technical_design.md
├── data_pipeline/           # 清洗与切分脚本、label_mapping.csv、标注说明和允许公开的清单
├── training/
│   ├── teacher_lora/        # Qwen2.5-7B-Instruct LoRA 微调配置与脚本
│   ├── extract_logits.py    # 离线提取 Teacher Top-64 LogProb（稀疏 FP16 落盘）
│   ├── encoder_baseline/    # Chinese-MacBERT-tiny / MiniRBT-h256 训练与 ONNX 导出
│   ├── sft_student/         # Qwen2.5-0.5B LoRA / Full SFT 对照训练
│   ├── kd_loss.py           # Top-K + Tail Bucket 白盒蒸馏 Loss（Forward/Reverse/Skew KL）
│   ├── distill_student.py   # 0.5B 白盒蒸馏主训练脚本
│   └── dpo_simpo/           # 训练错例偏好对、SimPO 主线与可选 DPO
├── quantization/
│   ├── export_gguf.sh       # GGUF FP16 / Q8_0 / Q4_0 / Q4_K_M / imatrix 转换脚本
│   ├── qat_recovery/        # 轻量伪量化恢复微调（Q4_0 block-32 对称 STE 伪量化恢复 + 同步数 FP16 对照）
│   └── nlu_schema.gbnf      # 面向 NLU JSON 结构的通用 GBNF 语法约束（兼容 OOD 动态 Schema）
├── deploy_ascend310b/        # AscendCL .om 推理脚本、交叉编译 ATC 脚本、llama.cpp 压测与 npu-smi 采样
├── deploy_tw_t600/          # TensorRT 构建与基准脚本、llama.cpp CUDA 压测、TW-T600 功率与热状态采样
├── eval/
│   ├── eval_nlu.py          # 五类样本的统一评测、分项 F1、EM、JSON 合法率与错误码
│   ├── compare_runs.py      # 配对比较与 McNemar 统计检验
│   └── plot_results.py      # 消融柱状图、量化恢复图与双板 Pareto 图绘制
├── results/                 # 冻结清单 frozen_runs.json、指标、日志和图表（按许可归档）
└── tests/                   # pytest 单元测试（蒸馏 Loss 数值校验、评测指标、数据格式与防泄漏检查）
```
