# 01｜项目目标、范围边界与核心交付指标

## 1. 项目核心目标

1. **建立中文 NLU 基准**：将多域请求统一为意图和槽位 JSON，覆盖短多轮、合成语音识别噪声、未见意图、拒识与追问。训练、验证和锁定测试三集按来源组隔离。
2. **检验后训练收益**：比较 0.5B 未微调版本、监督微调（SFT）、白盒蒸馏（KD）及偏好对齐（SimPO），判断哪些方法能改善完整请求的理解准确率。
3. **定位量化损失**：以 FP16 为参照，比较 Q8_0、Q4_0、Q4_K_M，分别测量 imatrix 校准、量化感知训练（QAT）和结构语法约束（GBNF）的作用。
4. **验证双板部署**：昇腾 310B 的 P0 要求是判别式 `.om` 在 NPU 上运行、0.5B 在 ARM CPU 上运行；TW-T600 验证 TensorRT 和 `llama.cpp` CUDA 路线。昇腾大模型 NPU 卸载为选做项。
5. **量化硬件取舍**：比较首 token 时延（TTFT）、生成速度、端到端延迟、进程与系统内存、稳态功耗及每次查询的总能耗和净增量能耗，注明测量边界。

---

## 2. 范围边界（Scope）

### In-Scope（本项目聚焦）
- 纯模型输入→输出任务：用户输入文本（含口语噪声/短多轮上下文）→ 极简结构化 NLU JSON（或拒识/追问标签）。
- **白盒知识蒸馏**（Top-64 + Tail Bucket 离线 LogProb 蒸馏），并对照黑盒 SFT 与偏好对齐。
- 默认采用多域中文 NLU 基准：Step 1 必须交付源数据标签到规范意图/槽位的映射表和标注规则；`set_ac` 等例子仅为协议示例，只有纳入并记录映射后才作为正式标签。
- 量化误差定位、校准/恢复微调与推理期约束解码。
- 异构双板（昇腾 310B 4GB + TW-T600 32GB Volta 平台）上的工程适配、算子兼容性排障、内存账本与可测功耗实测。
- 严格的评测纪律：`Train / Dev / Locked Test` 三集严格隔离（按会话分组 + 模板/近重复去重）、Dev/Test 双 SHA-256 manifest、预注册配对检验（McNemar + Holm-Bonferroni 校正 + Bootstrap 95% CI）。
- 数据相关文件仅提交脚本及许可允许公开的清单、标签映射和标注说明，不提交受版权约束的原始第三方数据。

### Out-of-Scope（明确排除，避免跑偏）
- **不做**复杂多智能体编排、ReAct 工具循环、记忆检索数据库或 LangGraph/DSPy 工作流（Agent/Eval 经验由现有 `ROMA-DSPy` 项目覆盖）。
- **不做** `Qwen2.5-1.5B` 的独立蒸馏或微调（`1.5B` 仅以**未微调 Instruct checkpoint few-shot 基线**身份参与跨尺寸精度—延迟—能耗对照）。
- **不做**从零预训练（Pre-training）或大型多模态 VLM 在端侧受限板卡（如 310B 4GB）上的强行部署。
- **不以**未经验证的“纸面估算速度”替代板端实测；**不估算缺失的功耗遥测，不跨电源轨口径直接混比能耗**；所有结论均注明运行平台、精度、线程数、电源模式与样本量。

---

## 3. 选型与验收规则

### 3.1 模型选择与内存估算

初步估计扣除系统和运行时后，昇腾 310B 可用 2.5–3.0 GB；TW-T600 拥有 32 GB LPDDR4x，但实际可用内存、交换空间和常驻服务必须在 Step 0 实测。Step 5 记录运行峰值。下表只用于安排实验，权重文件大小不能代替运行时内存。

| 角色 | 模型 | 预计权重大小 | 验证范围 |
| :--- | :--- | :--- | :--- |
| 云端教师 | `Qwen2.5-7B-Instruct` | BF16 约 15 GB | 在 4090 微调，Dev 达标后导出教师分布，不上板。 |
| 学生 | `Qwen2.5-0.5B-Instruct` | FP16 约 1 GB、Q8_0 约 530 MB、Q4_K_M 约 390 MB | 保留未微调少样本基线；对比 SFT、KD、SimPO 与量化方法，在双板验证 Q4_K_M。 |
| 跨尺寸对照 | `Qwen2.5-1.5B-Instruct` | FP16 约 3.1 GB、Q8_0 约 1.6 GB、Q4_K_M 约 1.05 GB | 未做本项目微调；TW-T600 测 Q4_K_M；310B 上只做可选内存边界测试。 |
| 判别式基线 | `Chinese-MacBERT-tiny` 或 `MiniRBT-h256` | 约 20–40 MB，依具体版本和精度而定 | 选一款可获得的模型，验证 ONNX → TensorRT / Ascend `.om`，只在共同支持的任务上比较。 |

> Step 2 保存权重、tokenizer 和提示模板版本，逐项核对 7B 与 0.5B 的 token 到 ID 映射、特殊符号和有效输出范围。不能仅凭模型同系列或词表大小相同判定可直接蒸馏。

<a id="evaluation"></a>

### 3.2 评测纪律与选型顺序

**所有选型只用 Dev。** 默认先按全 Dev 规范化完全匹配率（EM）从高到低排序，若相同则比较域内 Slot Micro-F1，再相同取下表中先列者。同一方法多个检查点再并列时取较早训练步。记录候选、分数和最终选择。

| 节点 | 候选与判定 | 未通过或并列的处理 |
| :--- | :--- | :--- |
| Step 2 教师准入 | 相比未微调 0.5B Instruct，7B 教师的 Dev 域内 EM 至少高 5 个百分点，且全 Dev EM 更高、双侧配对 McNemar `p < 0.05` | 未通过不提取教师分布；按[路线图第 4 节](02_roadmap.md#risks)处理。此次检查不计入正式检验。 |
| Step 3 选出两条基线 | Best SFT：LoRA、Full SFT；Best KD：Forward KL、Reverse KL | 各组独立排序。Skew-KL（P1）和 DPO（P2）不参与正式选型。 |
| Step 3 选量化母版 | Best SFT、Best KD、Best KD + SimPO | 使用排名首位的 0.5B 权重；若 SFT 胜出，后续结论明确标注来源。 |
| Step 4 选最佳 Q4 | Q4_K_M、Q4_K_M + imatrix、Q4_0 PTQ、Q4_0-QAT | 最佳 Q4 用于离线比较。双板固定测同一母版的原始 Q4_K_M，保留横向可比性。 |
| Step 4 判断是否启用 GBNF | 最佳 Q4 和公共 Q4_K_M 各自与无约束版本配对，要求 Dev 解析失败率为 0 且全 Dev EM 不下降 | 同一配置仅测一次；不通过时记录差值，保留无约束版本。 |

**Step 4 统一终评**：将模型、提示、语法、后端、精度和解码参数写入冻结清单后，每个唯一配置只评一次 Locked Test，表 1/2 共享相同配置的预测。终评结果不能再用于调参、选择模型或决定上板组合。

**确认性统计**：唯一主要终点为全 800 条的规范化 EM。只检验 `Best KD vs Best SFT`、`KD+SimPO vs Best KD`、`Q4_0-QAT vs Q4_0 PTQ`、`Q4_K_M+imatrix vs Q4_K_M`。按[技术设计第 1.5 节](03_technical_design.md#metrics)报告每对的 EM 差值（百分点）、胜负样本数、双侧精确 McNemar 原始与 Holm 校正后的 p 值（整体 α=0.05），以及按会话组配对重采样 10,000 次的 95% 区间。效果为正且校正后显著才写“显著提升”。

**分项报告**：按域内、多意图与短多轮、合成 ASR、未见意图分别输出 EM 和 Slot Micro-F1；另报 JSON 合法率、拒识和追问各自的 F1。两类 F1 分别以全体 800 条为统计范围，每类 35 个正例，所有误触发均计入该类 FP。附样本数、错误码和完整分项结果；小子集作描述性分析。

---

## 4. 四张核心实验输出表模板（验收标准）

> `TBD` 为尚未测量；`N/A` 须说明不适用或遥测缺失原因；可选项未做标注“未执行”；必做项受阻标注“未完成”并链接日志。仅用可追溯的实测数据填表，负结果同样保留。

### 表 1｜后训练与白盒蒸馏消融表（Locked Test 统一终评）

| 模型 / 方法 | 全集 EM（n=800） | ID Intent Acc | ID Slot F1 | ID EM | 多意图/短多轮 EM | 合成 ASR EM（较 ID 降幅） | OOD EM | Reject F1 | Clarify F1 | JSON 合法率 | 备注 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `Qwen2.5-7B` Teacher (LoRA) | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | 教师参考值 |
| 判别式基线 (`MacBERT-tiny` / `MiniRBT`) | N/A | TBD | TBD | TBD | N/A | TBD | N/A | N/A | N/A | TBD | 仅比较共同支持的子集 |
| `Qwen2.5-0.5B-Instruct` 未微调 checkpoint (Few-shot) | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | 未微调学生基线 |
| `Qwen2.5-1.5B-Instruct` 未微调 checkpoint (Few-shot) | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | 跨尺寸基线（对齐表 2/表 3 与 Pareto 图） |
| `Qwen2.5-0.5B` LoRA SFT | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | SFT 对照 |
| `Qwen2.5-0.5B` Full SFT | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | 观察 OOD 过拟合 |
| `Qwen2.5-0.5B` Forward-KL KD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | Top-64 + Tail |
| `Qwen2.5-0.5B` Reverse-KL KD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | Top-64 + Tail |
| `Qwen2.5-0.5B` Skew-KL KD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | P1 可选对比项 |
| `Qwen2.5-0.5B` Best KD + SimPO | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | P0 预注册偏好对齐方案 |

> 判别式基线采用单头意图分类和 BIO 序列标注，无法覆盖所有任务，不报告全 800 条 EM 及全量边界 F1。若单独建模拒识和追问，则在附注中列出可评子集、样本数和分母。表内合成 ASR 与 ID 分数之差仅描述两组样本差异，不能单独归因于噪声。

### 表 2｜低比特量化掉点与恢复对比表（与表 1 同一次 Locked Test 终评）

| 量化 / 恢复方案 | 模型体积 (MB) | 全集 EM（n=800） | ID EM | ID Slot F1 | 合成 ASR EM | OOD EM | Reject F1 | Clarify F1 | JSON 合法率 | 关键掉点 / 恢复说明 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `0.5B` Best FP16 | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | 无损参考基准 |
| `0.5B` 同步数 FP16 对照 | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | 与 QAT 同起点、同训练步数，不做伪量化 |
| `0.5B` 同步数 FP16 对照 → Q4_0 | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | 与 QAT → Q4_0 比较，观察伪量化的额外作用 |
| `0.5B` Q8_0 | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | 8-bit 对照 |
| `0.5B` Q4_0 (RTN) | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | 朴素 INT4 基线 |
| `0.5B` Q4_0-QAT → Q4_0 | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | 与原始 Q4_0 PTQ 比较整体恢复效果 |
| `0.5B` Q4_K_M | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | 双板公共量化基线 |
| `0.5B` Q4_K_M + `imatrix` | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | 领域校准矩阵（Train 子集） |
| `0.5B` 最佳 Q4 + GBNF | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | 注明具体 Q4 格式及相对无约束版本的 EM 变化 |
| `0.5B` 公共 Q4_K_M + GBNF | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | 与上行相同时合并 |
| `1.5B` 未微调 Instruct checkpoint Q4_K_M | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | 跨尺寸端侧精度参考（对齐表 3 与 Pareto 图） |

> 四组确认性对比均关闭 GBNF。未通过 Dev 准入的 GBNF 行标记“未启用”，附 Dev 失败原因，不填终评数值。QAT 仅按 `Q4_0` 的 block-32 网格对齐并核对导出器；同步数对照及跨格式导出只用于描述性分析。

<a id="board-matrix"></a>

### 表 3｜异构双板真机性能、内存与功耗实测表（昇腾 310B 4GB & TW-T600 32GB）

| 平台与模式 | 模型 / 量化 / 后端 | Prefix Cache | TTFT P50 / P95 (ms) | Decode (tok/s) | 单条总延迟 P50 / P95 (ms) | 峰值 RSS / 系统内存增量 (MB) | 平均功耗 (W) [电源轨] | 总能耗 / 净增量 (J/query) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 昇腾 310B 4GB `[P0]` (NPU) | 判别式 `.om` (FP16 / INT8) | — | N/A | N/A | TBD | TBD | TBD | TBD |
| 昇腾 310B 4GB `[P0]` (CPU) | `0.5B` Q4_K_M (`llama.cpp` NEON) | 关 / 开 | TBD | TBD | TBD | TBD | TBD | TBD |
| 昇腾 310B 4GB `[P1 可选]` (NPU) | `0.5B` Q4_K_M / Q4_0 / Q8_0 (`llama.cpp` CANN) | 关 / 开 | TBD | TBD | TBD | TBD | TBD | TBD |
| 昇腾 310B 4GB `[P1 可选]` | `1.5B` 未微调 Instruct checkpoint Q4_K_M (内存边界测试) | 开 | TBD | TBD | TBD | TBD | TBD | TBD |
| TW-T600 32GB（主模式待 Step 0 确认） | 判别式 TensorRT (FP32 / FP16 / INT8) | — | N/A | N/A | TBD | TBD | TBD | TBD |
| TW-T600 32GB（主模式待 Step 0 确认） | `0.5B` FP16 (`llama.cpp` CUDA) | 关 | TBD | TBD | TBD | TBD | TBD | TBD |
| TW-T600 32GB（主模式待 Step 0 确认） | `0.5B` Q8_0 (`llama.cpp` CUDA) | 关 | TBD | TBD | TBD | TBD | TBD | TBD |
| TW-T600 32GB（主模式待 Step 0 确认） | `0.5B` Q4_K_M (`llama.cpp` ARM CPU) | 开 | TBD | TBD | TBD | TBD | TBD | TBD |
| TW-T600 32GB（主模式待 Step 0 确认） | `0.5B` Q4_K_M (`llama.cpp` CUDA) | 关 / 开 | TBD | TBD | TBD | TBD | TBD | TBD |
| TW-T600 32GB（主模式待 Step 0 确认） | `1.5B` 未微调 Instruct checkpoint Q4_K_M (`llama.cpp` CUDA) | 开 | TBD | TBD | TBD | TBD | TBD | TBD |
| TW-T600 32GB（节能档，仅在 Step 0 确认支持后执行） | 判别式 TensorRT INT8 | — | N/A | N/A | TBD | TBD | TBD | TBD |
| TW-T600 32GB（节能档，仅在 Step 0 确认支持后执行） | `0.5B` Q4_K_M (`llama.cpp` CUDA) | 开 | TBD | TBD | TBD | TBD | TBD | TBD |
| TW-T600 32GB（节能档，仅在 Step 0 确认支持后执行） | `1.5B` 未微调 Instruct checkpoint Q4_K_M (`llama.cpp` CUDA) | 开 | TBD | TBD | TBD | TBD | TBD | TBD |

**执行方法**：以上为抽样清单。多精度、缓存“关 / 开”分别拆行，不对其余配置补做全组合。Step 0 先确认 TW-T600 实际暴露的功率/频率模式、散热限制与遥测字段，再将“主模式”和“节能档”替换为真实配置名；若只支持一个模式，不虚构第二档。每个组合按[统一测量协议](03_technical_design.md#measurement)预热后测 3 轮。判别式模型没有首 token 和解码速度。缓存关闭指预热后不复用前缀，另附切换模拟 Schema 时实际复用的 token 数、输出一致性和 TTFT。

**控制变量**：主表默认关闭 GBNF，保证跨尺寸、功率档和缓存对照只改变目标变量。若公共 Q4_K_M 通过语法准入，另在昇腾 ARM CPU 和 TW-T600 主模式的 0.5B 热缓存行各加一条开启 GBNF 的配对记录。每条结果须关联配置 ID、样本数、内存映射方式、热状态和电源轨。没有外接功率计时只报告 `tegrastats` 实际提供的轨；不同轨和“模组输入 / 整板输入 / 整机墙插”边界不得混比。

### 表 4｜端侧硬件瓶颈与工程排障复盘表

| 编号 | 平台 | 遇到的问题 / 异常现象 | 根因定位 | 解决方案 / 规避策略 | 量化前后对比 |
| :---: | :--- | :--- | :--- | :--- | :--- |
| 1 | 昇腾 310B 4GB | 例：`atc` 编大模型 OOM / `GGML_CANN` 算子回退 CPU 或 `npu-smi` 功耗返回 `N/A` | TBD | TBD | TBD |
| 2 | TW-T600 32GB | 例：Volta `sm_72` 编译选项、JetPack/L4T 兼容、TensorRT INT8 校准掉点、被动散热触发降频、40 W 额定功耗及 32 GB eMMC 容量约束 | TBD | TBD | TBD |
| 3 | 双板通用 | 例：OOD 动态 Schema 与 Prefix Cache 混用导致误命中或缓存失效 | TBD | TBD | TBD |
| 4 | 量化与解码 | 例：`Q4_0` QAT 与 `Q4_K_M` 网格不一致、INT4 低频槽位掉点或 GBNF 语法合法但语义错位 | TBD | TBD | TBD |
