# 03｜核心技术设计、蒸馏代码骨架与异构双板体检手册

## 1. 数据集清单、JSON 协议与防泄漏切分

### 1.1 候选中文 NLU 数据源与目标规模（Train 8,000–12,000 条）

> 2026-12-24 v1 决策：正式主数据源为 CrossWOZ（Apache-2.0），另加明确标记的自编设备控制数据；RiSAWOZ 因 CC BY-NC 4.0 仅留作非商业增强，SMP 因许可不可追溯而排除。实际配额、OOD 与冻结清单见[Step 1 数据集 v1 冻结报告](09_step1_dataset_v1_complete.md)。

| 数据集 | 覆盖场景 | 在本项目中的用途 |
| :--- | :--- | :--- |
| **SMP2019-ECDT / SMP2018** | 天气、音乐、日程、闹钟、家居、导航、短信（~30 类） | 端侧高频单轮意图识别底座 |
| **CrossWOZ / RiSAWOZ** | 中文任务型多轮对话状态追踪 | 提取单轮与 2–3 轮短上下文的**意图 + 槽位键值对**及指代继承 |
| **CATSLU / CLUE-NLU（P2 可选）** | 车载 / 地图 / 音乐 / 视频细粒度槽位 | 补充智能座舱、音箱与边缘终端典型口语场景 |

> 数据合规：仓库仅提交下载、清洗、去重与切分脚本，以及允许公开的映射规则、标注说明和 SHA-256 清单，不直接提交受版权约束的原始第三方数据集。

**Step 1 交付多域中文 NLU 映射表和标注手册。** 上表列出候选来源；实际覆盖范围、可用标注、许可和数量均待核实。

1. 逐来源登记下载地址、版本、文件哈希、许可及使用和再分发条件。使用条件不明确的来源暂不纳入实验。
2. `data_pipeline/label_mapping.csv` 每行记录来源、原始意图与槽位、规范意图与槽位、必填项、值转换、映射依据及版本。跨域同名标签须核对语义后再合并。只有意图标注的记录须补标并复核槽位，或排除并记录原因；不能直接把缺少标注写成空槽位。
3. 项目负责人复核复合意图、跨轮指代与边界样本。`reject` 来自当前 Schema 无法处理的请求；`clarify` 的意图应可判定，但从当前输入及短历史均无法获得必填值。可从同组完整请求移除必填信息构造追问样本。自编、改写及继承样本均要标明原始来源、构造规则和复核结果。

### 1.2 统一结构化输出契约

所有模型（Teacher / Student）统一遵循极简 JSON 输出（避免多余解释废话，降低端侧 Decode 延迟）。下列 `set_ac` 等均为协议示例，不表示已确认源数据含有这些标签；正式 Schema 由 Step 1 的映射表冻结：

```json
{"intent": "set_ac", "slots": {"room": "客厅", "temperature": "24"}}
```

- 缺失必填槽位时：`{"intent": "clarify", "missing_slots": ["time"]}`
- 无匹配意图 / 越界请求时：`{"intent": "reject", "slots": {}}`
- 多意图场景（列表形式）：`[{"intent": "set_ac", "slots": {"temperature": "25"}}, {"intent": "turn_off_light", "slots": {"room": "卧室"}}]`

### 1.3 三集防泄漏切分（Train / Dev / Locked Test）

先按来源与会话 ID 分组；无会话 ID 时按原始记录分组。同源改写、增强、模板或近重复文本跨来源合并到同一 `group_id`，整组只进一个集合。Dev 和 Locked Test 每个独立组只保留一个计分目标，可附 2–3 轮历史。分组后再增强，复查跨集合近重复、组和留出意图的交集均为空。清单须记录 `sample_id`、`group_id`、来源及原始记录 ID、标注版本、子集、切分种子与 SHA-256；仅公开许可允许的字段。

- **Train（8,000–12,000 条）**：含约 15% 合成 ASR 增强；另列互不重叠的校准与压测样本清单，均只取自 Train。压测请求不用于训练、校准、偏好对构造或 few-shot 示例。
- **Dev（500–800 条，SHA-256 冻结）**：覆盖下表五类，用于所有调参和选型。Dev 的 OOD 意图单独留出，不进入 Train，也不得与 Locked Test 的 OOD 意图、别名或模板重合。
- **Locked Test（固定 800 条，SHA-256 冻结）**：调参或修改 Prompt 期间不得查看样本或输出。Step 4 完成 `results/frozen_runs.json` 后统一评测表 1 和表 2，每个唯一配置只评一次。权重、量化、后端、提示、语法和解码参数均相同才可复用预测。不得根据结果再调整后重跑。

| 子集名称 | 样本量 | 构造方式 | 核心评测目标 |
| :--- | :---: | :--- | :--- |
| **ID 标准集** | 300 | 按对话 ID 严格留出的单意图/多槽位样本 | 域内基础能力上限 |
| **多意图 & 短多轮集** | 150 | 复合指令（如“调高温度顺便关灯”）与 2–3 轮指代（“再调低两度”） | 复杂槽位与短上下文追踪 |
| **合成 ASR 口语噪声集** | 200 | `pypinyin` 10%–20% 同音错字替换、去标点、口癖词、汉字/阿拉伯数字混写；Test 噪声规则/错字表与 Train 增强独立生成 | 合成噪声鲁棒性；不宣称真实语音前端评测 |
| **OOD 零样本新意图集** | 80 | 在映射表冻结后预先指定 3–4 个完整意图类；其原始样本、模板和近重复均从 Train/Dev 排除。推理仅提供新 Schema 描述，不提供示例输入或答案 | 零样本新意图泛化 |
| **拒识 / 追问集** | 70 | 35 条无匹配/越界请求标为 `reject`，35 条缺失必填槽位请求标为 `clarify`；独立记录构造依据并人工复核。按 §1.5 在全测试集统计误触发 | 边界控制与防误触发 |

> 首次训练前冻结两套 OOD 清单、标注手册、噪声规则、映射表及 Dev/Test 清单。按五类核对样本和独立组数；配额不足须先补充来源或修订计划，不复制样本凑数。两套 OOD 留出意图均不得作为训练拒识负例、校准数据或 few-shot 示例。

### 1.4 统一错误归因码

`eval/eval_nlu.py` 计划按以下错误码分类。只有 Train 错例可用于构造 SimPO 偏好对（DPO 仅 P2 探索）；Dev 用于诊断，Locked Test 仅用于最终报告。

- `json_parse_fail`：JSON 无法解析或括号/引号闭合错误
- `schema_violation`：缺少必填字段或类型不符合规范
- `wrong_intent`：意图分类错误
- `hallucinated_slot`：编造不存在的槽位键或无中生有填值
- `missing_slot`：漏抽关键槽位
- `wrong_slot_value`：槽位键正确但边界/数值错（如数字归一化错）
- `false_reject_or_miss_reject`：正常请求误拒识，或越界请求未拒识
- `asr_noise_error`：合成噪声扰动导致的错判

<a id="metrics"></a>

### 1.5 统一评测口径与统计检验规范

- **Slot Micro-F1**：以 `(intent, slot_key, normalized_value)` 三元组在子集级做 Micro-F1 汇总（多意图场景按对齐后的意图集合展开）。
- **多意图顺序无关匹配**：将预测列表与金标准列表分别规范化后按集合（`frozenset`）比较，忽略数组顺序差异。
- **语义等价与归一化规则**：统一执行 Unicode NFKC、去首尾/多余空白、中文数字→阿拉伯数字映射（如“二十四”→`"24"`、“两度”→`"2"`）、英文键名与单位小写归一化。
- **规范化 EM**：以完整 JSON 为匹配单位，包括意图、全部槽位或 `missing_slots`（无序）。解析失败、结构不合法、缺失预测均计错，不从分母剔除。所有生成模型按同一 `sample_id` 顺序对齐全体 800 条预测；不支持部分任务的判别式基线只报告可比子集。
- **拒识 / 追问 F1**：分别以 `reject` 和 `clarify` 为正类，在全体 800 条上做 one-vs-rest，分别报告 F1 和 TP/FP/FN。每类 35 个正例，其余 765 条均为负例。ID 误触发计入相应 FP；拒识与追问互相错分时，真类记 FN、预测类记 FP。
- **确认性统计检验**：以全体 800 条 Locked Test 的规范化 EM 为唯一主要终点，只检验 `Best KD vs Best SFT`、`KD+SimPO vs Best KD`、`Q4_0-QAT vs Q4_0 PTQ`、`Q4_K_M+imatrix vs Q4_K_M`。每组执行双侧精确 McNemar 检验，对 4 个 p 值做 Holm-Bonferroni 校正（整体 α = 0.05）。
- **区间与复现**：按会话或独立来源组 `group_id` 配对有放回抽样，每次两模型使用相同的组序列。固定并记录随机种子，Bootstrap 10,000 次，以 EM 差值的 2.5% 和 97.5% 分位数报告 95% 置信区间。分层指标、Slot F1、两类边界 F1 及其他对比（含 `Q4_K_M+imatrix` 相对 `Q4_0`）只作描述性报告。

---

## 2. 白盒离线蒸馏设计：Top-64 + Tail Bucket

`Qwen2.5-0.5B-Instruct` 与 `Qwen2.5-1.5B-Instruct` 的初始对照均为未做本项目微调的 Instruct few-shot 基线；1.5B 仅作对照。记录各模型标识、revision、权重与 tokenizer 哈希、聊天模板及 few-shot 示例 ID（仅取自 Train）。蒸馏前核对 7B 教师与 0.5B 学生的 token ↔ ID 映射、特殊符号及有效输出位置；不一致时暂停提取并定位差异。

### 2.1 为什么必须构造第 $K+1$ 个 Tail Bucket？

计划在单张 24GB 4090 上离线保存 `Qwen2.5-7B-Instruct` 教师在**有效输出 token** 上的 Top-64 对数概率、ID 和尾部概率。按下方数据类型，每个有效 token 的原始载荷为 `64 × (4 + 2) + 4 = 388` 字节，另计元数据。Step 2 以实际有效 token 总数核算磁盘空间；训练 `0.5B` 学生时无需同时加载 7B 权重，记录显存实测峰值。

但若只对 Top-64 做局部归一化，会产生两个严重隐患：
1. 学生把概率分给 Top-64 之外的错误词时**得不到惩罚**；
2. 做 **Reverse KL** 时，词表外教师概率接近 0，直接截断会导致梯度数值不稳定。

**解决方法**：将词表外剩余概率质量聚合成第 $K+1$ 个尾部分布桶 $P(\text{tail}) = 1 - \sum_{k=1}^{K} P^{(k)}$，并**直接以 FP32 标量保存教师侧 `tail_logp`**（仅增加约 1% 磁盘占用，避免 FP16 累加舍入误差）。学生侧先做**全词表 `log_softmax`** 再 gather 出 Top-64 并补上 Tail 桶，使 **Forward KL、Reverse KL、Skew-KL** **守恒 $(K+1)$ 桶级总概率质量**（避免截断重归一化导致的词表外漏惩罚）并数值良定；需注意 Tail 内部词表细节已被折叠，由数据处理不等式，桶级 KL 是全词表 KL 的下界而非严格相等（`tests/` 中增加与全词表 FP32 KL 的数值对比单测，校验 `KL_bucket <= KL_full` 及 Top-64 概率质量覆盖率）。

- **Forward KL**（mean-seeking）：倾向覆盖教师分布全支撑集，但在 0.5B 小容量学生上容易摊平概率、诱发幻觉槽位。
- **Reverse KL**（mode-seeking）：聚焦教师高概率主峰，更贴合容量受限端侧小模型（参考 MiniLLM / GKD 思路）。
- **Skew-KL（Skew Reverse KL）**：用混合分布 $P_{\text{mix}} = (1-\lambda) P_T + \lambda P_S$（默认 $\lambda = 0.1$）做平滑并计算 $\text{KL}(P_S \parallel P_{\text{mix}})$，当 $\lambda \to 0$ 时严格退化为 Reverse KL，兼顾稳定性与 mode-seeking 特性。

> **样本级对齐与防 Packing 错位**：离线提取时必须**按样本存储** `sample_id` 及对应的变长 `(topk_ids_i, topk_logp_i, tail_logp_i)`（形状 `[N_valid_i, K]` 与 `[N_valid_i, 1]`）；训练 `0.5B` 学生时在 `collate_fn` 内按当前 batch 的样本顺序动态拼接并对齐 `shift_labels != -100` 的有效 token，与 shuffle、动态 padding 或 packing 彻底解耦。

### 2.2 PyTorch 参考代码骨架

```python
import math
import torch
import torch.nn.functional as F


# ====== Step A: 离线提取 7B Teacher 的 Top-K LogProb + FP32 Tail (按样本独立落盘) ======
@torch.no_grad()
def extract_teacher_topk(
    teacher_logits: torch.Tensor,
    labels: torch.Tensor,
    k: int = 64,
    temp: float = 2.0,
):
    """
    teacher_logits: [B, L, V], labels: [B, L] (prompt 部分为 -100)
    返回按样本切片后的 list[(topk_ids: int32 [N_i, K], topk_logp: float16 [N_i, K], tail_logp: float32 [N_i, 1])]
    """
    shift_logits = teacher_logits[:, :-1, :].float()
    shift_labels = labels[:, 1:]
    valid_mask = shift_labels != -100  # 只对输出 JSON 部分蒸馏

    outputs = []
    for i in range(shift_logits.size(0)):
        sample_logits = shift_logits[i][valid_mask[i]] / temp   # [N_i, V]
        log_probs = F.log_softmax(sample_logits, dim=-1)        # [N_i, V]
        topk_logp, topk_ids = torch.topk(log_probs, k=k, dim=-1)
        # 在 FP32 全词表空间精确计算 Tail 桶 log-prob，避免 FP16 累加舍入误差
        tail_mask = torch.ones_like(log_probs, dtype=torch.bool)
        tail_mask.scatter_(dim=-1, index=topk_ids, value=False)
        tail_logits = log_probs.masked_fill(~tail_mask, float("-inf"))
        tail_logp = torch.logsumexp(tail_logits, dim=-1, keepdim=True)  # [N_i, 1], float32
        outputs.append((
            topk_ids.to(torch.int32).cpu(),
            topk_logp.to(torch.float16).cpu(),
            tail_logp.to(torch.float32).cpu(),
        ))
    return outputs


# ====== Step B: 训练 0.5B Student 时的白盒蒸馏 Loss (log 空间数值安全版) ======
def whitebox_topk_kd_loss(
    student_logits: torch.Tensor,    # [B, L, V]
    labels: torch.Tensor,            # [B, L]
    teacher_topk_ids: torch.Tensor,  # [N_valid, K], int32 (按 batch 样本顺序拼接)
    teacher_topk_logp: torch.Tensor, # [N_valid, K], float16 (在相同 temp 下提取)
    teacher_tail_logp: torch.Tensor, # [N_valid, 1], float32 (精确 Tail log-prob)
    temp: float = 2.0,
    alpha: float = 0.5,              # KD 权重; 1-alpha 为标准 CE 权重
    mode: str = "reverse_kl",        # "forward_kl" | "reverse_kl" | "skew_kl"
    skew_lam: float = 0.1,           # P_mix = (1 - skew_lam) * P_T + skew_lam * P_S
    eps: float = 1e-6,
):
    shift_logits = student_logits[:, :-1, :]
    shift_labels = labels[:, 1:]
    valid_mask = shift_labels != -100

    # 1. 标准交叉熵损失（锚定硬标签）
    ce_loss = F.cross_entropy(
        shift_logits[valid_mask].float(),
        shift_labels[valid_mask],
    )

    # 2. 学生全词表 log_softmax -> log 空间直接保留 Top-K（避免 exp->clamp->log 截断小概率梯度）
    s_valid_logits = shift_logits[valid_mask].float() / temp
    s_logp_full = F.log_softmax(s_valid_logits, dim=-1)
    s_logp_topk = s_logp_full.gather(dim=-1, index=teacher_topk_ids.long())  # [N_valid, K]
    s_p_topk = s_logp_topk.exp()
    s_sum_topk = s_p_topk.sum(dim=-1, keepdim=True).clamp(max=1.0 - eps)
    s_logp_tail = torch.log1p(-s_sum_topk)
    log_p_s = torch.cat([s_logp_topk, s_logp_tail], dim=-1)                  # [N_valid, K+1]
    p_s = torch.cat([s_p_topk, 1.0 - s_sum_topk], dim=-1)

    # 3. 教师侧 (no grad)：直接拼接 FP16 Top-K + FP32 Tail 后在 log 空间归一化，守恒 (K+1) 桶级质量
    log_p_t = F.log_softmax(
        torch.cat([teacher_topk_logp.float(), teacher_tail_logp.float()], dim=-1),
        dim=-1,
    )                                                                        # [N_valid, K+1]
    p_t = log_p_t.exp()

    # 4. 三种 KL 消融分支
    if mode == "forward_kl":
        kl = (p_t * (log_p_t - log_p_s)).sum(dim=-1).mean()
    elif mode == "reverse_kl":
        kl = (p_s * (log_p_s - log_p_t)).sum(dim=-1).mean()
    elif mode == "skew_kl":
        if not (0.0 < skew_lam < 1.0):
            raise ValueError(f"skew_lam must be in (0, 1), got {skew_lam}")
        log_p_mix = torch.logaddexp(
            log_p_t + math.log(1.0 - skew_lam),
            log_p_s + math.log(skew_lam),
        )
        kl = (p_s * (log_p_s - log_p_mix)).sum(dim=-1).mean()
    else:
        raise ValueError(f"Unknown mode: {mode}")

    kd_loss = kl * (temp ** 2)
    total_loss = (1.0 - alpha) * ce_loss + alpha * kd_loss
    return total_loss, ce_loss.detach(), kd_loss.detach()
```

---

## 3. 量化恢复与推理期优化方案

1. **多档 PTQ 横评**：导出 `FP16`、`Q8_0`、`Q4_0 (RTN)`、`Q4_K_M` GGUF。Step 3 仅在 Dev 上选择模型，Step 4 仅在 Dev 上比较量化和解码配置。表 1、表 2 的所有候选、Prompt、解码参数、模型哈希、评测代码和输入清单冻结后，按 §1.3 统一开展最终评测；完全相同的配置复用预测。
2. **`imatrix` 校准**：仅以 Train 子集生成重要性矩阵。比较 `Q4_K_M` 加校准前后的数字与低频槽位错误，保持权重、输入和推理参数一致。
3. **`Q4_0` 轻量 QAT**：按 block-32 网格实现 STE 伪量化，抽样核对与实际导出器的尺度、舍入和截断是否一致。用相同起点、数据顺序和步数运行不加伪量化的 FP16 对照，另将该对照导出为 `Q4_0`，区分额外训练与伪量化的作用。`Q4_K_M + imatrix` 独立报告，跨格式 `Q4_0-QAT → Q4_K_M` 只作探索。
4. **结构级 GBNF**：`nlu_schema.gbnf` 只约束单意图、拒识、追问、多意图数组及字段类型，不写死意图或槽位枚举。对最佳 Q4 与上板公共基线 Q4_K_M 分别只切换 GBNF（配置相同则合并）。**仅在 Dev 的 `json_parse_fail = 0` 且全量 EM 不低于无约束版本时启用**；否则保留无约束方案，记录失败及差值。最终测试如实报告，不因结果调整规则或重测。动态枚举语法的切换开销仅列 P1。
5. **三段式 Prompt 与前缀缓存**：`A` 为固定指令及 JSON 协议，`B` 为当前 Schema，`C` 为短历史与请求。同一 Schema 预期复用 `A+B`；切换 Schema 时按实际 token 序列计算最长公共前缀（LCP），不预设精确落在 `A` 末尾。
   - **Step 1，本机 CPU**：仅用假数据检查拼接、Schema 切换前后的公共前缀及期望位置，不据此认定缓存命中。
   - **Step 5，双板真机**：用独立的 Train 压测样本和模拟新 Schema，对照缓存关闭、同 Schema 热命中和 Schema 切换的复用 token 数、输出与首 token 时延。核对后端日志和无缓存输出；无法证明命中时标注未验证。禁止使用 Locked Test 的输入、输出或留出意图做压测。

---

## 4. 异构双板真机部署方案与统一测量协议

平台、模型、精度、功率模式和缓存开关组合以[项目目标与指标表 3](01_project_goals_and_metrics.md#board-matrix)为准。所有环境版本、可用后端和功率档位以 Step 0 记录为准。每个配置及功率模式独立留存日志，无法运行的配置记录原因，不用其他档位替代。

### 4.1 昇腾 310B（4GB｜ARM64 + CANN / AscendCL）

- **P0**：判别式模型以 `.om`（FP16 / AMCT INT8）通过 AscendCL 在 NPU 上运行；`0.5B Q4_K_M` 通过 `llama.cpp` 运行在 ARM64 NEON CPU 上。分别核实实际后端。
- **P1**：确认板端 CANN 与锁定的 `llama.cpp` 版本支持 `GGML_CANN` 后，按表 3 记录实际 NPU 卸载与 CPU 回退比例；也可测试未微调 1.5B Instruct 的 Q4_K_M 内存边界。**P2**：`0.5B` 静态 KV `.om` 尝试限时 1–2 天，超时保留 P0。
- **交叉编译**：避免在 4GB 板端用 `atc` 编译大模型。Step 4 退卡前在 AutoDL x86_64 Linux 的 `/root/autodl-tmp/Ascend` 安装与 Step 0 对应的 `Ascend-cann-toolkit_*.run`，按 `atc --soc_version=<精确型号>` 编译判别式 `.om`，记录日志并下载校验。需重编时优先在预算内使用 x86 CPU 实例。

### 4.2 TW-T600（32GB｜Volta `sm_72`）

- **硬件基线**：厂商标称 512 核 NVIDIA Volta GPU、48 Tensor Cores、8 核 Carmel CPU、32 GB LPDDR4x、32 GB eMMC、32 TOPS、核心板加主板额定 40 W、被动散热。产品规格只用于准备实验，Step 0 必须通过板端命令核实实际 SoC、内存、存储、JetPack/L4T、驱动与可用功率模式。
- **判别式**：`PyTorch → ONNX → TensorRT (.engine)`，以 Train 子集校准 INT8，按表 3 实测指定精度和模式。使用固定 Dev 样例检查转换前后输出是否一致，记录偏差。
- **生成式**：核实 JetPack、CUDA、TensorRT、编译器与 `llama.cpp` 版本组合后记录构建参数（如 `-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=72`，仅在实际工具链确认后采用）。使用 `-ngl 99` 等参数时仍须记录实际 GPU 卸载层数和 CPU 回退。固定桌面状态、线程数、`jetson_clocks` 状态和功率模式。
- **存储与热约束**：32 GB eMMC 同时容纳系统、工具链和模型时可能紧张；Step 0 核实可用空间与是否已有 M.2 NVMe。被动散热下长期压测必须同步记录温度、CPU/GPU 频率、降频与恢复时间，并明确环境温度和风道条件。

<a id="measurement"></a>

### 4.3 端侧内存、Swap 与功耗统一测量协议

- **测试负载**：从 Train 单列独立压测清单，固定请求顺序、长短分布、输出上限与批量大小。使用相同顺序比较各配置；记录实际输入、输出 token 数。判别式仅测端到端延迟；生成模型同时记录 TTFT 和 Decode tok/s。
- **Swap 隔离**：编译时按需启用 4–8 GB Swap。正式采样前关闭 Swap，或按进程核验 `/proc/<pid>/status` 中 `VmSwap = 0` 且采样窗口内无新增 major page fault。
- **统一内存双口径**：同时记录进程峰值 RSS 与相对模型加载前的系统内存增量（`tegrastats RAM` / `free -m` / `npu-smi`），注明 `llama.cpp` 是否使用 `--no-mmap`。
- **稳态功耗采集**：同一模式先测空载基线。预热后每个配置独立重复 **3 轮**；每轮至少 **30 秒**且达到对应模型的请求量下限（判别式 ≥ 1,000 次，生成式 ≥ 100 次），不足则延长。生成模型使用贪婪解码 `temperature = 0`。TW-T600 若系统提供 `tegrastats`，以 100 ms 间隔同步采集并保留原始日志；若缺失则记录 `N/A`，不得编造。保存每轮样本数、时长、延迟 P50/P95、功耗、温度与频率，汇总三轮中位数与标准差。
- **电源轨边界与净增量能耗**：
  - `Total J/query = 平均功耗(W) × 稳态总时长(s) / 总请求数`；
  - `Delta J/query = (平均功耗 - 空载基线功耗) × 稳态总时长(s) / 总请求数`；
  - TW-T600 在 Step 0 根据 `tegrastats` 实际字段确定可用轨；若出现 `VDD_IN`、`VDD_CPU_GPU_CV` 等轨，逐轨分别记录并明确其是模组轨还是整板轨。没有外接功率计时不能把板载轨表述为墙插整机功耗。昇腾 310B 同理，若固件返回 `N/A` 则如实记录 `N/A（固件无功耗遥测）`，**严禁跨平台或跨电源轨直接混比**。

---

<a id="hardware-check"></a>

用于两块板的只读体检脚本已放在 [`scripts/probe_step0_boards.sh`](../scripts/probe_step0_boards.sh)。在板端执行 `sudo bash scripts/probe_step0_boards.sh` 并保存完整输出；脚本只查询信息，不安装软件或修改配置。以下命令保留为脚本中核心检查项的人工核对版本。

2026-12-24 已完成昇腾板首轮体检，结果与部署约束见[昇腾 310B 板端体检报告](05_step0_ascend310b.md)；TW-T600 体检暂缓。

## 5. Step 0 双板体检命令（直接复制执行）

### 昇腾 310B（4GB）体检
```bash
free -h
swapon --show
lscpu | grep -E "Model name|CPU\(s\)|Flags"
npu-smi info
cat /usr/local/Ascend/ascend-toolkit/latest/version.cfg 2>/dev/null || ls /usr/local/Ascend/
which atc g++ cmake
```
> 记录 SoC 精确型号（供 `atc --soc_version` 使用）、CANN 版本及 `npu-smi info` 的实际 Power 字段。版本号本身不能证明 `GGML_CANN` 算子能够在设备上运行。

### TW-T600（厂商标称 32GB）体检
```bash
free -h
swapon --show
df -h
lsblk -o NAME,SIZE,TYPE,MOUNTPOINTS
lscpu
head -n 1 /etc/nv_tegra_release
nvcc --version 2>/dev/null || true
dpkg -l | grep -E "tensorrt|cuda-toolkit"
nvpmodel -q
trtexec --version 2>/dev/null || true
which trtexec g++ cmake
cat /etc/nv_boot_control.conf 2>/dev/null || true
ls /sys/devices/system/cpu/cpu0/cpufreq 2>/dev/null
ls /sys/class/thermal 2>/dev/null
timeout 3s tegrastats --interval 1000 2>/dev/null || true
```
> 记录实际设备型号/兼容配置、JetPack / L4T、CUDA、TensorRT、`trtexec`、CPU/GPU 频率、32 GB 内存与 32 GB eMMC 的可用容量、当前功率模式和遥测字段。`nvpmodel -q` 的当前模式不等于所有可用模式；若命令、接口或 `tegrastats` 不存在，要保留错误输出并记为未验证，不能根据产品参数推断可用。

---

<a id="review"></a>

## 6. 面试复盘：实验期间保留证据的六个问题

1. **SFT 与蒸馏阶段**：`0.5B` 全参微调 vs LoRA 在域内精度和 OOD 未见意图泛化上有什么差异？
2. **白盒蒸馏 KL 选择**：为什么只保存 Top-64 LogProb 必须加第 65 个 Tail Bucket？Forward KL、Reverse KL 与 Skew Reverse KL 在槽位抽取/幻觉上表现有何不同？为何离线提取必须按样本存储并避免 packing 错位？
3. **偏好对齐收益**：SimPO 对各类错误码有何影响？是否出现过度拒识？若做 P2 的 DPO 探索，应单独复盘。
4. **量化掉点与恢复**：`FP16 → Q4_K_M / Q4_0` 具体掉在哪些样本？为什么 QAT 要严格对齐 `Q4_0` block-32 并加同步数 FP16 对照？`imatrix`、QAT 与结构级 GBNF（兼容 OOD）各自贡献了多少收益、是否真的提升了 Exact Match 而不仅是语法合法率？
5. **异构硬件约束与加速机制**：为什么要在退卡前用 x86 CANN 环境预编译 `.om` 而不能直接在 4GB 310B 板端 `atc`？统一内存架构下为何压测要禁 Swap 并同时记录 RSS 与系统内存增量？TW-T600 的 Volta `sm_72` Tensor Core、32 GB LPDDR4x 带宽、被动散热和 32 GB eMMC 分别如何影响实际吞吐与瓶颈？
6. **Prefix Cache 与能耗权衡**：三段式 Prompt 与原生 LCP 缓存是否降低 TTFT？切换模拟 Schema 时，如何验证输出正确？在 TW-T600 实际支持的功率模式中，`0.5B`、未微调 `1.5B Instruct` 与判别式模型的延迟和 `Total / Delta J/query` 各有何差别？板载遥测究竟覆盖哪条电源轨，因此哪些结论不能外推到整板或墙插功耗？
