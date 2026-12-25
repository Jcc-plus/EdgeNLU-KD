# 09｜Step 1 数据集 v1 冻结报告

完成日期：2026-12-24

## 1. 状态

Step 1 的数据、映射、评测与防泄漏底座已完成首个可复现冻结版本 **`edge_nlu_v1`**。该版本可以进入 Step 2 的基线与教师阶段，但仍没有任何真实模型精度、训练、量化或硬件结果。

冻结内容包括：

- CrossWOZ 标签映射与标注手册；
- 自编设备控制、拒识与追问数据；
- Train / Dev / Locked Test / 校准 / 压测五类清单；
- 精确组隔离、OOD 隔离、近重复重验与 SHA-256；
- 评测、配对统计、20 条假数据自测，以及真实 Dev/Test Oracle 契约检查。

## 2. 数据版本与来源

| 来源 | 版本 | 进入正式数据的部分 |
| :--- | :--- | :--- |
| CrossWOZ | `df82c9fdff91b9b130f2d6b89110d3870ba6260e`，Apache-2.0 | 用户轮当前句、历史消息、Inform/Request 映射 gold、真实多轮/OOD/ASR 父样本 |
| 自编设备控制 | `edge_synthetic_v1` | 8 个设备助手意图、OOD 模板、reject/clarify、合成 ASR 父样本 |
| RiSAWOZ | CC BY-NC 4.0 | 未进入 v1，保留为非商业增强选项 |
| SMP2019 / CATSLU / CLUE-NLU | 许可或官方身份未闭合 | 未进入 v1 |

CrossWOZ 原始 6,012 个对话、50,813 个用户消息中，映射后得到 45,741 条至少包含一个 Inform/Request 任务动作的候选行；6,153 条用户轮没有任务动作而未进入候选。映射的结构异常、未知类型、未知领域、未知槽位和非法值均为 0。

`General` commentary 与 `Select` 对话状态元数据不进入 gold。`Select` 在全量中只有极少数 select-only 轮次，不适合作为独立零样本意图。

## 3. 最终配额

| Split | 总行数 | 独立组数 | CrossWOZ | 自编 | 说明 |
| :--- | ---: | ---: | ---: | ---: | :--- |
| Train | 10,000 | 1,316 | 9,001 | 999 | 8,500 clean + 1,500 合成 ASR，ASR 恰占 15% |
| Dev | 500 | 500 | 412 | 88 | 覆盖五类，每组仅一个计分目标 |
| Locked Test | 800 | 800 | 706 | 94 | 每组仅一个计分目标；固定配额全部满足 |
| Calibration | 200 | 200 | 200 | 0 | 全部来自 CrossWOZ 原始 Train，组与 Train 互斥 |
| Stress | 100 | 100 | 100 | 0 | 全部来自 CrossWOZ 原始 Train，组与其他 Split 互斥 |

Locked Test 固定配额：

| 子集 | 数量 | 来源与构造 |
| :--- | ---: | :--- |
| ID 标准集 | 300 | 276 CrossWOZ 单任务动作 + 24 自编单轮 |
| 多意图与短多轮 | 150 | 75 CrossWOZ 多动作 + 75 CrossWOZ 带短历史单动作 |
| 合成 ASR | 200 | CrossWOZ 单动作父样本，使用 `test_v1` 独立噪声规则 |
| OOD 新意图 | 80 | 仅含出租/地铁 4 个 held-out 真实意图，Train/Dev/校准/压测完全未出现 |
| 拒识 / 追问 | 70 | 自编 35 reject + 35 clarify |

Dev 配额为：ID 256、多意图/短多轮 100、ASR 80、自编 OOD 24、边界 40（reject/clarify 各 20）。

Train 构成为 7,601 条 CrossWOZ clean、899 条自编 clean、1,400 条 CrossWOZ ASR 和 100 条自编 ASR。历史输入最多保留当前轮之前 4 条消息，不使用当前回复或未来轮次。

## 4. 分组与防泄漏

- 将 CrossWOZ 三个官方文件放入同一候选池，按规范化文本、对话、模板、显式衍生和字符 shingle 近重复关系构图。
- 候选池共 45,741 条含任务动作的候选行（CrossWOZ 44,660、自编 1,081），合并后产生 71,835 个任务 action、3,729 个初始组；其中 CrossWOZ 核心可用组 2,551，travel OOD 组 893，自编组 285。
- 项目自己的 Split 先分配组，再选择样本；因此不沿用会泄露重复文本的官方文件边界。
- Dev、Locked Test、Calibration、Stress 每组恰好一个计分目标。
- 在最终 11,600 条数据上重新计算近重复组，未发现跨 Split 的精确或近重复组。
- Train/Dev/Calibration/Stress/非 OOD Test 均不含 4 个 travel held-out 意图；Dev 的 3 个自编 OOD 意图也不出现在 Train 或 Locked Test。
- 完整数据含模型输入文本，只保存在 Git 忽略的 `artifacts/`；仓库提交的 manifest 仅含 ID、来源位置、组、标签和查询哈希。

## 5. ASR 规则

- `train_v1`、`dev_v1`、`test_v1` 使用不同替换表与填充词表。
- 替换字符选用有共同拼音读法的近音字，并通过 `pypinyin` heteronym 测试。
- 每个样本按哈希选择约 12%–18% 的 eligible 字符，确定性执行替换、去标点、可选填充词或短重复；同一输入和种子可复现。
- Dev/Test 的干净父样本不进入最终 Dev/Test，只保留来源 ID、哈希和同组关系；Train 的 1,500 条 ASR 与父本同属 Train。
- 该部分只验证文本鲁棒性，不宣称真实 ASR、真实麦克风或端到端语音评测。

## 6. 文件与哈希

完整数据位于 `artifacts/datasets/edge_nlu_v1/`。公开核验清单位于 [`data_pipeline/manifests/edge_nlu_v1/`](../data_pipeline/manifests/edge_nlu_v1)：

| Split | 行数 | 数据 SHA-256 前 12 位 | Manifest SHA-256 前 12 位 |
| :--- | ---: | :--- | :--- |
| train | 10,000 | `b1fa615e6c95` | `51f46b37a93e` |
| dev | 500 | `909583d3c328` | `8db78d43bd1d` |
| locked_test | 800 | `dfe4342653c3` | `181328b78aa5` |
| calibration | 200 | `9620377b1d57` | `2d50f9e5427a` |
| stress | 100 | `394c57828083` | `378c3d57160c` |

完整哈希、字节数和当前构建配置见 [`sha256_manifest.json`](../data_pipeline/manifests/edge_nlu_v1/sha256_manifest.json)，统计见 [`build_report.json`](../data_pipeline/manifests/edge_nlu_v1/build_report.json)。

## 7. 验证结果

- `uv lock --check`：通过，19 个包已锁定。
- `uv run ruff check .`：通过。
- `uv run ruff format --check data_pipeline tests eval scripts`：通过。
- `uv run pytest -q`：**91 passed**。
- `validate_dataset.py`：11,600 条语义记录、5 个数据文件哈希、5 个 manifest 文件哈希、11,600 条 manifest 记录全部通过。
- Dev Oracle：500/500 EM，解析失败 0，Slot Micro-F1 1.0，reject/clarify F1 均为 1.0。
- Locked Test Oracle：800/800 EM，解析失败 0，Slot Micro-F1 1.0，reject/clarify F1 均为 1.0。

Oracle 是把 gold 编码为预测后检查标签和评测契约，不是模型预测。它证明 500/800 条数据均可被严格解析、Schema 归一化和配对统计链路处理，不证明任何模型效果。

## 8. 复现命令

```powershell
uv sync --python 3.12
uv run python -X utf8 -m data_pipeline.build_dataset `
  --extracted-dir artifacts/research/data_sources/crosswoz/extracted `
  --output-dir artifacts/datasets/edge_nlu_v1 `
  --manifest-dir data_pipeline/manifests/edge_nlu_v1
uv run python -X utf8 -m data_pipeline.validate_dataset `
  --dataset-dir artifacts/datasets/edge_nlu_v1 `
  --manifest-dir data_pipeline/manifests/edge_nlu_v1
uv run pytest -q
```

## 9. 已知限制与冻结纪律

- CrossWOZ 的官方 Split 仍保留在 raw provenance 中，但项目 Split 由全局组分配决定；Locked Test 因此包含来自三个原始文件的互不重叠组。
- “ID 标准集”表示单任务动作及多槽位，不保证没有历史。许多 CrossWOZ 后续轮需要前文，强行删除历史会改变语义；多意图/短多轮子集则专门覆盖多动作或显式依赖历史的样本。
- 自编设备控制数据是模板生成，只覆盖 8 个基础意图及独立 OOD/边界模板，分布不代表真实用户。
- Locked Test、Schema、映射、噪声规则和 manifest 已冻结。模型阶段不得据此调参；若发现数据错误，必须发布新版本并记录变更。
