# 07｜Step 1 基础底座里程碑报告

完成日期：2026-12-24

## 1. 当前结论

Step 1 的工程与环境底座已经建立，可以进入真实标签映射和三集构造。当前完成的是“可测试的评测协议 + 数据源决策 + 20 条假数据闭环”，**尚未完成** 8,000–12,000 条 Train、500–800 条 Dev、800 条 Locked Test，也没有任何真实模型结果。

## 2. 本机 Python 环境

- 使用 `uv` 管理 Python 3.12.13，隔离环境位于 `.venv/`。
- 依赖固定于 `pyproject.toml` 与 `uv.lock`：NumPy 2.5.5、Pandas 3.1.2、Pydantic 2.14.4、SciPy 1.18.1。
- 开发工具为 pytest 9.2.0 与 Ruff 0.17.8。
- 本机未安装 PyTorch/Training 栈；训练依赖留到云端 Step 2 单独锁定。
- 复现入口为 `uv sync --python 3.12`。

## 3. 评测与比较协议

实现文件：

- [`eval/nlu_contract.py`](../eval/nlu_contract.py)：严格 JSON、Schema 校验、规范化与安全中文数字转换。
- [`eval/eval_nlu.py`](../eval/eval_nlu.py)：EM、Slot Micro-F1、五类分项、拒识/追问 F1、解析/Schema 比率、错误码与逐样本结果。
- [`eval/compare_runs.py`](../eval/compare_runs.py)：四组预注册比较所需的配对精确 McNemar、Holm 校正和分组 Bootstrap。

已固定的关键口径：

- 围栏文本、尾随解释、`NaN/Infinity`、重复 JSON 键和 Schema 违规均不计正确。
- 单动作对象与单元素数组不等价；多动作数组顺序无关，规范化后重复动作违规。
- `missing_slots` 无序；预测缺行默认以 `missing_prediction` 计错，也可用 `--missing-policy fail` 在评测前失败。
- 槽位键和值执行 NFKC、空白压缩与小写；中文数字只在完整数字表达或安全单位模式中转换，“二手”“五一广场”“二号线”保持不变。
- `asr_noise_error` 需要干净/含噪配对证据，当前只保留代码，不自动作因果归因。

## 4. 自动化验证

- `uv run pytest -q`：**63 passed**。
- `uv run ruff check .`：通过。
- 测试覆盖严格解析、Schema、规范化、EM、槽位 F1、边界 F1、重复/未知/缺失 ID、support 子集、McNemar、Holm、分组 Bootstrap、输入对齐和防重复统计。

## 5. 20 条假数据端到端自测

样本文件为 [`tests/fixtures/dummy_gold.jsonl`](../tests/fixtures/dummy_gold.jsonl) 与 [`tests/fixtures/dummy_predictions.jsonl`](../tests/fixtures/dummy_predictions.jsonl)，覆盖 ID、多意图/短多轮、合成 ASR、OOD、拒识/追问五类。

候选自测结果：

- 分母 20，EM 正确 13，EM 65%。
- 缺失预测 2 条，JSON 解析失败 1 条，Schema 合法 16 条。
- Slot Micro-F1 82.61%。
- 拒识 F1 80%，追问 F1 0%，用于验证边界计数与误拒。
- “七点”没有被擅自转成“7点”，体现保守的数字规范化边界。

全判 `reject` 的假基线 EM 为 10%。配对比较得到候选相对基线 +55 个百分点，`b=11`、`c=0`，双侧精确 McNemar `p=0.0009765625`，10,000 次分组 Bootstrap 95% CI 为 `[35, 75]` 个百分点。该结果只验证脚本链路，不构成模型或项目结论。

## 6. 数据源决策

详细证据见[数据源审计](06_step1_data_source_audit.md)：

- **CrossWOZ**：Apache-2.0、官方提交与三套数据均已核验并下载至 Git 忽略目录，选为第一版正式基准主体。
- **RiSAWOZ**：数据为 CC BY-NC 4.0，可作为非商业研究增强项，不混入当前主配额。
- **SMP2019 / CATSLU / CLUE-NLU**：许可、官方身份或使用条款未闭合，当前不进入正式结果。

CrossWOZ 原始 Train/Valid/Test 分别为 5,012 / 500 / 500 个对话，用户轮次为 42,346 / 4,229 / 4,238。官方 Split 存在跨集合重复文本，因此最终基准必须重新构造跨对话和衍生样本组，不能直接沿用三个文件当无泄漏三集。

## 7. 剩余 Step 1 工作

1. 冻结领域、动作和槽位映射，特别是 `酒店设施-*` 动态槽位的折叠方式。
2. 建立标注手册、必须槽位与拒识/追问规则，构造来源清晰的设备控制自编数据。
3. 基于对话、规范化文本、模板与增强关系合并 `group_id`，实现防泄漏切分。
4. 生成 8,000–12,000 条 Train、500–800 条 Dev、固定 800 条 Locked Test，以及独立校准和压测清单。
5. 冻结两份 SHA-256 manifest，检查配额、重复、OOD 隔离、组隔离及训练/校准/压测互斥。
