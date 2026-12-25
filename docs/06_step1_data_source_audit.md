# 06｜Step 1 数据源合规与可用性审计

核验日期：2026-12-24

## 1. 决策

第一版正式基准以 **CrossWOZ** 为主体，原因是其官方仓库包含 Apache-2.0 许可、可复现的提交版本、公开的 Train/Valid/Test 压缩数据和足够的轮级意图、槽位、状态与短多轮信息。

RiSAWOZ 的 BIO、多意图和历史标注更丰富，但其数据明确采用 **CC BY-NC 4.0**，只能用于非商业用途并需要署名。它列为非商业研究可选增强源，不与 CrossWOZ 混成来源不清的统一配额；若启用，输出和 README 必须单独声明许可与使用边界。

SMP2019-ECDT 的常用镜像没有可核验的数据许可，CATSLU 与 CLUE-NLU 的官方身份或使用条款也未闭合，因此均不进入第一版正式训练、验证或锁定测试。设备控制、天气、闹钟、家居等缺口后续用项目自编数据补齐，并明确标为自编，不能伪装成上述第三方数据。

来源台账见 [`data_pipeline/source_registry.csv`](../data_pipeline/source_registry.csv)。

## 2. CrossWOZ 实测

官方仓库 revision：`df82c9fdff91b9b130f2d6b89110d3870ba6260e`。根目录 `LICENSE` 为 Apache License 2.0；数据位于同一仓库，未发现附加的数据限制文件。

| Split | 对话 | 消息 | 用户轮次 | 无动作用户轮次 | 用户唯一文本 | 重复文本行 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 5,012 | 84,692 | 42,346 | 169 | 35,504 | 6,842 |
| Valid | 500 | 8,458 | 4,229 | 16 | 3,811 | 418 |
| Test | 500 | 8,476 | 4,238 | 23 | 3,784 | 454 |

原始压缩包记录：

| 文件 | 字节数 | SHA-256 |
| :--- | ---: | :--- |
| `train.json.zip` | 13,624,132 | `b81f6a0845011bb4593d21dd58e2d76af4dd5d52e300ecc68cb8dee17ccc3cf8` |
| `val.json.zip` | 1,368,203 | `b2b717990f6f0a1c98daaf5dc465e61d42f7de69c0d31e88e674275b1f34c94c` |
| `test.json.zip` | 1,367,462 | `e57703894995211bba8638f130dc7df81e8992b71f3c05c10022ad23d6ca5310` |

完整机器审计在 `artifacts/step1/crosswoz_audit.json`，对应脚本为 [`audit_crosswoz.py`](../data_pipeline/audit_crosswoz.py)。

## 3. CrossWOZ 结构结论

- 顶层是 `dialogue_id -> dialogue` 映射；对话中的键为 `messages`，不是 README 中写的 `message`。
- 每个用户轮包含 `content`、`role`、`dialog_act` 和 `user_state`。动作是四元组；实测顺序为 `[act_type, domain, slot, value]`，与 README 的概括顺序不一致，后续以实测、官方词表和更多样例三方核对。
- 用户动作类型只有 `Inform`、`Request`、`General`、`Select`。`General` 的子类型是 `thank`、`greet`、`bye`。
- 5 个业务领域是酒店、餐馆、景点、地铁、出租。`酒店设施-*` 是动态槽位，须在映射表中折叠为统一槽位类型并保留设施值，不能为每个设施制造独立槽位名。
- 数据提供语义槽位值，不提供 token/字符级 BIO span；本项目首要终点是完整 JSON EM，不要求额外训练 token 级标注器。
- 官方 Split 中重复用户文本不少，不能直接把三个官方文件当成无泄漏基准。生成三集时必须额外按对话、重复文本、模板及衍生关系构造 `group_id`，再冻结清单。
- 对话级多领域不等于同一句多意图；多意图配额必须按单轮 `dialog_act` 实测生成。

## 4. 其他来源结论

- **RiSAWOZ**：官方提交 `1e2d3be2b25a0540519db1664a172d85ddd62b29`；根目录代码许可为 MIT，但 README 的 Data License 明确为 CC BY-NC 4.0。`task1-data-NLU.zip` 含 token、BIO、intent、frame 与 history，适合作为许可允许的非商业增强实验。
- **SMP2019-ECDT**：常用镜像字段简洁，但无 LICENSE 或可追溯官方数据条款。按项目“许可不清不纳入”的规则排除。
- **CATSLU**：数据页面仍在，但比赛及再分发条款未核实，暂缓。
- **CLUE-NLU**：尚未确认唯一权威来源，暂不纳入。

## 5. 下一步

1. 冻结 CrossWOZ 动作元组解释、领域/动作/槽位规范名与 `酒店设施-*` 折叠规则。
2. 基于原始对话 ID、规范化文本和模板关系设计 `group_id`，验证三集无组交叉。
3. 先构造单轮和多意图候选池，再按配额选取 Dev/Test；合成 ASR、拒识、追问与自编设备控制场景单独标记来源和构造规则。
4. 将候选池编译为项目统一 JSONL，冻结双 SHA-256 清单，并用 20 条假数据走通 `eval_nlu` 与 `compare_runs`。
