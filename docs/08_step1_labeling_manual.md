# 08｜Step 1 CrossWOZ 标签映射与标注手册

版本：2026-12-24 v1
适用来源：`thu-coai/CrossWOZ`，revision `df82c9fdff91b9b130f2d6b89110d3870ba6260e`

## 1. 目的与边界

本手册固定 CrossWOZ 用户轮如何转换为项目统一 NLU gold。机器可读规则见
[`label_mapping.csv`](../data_pipeline/label_mapping.csv)，可调用实现见
[`crosswoz_mapping.py`](../data_pipeline/crosswoz_mapping.py)。

映射只处理用户的 `messages[*].dialog_act`，不把系统回复、数据库查询或跨轮 goal 直接当作当前句的 NLU gold。数据构建器必须先筛选 `role == "usr"`，再调用 `map_dialog_acts`。原始数据不得进入 Git；仓库只提交规则、代码、派生清单和许可允许公开的元数据。

## 2. 实测元组与任务动作

CrossWOZ 顶层是 `dialogue_id -> dialogue` 映射，对话键为 `messages`。用户动作是四字符串列表，实测顺序固定为：

```text
[act_type, domain, slot, value]
```

动作处理规则：

| `act_type` | 处理 | 是否进入任务 gold |
| :--- | :--- | :---: |
| `Inform` | 映射为 `inform_<domain>`，普通槽位保留原始值 | 是 |
| `Request` | 映射为 `request_<domain>`，普通槽位输出 `requested_<slot>="true"` | 是 |
| `General` | 作为 commentary 元数据保留 | 否 |
| `Select` | 作为 dialogue metadata 观察记录保留；可记录观察名 `select_<domain>` | 否 |

`Select` 的实测含义是从系统候选集合中作篇章/状态选择，全量只有极少数 select-only 用户轮，不适合作为独立零样本意图。因此任务 gold 只允许 `Inform` 和 `Request`，不得输出 `select_*`。

## 3. 领域与意图

| 原始领域 | 规范领域 | Inform 意图 | Request 意图 |
| :--- | :--- | :--- | :--- |
| 景点 | `attraction` | `inform_attraction` | `request_attraction` |
| 酒店 | `hotel` | `inform_hotel` | `request_hotel` |
| 餐馆 | `restaurant` | `inform_restaurant` | `request_restaurant` |
| 出租 | `taxi` | `inform_taxi` | `request_taxi` |
| 地铁 | `metro` | `inform_metro` | `request_metro` |

只接受上表领域。未知领域不得猜测映射，必须计入 `unmapped_domain` 并隔离该动作。

## 4. 非设施槽位

以下 21 个实际非设施槽位使用稳定英文 `snake_case`：

| 原始槽位 | 规范槽位 | 原始槽位 | 规范槽位 |
| :--- | :--- | :--- | :--- |
| 名称 | `name` | 评分 | `rating` |
| 推荐菜 | `recommended_dishes` | 地址 | `address` |
| 电话 | `phone` | 周边餐馆 | `nearby_restaurants` |
| 周边景点 | `nearby_attractions` | 游玩时间 | `visit_duration` |
| 门票 | `ticket_price` | 人均消费 | `average_cost` |
| 价格 | `price_range` | 酒店类型 | `hotel_type` |
| 周边酒店 | `nearby_hotels` | 源领域 | `source_domain` |
| 目的地 | `destination` | 出发地 | `departure` |
| 营业时间 | `business_hours` | 车牌 | `license_plate` |
| 车型 | `car_type` | 目的地附近地铁站 | `destination_station` |
| 出发地附近地铁站 | `departure_station` |  |  |

转换规则：

- `Inform` 普通槽位使用规范槽位名并保留原始字符串值，不做模糊改写。
- `Request` 普通槽位使用 `requested_<canonical_slot>`，值固定为字符串 `"true"`。CrossWOZ 的 Request 原始 value 通常为空，构建器不得把它当作缺失槽位。
- `Select` 若用于观察记录，仅允许 `源领域`，把该值映射为规范领域，观察槽位为 `source_domain`；不进入任务 gold。
- `requiredness_not_inferred` 表示 CrossWOZ 没有提供项目最终的按意图必填槽位表。构建器不得因为某槽位在某条样本中没有出现，就自动判定它必填。

`label_mapping.csv` 共 55 行：覆盖固定 revision 中实际出现的 47 个非设施组合和两条酒店设施通配规则（其中 49 行进入任务映射），另保留三条 `General` 排除规则与三条 `Select` 元数据规则。

## 5. 动态酒店设施

原始槽位形如 `酒店设施-<设施后缀>`，后缀非空且保留原值，例如：

```text
酒店设施-无烟房 -> 设施后缀 "无烟房"
酒店设施-SPA   -> 设施后缀 "SPA"
```

| 动作 | 规范槽位 | 规范值 |
| :--- | :--- | :--- |
| `Inform` | `hotel_facility` | 设施后缀 |
| `Request` | `requested_hotel_facility` | 设施后缀 |

Request 的设施规则优先于普通 Request 的 `"true"` 规则。不得为每个设施创建独立槽位名。

## 6. 动作合并与冲突

一个 `(act_type, domain)` 的动作尽可能合并槽位。输出形状：

- 0 个任务动作：返回 `None`，不构造 `reject` 或 `clarify`。
- 1 个任务动作：返回一个 `{"intent": ..., "slots": {...}}` 对象。
- 多个任务动作：返回动作对象列表。

同一个规范槽位出现多个不同值时，JSON 对象无法无损保存重复键，因此按值拆成多个同意图 action。该规则重点覆盖：

- 同一轮多个不同 `酒店设施-*`；
- CrossWOZ 实际存在的多个 `推荐菜`；
- 实际存在的多个 `名称`。

普通槽位若只有一个值，应与设施一起复制到每个拆分后的 action。例如 `Inform 酒店` 同时含价格和两种设施时，产出两个 `inform_hotel` 对象，每个对象都保留价格，并分别携带一个 `hotel_facility`。相同规范键、相同值的重复项去重，不产生额外动作。

## 7. 类型校验与统计

`map_dialog_acts` 的输入必须是 JSON 风格的 list，每个动作必须是长度为 4、四项全为 `str` 的 list；不进行数字、布尔值或嵌套对象强转。返回：

```python
result = map_dialog_acts(message["dialog_act"])
result.gold                 # dict | list[dict] | None
result.commentary           # General commentary 元数据
result.select_observations  # Select dialogue metadata 观察记录
result.stats.as_dict()      # 审计计数
```

关键计数：

- `excluded_general`：结构合法并被保留为 commentary 的 `General` 动作数。
- `excluded_select`：结构合法并被保留为 metadata 的 `Select` 动作数。
- `malformed`：非 list 容器、动作长度错误、非字符串字段或关键字段为空。
- `unmapped_act_type` / `unmapped_domain` / `unmapped_slot`：结构合法但超出固定映射的动作。
- `invalid_value`：`Inform` 值为空，或 `Select` 的 `源领域` 值不是已知规范领域。
- `conflict_splits`：因槽位值冲突而额外增加的动作数。
- `anomaly_count`：`malformed` 与后四类未映射/非法值计数之和；大于 0 的样本应隔离复核，不能静默进入基准。

`General`、`Select` 和正常合并去重不算异常。非 list 的 `dialog_act` 容器按 1 条 `malformed` 记录。

## 8. OOD、reject 与 clarify

- OOD 留出意图固定为四个完整 travel intent：`inform_taxi`、`inform_metro`、`request_taxi`、`request_metro`。两套 OOD 留出清单必须在训练前冻结；这些意图的相关样本、模板、别名和近重复不得进入 Train、Dev few-shot、校准或偏好对构造。
- 映射函数仍能正常为 held-out travel 样本生成 gold，用于 OOD 评测；映射可用不等于该样本可进入训练。
- `reject` 表示请求超出当前 Schema 或业务能力。`General`、`Select`、空动作、未知字段和 malformed 数据不能自动改标成 `reject`。
- `clarify` 表示意图可判定，但当前输入与短历史均缺少该意图的必填槽位。当前映射不自动生成 `clarify`；只有必填槽位规则冻结后，才能从来源清晰的缺槽样本中显式构造并复核。
- 真正的 OOD 新意图、越界请求与缺失必填槽位分别归属 OOD、reject、clarify，三者不得互相替代。

## 9. 防泄漏与原始数据管理

- 原始 CrossWOZ 压缩包、解压 JSON 与任何完整派生文本只保存在 Git 忽略目录。
- 每条派生样本至少保留 `sample_id`、`group_id`、原始 dialogue ID、用户轮索引、来源 revision、历史轮范围与构造规则。
- 先按原始 dialogue 和规范化文本/模板关系分组，再决定 Train/Dev/Locked Test；不得直接沿用官方 split 作为无泄漏证据。
- `history` 只能包含当前用户轮之前的轮次，不能把当前响应或未来轮次放入上下文。
- Dev 只用于开发和选型；Locked Test 在配置冻结前不得查看样本、输出或用于调参。
- 合成 ASR 噪声、改写和继承样本必须与来源组绑定，分组后再增强，禁止跨集合复制同源文本。

## 10. 固定 Revision 全量映射验证

对已核验的三套 CrossWOZ 数据逐条运行 `map_dialog_acts`，结果如下：

| 指标 | Train | Valid | Test |
| :--- | ---: | ---: | ---: |
| 用户轮次 | 42,346 | 4,229 | 4,238 |
| 原始动作 | 93,914 | 9,360 | 9,396 |
| 已映射 Inform/Request 动作 | 80,702 | 8,030 | 8,092 |
| General commentary | 10,921 | 1,107 | 1,079 |
| Select metadata | 2,291 | 223 | 225 |
| 结构错误 / 未映射 / 非法值 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| 合并后任务 action | 59,947 | 5,925 | 5,963 |
| 冲突拆分新增 action | 1,855 | 171 | 184 |
| gold 为 `None` / object / list 的轮次 | 5,123 / 15,922 / 21,301 | 514 / 1,633 / 2,082 | 516 / 1,634 / 2,088 |

三套原始数据共包含 1,756 个至少命中一个保留 travel OOD 意图的用户轮次：Train 1,447、Valid 149、Test 160。这些只是 held-out 候选池，不是最终 OOD 配额；生成最终清单前必须按对话、模板和近重复重新分组，并把保留组的全部样本从 Train/Dev 隔离。

## 11. 验证

```bash
uv run ruff check data_pipeline/crosswoz_mapping.py tests/test_crosswoz_mapping.py
uv run pytest -q tests/test_crosswoz_mapping.py
```

测试必须覆盖 CSV 与服务端映射表一致、General/Select 不入 gold、动态设施拆分、普通槽位冲突、Request 空值、Select 规范值观察、严格类型错误、统计计数和四个 travel OOD 意图仍可生成评测 gold。
