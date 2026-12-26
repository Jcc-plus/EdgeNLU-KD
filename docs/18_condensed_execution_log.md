# 18｜EdgeNLU-KD 详细浓缩执行日志（Step 0 – Step 5 后续）

> 时间范围：2026-12-24 14:57 – 2026-12-26 10:15（UTC+08:00）
> 当前状态：**Step 1–4 全部完成并通过本机离线复现与 18/18 SHA-256 校验，AutoDL 已关机；Step 5 昇腾 310B4 分支收口（`MiniRBT` NPU `.om` 三轮正式实测 + 24 层 `Qwen2.5-0.5B` 原生 NPU `.om` 双 Bug 修复/100-req 压测/Dev-500 99.40% 对齐 + ARM CPU 烟雾与短探针归档）；ARM CPU 长压测由用户决定不执行，`TW-T600 / T609` 暂停；已进入 Step 6 最终交付。**
> 说明：本文为公开脱敏的详细汇总版，不记录任何 IP、端口、凭据、私钥或本机绝对路径；逐次操作原稿见 [项目执行日志](10_execution_log.md)。

---

## 1. 项目概览与阶段进度

**范围边界**：输入为中文用户请求及可选短多轮历史，输出极简结构化 NLU JSON（单意图、多意图数组、追问 `clarify`、拒识 `reject`）。聚焦 **白盒蒸馏（Top-64 + FP32 Tail）→ SimPO 对齐 → 低比特量化恢复 → 异构双板部署**；不做 Agent 编排、不从零预训练、不微调 `Qwen2.5-1.5B`（仅作未微调跨尺寸对照）。

| 阶段 | 时间段 (UTC+08:00) | 核心交付 | 状态 |
| :--- | :--- | :--- | :---: |
| **Step 0** | 12-24 14:57–18:01；12-25 18:04–18:07 补验 | 本机基线；昇腾 310B4 实测体检；Jetson/TW-T600 身份、系统、CUDA/TensorRT、功率模式与存储复检 | 已完成 |
| **Step 1** | 12-24 15:09–15:56 | `edge_nlu_v1` 数据集冻结、防泄漏校验、严格评测与统计检验 CLI | 已完成 |
| **Step 2** | 12-24 16:09–19:27 | 云端隔离环境、词表对齐、Dev 基线、7B 教师准入、10k Top-64 离线缓存 | 已完成 |
| **Step 3** | 12-24 19:27–12-25 02:48 | SDPA/lm_head 加速、P0 四组学生、MiniRBT 30ep + 双 ONNX、SimPO 三轮消融与母版合并 | 已完成 |
| **Step 4** | 12-25 02:48–10:18 | `llama.cpp` CUDA 编译、9 个 GGUF、`Q4_0` 比特级校验、CANN `.om`、冻结清单、Locked Test 唯一终评、18/18 备份校验与关机 | 已完成 |
| **复核与发布** | 12-25 10:54–11:05 | 全量离线复现、脱敏、哈希笔误修正、`Jcc-plus/EdgeNLU-KD` 公开仓库创建与推送 | 已完成 / 进入 Step 5 |
| **Step 5 后续：Qwen 昇腾原型** | 12-25 22:18–12-26 01:38 | Qwen2.5-0.5B 两层 `.om` POC；MatMul-mean 修复 S64 跨行异常；三链路真实 KV Decode 与负对照；单 OM 动态档位回归；工单附件打包 | 已完成（归档至 `poc_debug/`） |
| **Step 5 收口：24L 原生 NPU `.om`** | 12-26 01:40–10:15 | `--external-embed` + L1-Scaled `MatMulMean` 修复 Massive Activation 溢出；Gate 1–3；Phase C 100-req 压测；全量 Dev-500 `99.40%` 对齐；ARM CPU 短探针归档 | 已完成（见[23 号报告](23_ascend_qwen25_05b_om_deployment.md)） |
| **Step 6 最终交付** | 12-26 10:15–10:26 | 三张结果图、表 1–4 汇总、README 与实验总结报告 | 已完成（见[24 号报告](24_step6_final_summary.md)） |

---

## 2. 环境与硬件基线

| 节点 | 已实测配置 | 关键约束 / 待核实项 |
| :--- | :--- | :--- |
| **本机开发机** | Windows 11 家庭中文版（Build 26300）、Ryzen 7 H 255（8C16T）、23.31 GiB RAM、Radeon 780M（无 CUDA）、Git `2.55.0`、`uv 0.11.13`（CPython `3.12.13`） | 无 WSL/CMake/CUDA；仅负责数据清洗、评测、绘图、文档与归档校验 |
| **AutoDL 云端** | RTX 4090（24,564 MiB，128 SM，`sm_89`，450 W，BF16 实测 ~142.37 TFLOP/s）、容器配额 13 CPU / 60 GiB RAM、系统盘 30 GB、持久数据盘 49 GB、PyTorch `2.12.1+cu130`、CUDA `13.0`、Triton `3.7.1`、`transformers 5.24.1`、`peft 0.22.0`、`onnx 1.24.0`、`onnxruntime 1.32.0`、`pypinyin 0.56.0` | FlashAttention-2 无 CUDA 13 轮子，改用 `sdpa` + `training/fast_attention.py`；已关机（计费状态需平台后台人工复核） |
| **昇腾板（已体检）** | **Atlas 200I A2 / `Ascend310B4`**、Ubuntu `22.04.5`、4 核 AArch64、系统内存 3.43 GiB（可用 ~2.5 GiB）、NPU 内存 3,513 MB、根分区余 ~14 GB、8 GiB Swap 未用、CANN `7.0.RC1`（`7.0.0.5.242`） | `atc` 需加载 `set_env.sh`；`npu-smi` 可读 NPU 功率/温度/内存；`proc-mem` 不支持；仅测 P0（`.om` NPU + `0.5B Q4_K_M` ARM CPU） |
| **第二块板（已认证）** | 设备树为 **`Jetson-AGX-T609-GMSL2-SENYUN` / `nvidia,galen` / `tegra194`**；L4T `32.5.0` / JetPack `4.5`、Ubuntu `18.04.6`、CUDA `10.2.89`、TensorRT `7.1.3`；实测内存约 **32 GB**、8 核 Carmel、477 GB NVMe（可用约 324 GB）、8 档 nvpmodel | `jetson_release` / 启动配置仍报 16 GB 或 P2888-0001/0004 冲突，厂商型号字符串无法由软件确认；当前无 `VDD_*` 电源轨；CUDA 10.2 / GCC 7.5 与 Step 4 的 CUDA 13 `llama.cpp` 存在兼容风险 |

---

## 3. Step 1｜数据基线 `edge_nlu_v1` 与评测协议

### 3.1 合规与切分（`11,600` 条，`2,916` 组）

- **数据源**：主源 **CrossWOZ（Apache-2.0）** + 明确标记的自编 8 类设备控制与边界样本；RiSAWOZ（CC BY-NC 4.0）仅保留非商业参考；SMP、CATSLU 等因许可条款未闭合排除。
- **防泄漏处理**：排除 `Select/General` 噪声动作；修正 CrossWOZ 三值冲突产生重复 action 的问题（唯一值笛卡尔展开）；按会话与 LSH 近重复文本分组隔离后再做增强；三套独立 `pypinyin` 同音错字/口癖/数字混写 ASR 规则；Dev 与 Locked Test **每组仅保留 1 个计分目标**。

| Split | 样本数 | 构成说明 | SHA-256（来自 `results/frozen_runs.json`） |
| :--- | ---: | :--- | :--- |
| `train.jsonl` | 10,000 | 含 ~15% ASR 增强（1,500 条）、**`clarify` 27 条**、**`reject` 44 条** | `b1fa615e6c95fcdcea1b118f928cff5d0d6eaf1079b40d819a57049420c8e2c3` |
| `dev.jsonl` | 500 | ID 256 / 多轮 100 / ASR 80 / OOD 24 / 边界 40（20/20） | `909583d3c328f60204384ea7aa243d3f128651527512dce164ab35ec6cd30e5a` |
| `locked_test.jsonl` | 800 | ID 300 / 多轮 150 / ASR 200 / OOD 80 / 边界 70（35/35） | `dfe4342653c30097101c47e8be496d53a025d189e9b0fc8b6e14f61d59c1a9f1` |
| `calibration.jsonl` | 200 | Train 衍生 CrossWOZ 子集（仅用于 `imatrix` 校准） | `9620377b1d573166a10ef1fd83b473e00e13aa91a5acad460ccf4c795fd0f8a8` |
| `stress.jsonl` | 100 | Train 衍生独立压测集（仅用于 Step 5 性能与缓存压测） | 见 Step 1 清单（不用于训练/校准/终评） |

- **校验结论**：`python -m data_pipeline.validate_dataset` 通过（5 数据哈希 + 5 manifest 哈希 + 11,600 条记录零泄漏）；Dev `500/500`、Locked Test `800/800` Oracle EM 达 `100%`。

### 3.2 评测与统计纪律

- **主要终点**：全集规范化完全匹配率（EM），多意图按集合顺序无关比较；槽位执行 NFKC、空白压缩、小写及中文数字归一化；解析失败（含重复 JSON 键、`NaN/Infinity`、多余文本）、结构不合法、缺失预测一律计错不剔除。
- **边界 F1**：`reject` / `clarify` 均在全测试集（`n=800`，各 35 正例）上做 one-vs-rest 统计，所有误触发计入对应 FP。
- **确认性检验族**：固定 4 组（均关闭 GBNF），双侧精确 McNemar + **Holm-Bonferroni 校正（α=0.05）** + 按 `group_id` 组配对 Bootstrap **10,000 次（seed=`20261224`）** 95% 区间。
- **防泄漏闸门**：所有选型与调参仅用 Dev；Locked Test 由 [`results/frozen_runs.json`](../results/frozen_runs.json) 冻结后经 `eval/run_locked_test.py` 强制防覆盖，每个唯一配置**仅评测一次**。

---

## 4. Step 2｜词表对齐、Dev 基线、教师准入与离线缓存

1. **师生词表核验**（`training/check_tokenizer_alignment.py`）：`Qwen2.5-0.5B / 1.5B / 7B-Instruct` 三者 `tokenizer_len = 151,665`、`get_vocab()`、特殊符号（`<|endoftext|>=151643`, `<|im_start|>=151644`, `<|im_end|>=151645`）与 `chat_template` 完全一致；**差异在于 `7B` 的 `lm_head` 维度为 `152,064`（多出 128 个未使用填充行）而 `0.5B/1.5B` 为 `151,936`**，提取时通过 `--valid-vocab-size 151936` 切片后再做 `log_softmax` 与 `topk`。
2. **未微调 Dev 基线**（`step2_fewshot5_v1`）：`0.5B` EM **3.40%**（17/500，ID 6.64%，Slot F1 9.45%，JSON 80.6% / Schema 56.8%）；`1.5B` EM **12.20%**（61/500，ID 16.80%，Slot F1 24.62%，JSON 95.4% / Schema 94.0%）。
3. **7B 教师 LoRA 训练与准入**（`teacher_lora_e1_b2_ga8_v2`，1 epoch，BF16 + `sdpa`）：
   - 显存调优：`bs=1, ga=16` 因碎片化仅 48% GPU 利用率（11.0 s/it, 23.67 GiB）；切为 `bs=2, ga=8` + `expandable_segments:True` 后达 100% 利用率（5.77 s/it, 19.03 GiB 预留 / 18.25 GiB 分配），提速 **1.91×**、总耗时 **59m44s**（`train_loss=0.0271`）。
   - Dev 500 准入通过（`admitted: true`）：全集 EM **77.40%**（387/500，较 `0.5B` **`+74.00 pp`**，McNemar `b=374, c=4, p=2.75e-105`），ID **76.95%**，Slot F1 **89.49%**，OOD **62.50%**，Boundary **92.50%**（Reject F1 95.24%，Clarify F1 87.18%），JSON/Schema **100.0% / 100.0%**。
4. **离线 Top-64 + FP32 Tail 蒸馏缓存**（`teacher_e1_top64_t2_v1`）：20 个 `.npz` 分片、**10,000 样本 / 343,391 有效答案参数位置**、`135,494,752 B`（129.2 MiB）、`temp=2.0`、`vocab_size=151936`、`max_mass_error=3.45e-4`、`mean_topk_mass=86.45%`，16/16 打乱抽检全部通过。

---

## 5. Step 3｜学生 SFT/KD、`MiniRBT` 重训与 SimPO 对齐

### 5.1 性能优化与 P0 四组学生（Dev n=500）

- **训练加速**：新增 `training/fast_attention.py`（进程内展开 GQA KV 头避开 `transformers 5.24 + torch 2.12` 下 4D float mask 触发的 SDPA `math` 回退），并仅对 `labels != -100` 的有效答案 hidden state 过 `lm_head`（与全序列计算 loss 差值 `0.000000`），单步耗时由 `1.1–1.5 s` 降至 `0.42–0.78 s`，峰值分配显存降至 `14.0–17.3 GiB`。
- **P0 训练对比**（1 epoch，`bs=8, ga=2`，`T=2.0, α=0.5`，对齐预检 `10,000/10,000` 精确一致）：

| 候选（`0.5B`） | 全集 EM (Dev) | ID EM | OOD EM | Slot F1 | Reject F1 | Clarify F1 | JSON / Schema | 耗时 / 显存 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Full SFT` (`lr=2e-5`) | 65.40% (327) | 69.53% | 4.17% | 82.91% | 90.00% | 0.00% | 99.4% / 99.2% | 232.7 s / 14.04 GiB |
| `LoRA SFT` (`lr=1e-4`) **[Best SFT]** | 65.60% (328) | 70.31% | 4.17% | 82.35% | 88.37% | 0.00% | 100.0% / 99.8% | 423.7 s / 17.18 GiB |
| `Forward-KL KD` (LoRA) | 66.40% (332) | 70.31% | 16.67% | 82.45% | 88.37% | 0.00% | 100.0% / 100.0% | 438.3 s / 17.32 GiB |
| `Reverse-KL KD` (LoRA) **[Best KD]** | **67.80% (339)** | **71.88%** | **25.00%** | **83.65%** | 76.00% | 0.00% | 100.0% / 100.0% | 427.7 s / 17.32 GiB |

- **Dev 配对统计**：`reverse_kd vs lora_sft` **`+2.20 pp`**（`[+0.80, +4.00]`, `14/3`, `p=0.01273`）；`reverse_kd vs forward_kd` `+1.40 pp`（`p=0.1185`）。
- **核心短板**：全部 4 个 `0.5B` 均 **`Clarify F1 = 0.00%`（0/20）**；`reverse_kd` 将 8 条 `clarify` 误判为 `reject` 拉低 `Reject F1` 至 `76.00%`。

### 5.2 `MiniRBT-H256` 30 轮收敛重训与双 ONNX

- 初版 5 轮（`v2`）欠拟合仅获 **16.0% 严格 EM**（83/100 违反严格 BIO 转移）。重训至 **30 epoch**（CUDA, `bs=32, lr=5e-4`）后，Dev 支持子集（`n=100`）达 **75.00% 严格 EM（+59.0 pp）**、Slot Micro-F1 **85.53%**（ID `n=76`: EM **81.58%** / Slot F1 **89.92%**；多轮 `n=12`: EM **83.33%**；ASR `n=12`: EM **25.00%**）；JSON 合法率 **87.0%**。
- 导出两版 opset-14 ONNX 并经 32 条 Dev 样本 ORT 校验（intent/slot argmax 匹配率均 **100.0%**）：
  - 动态 `minirbt_h256.onnx`（39.4 MiB, `max_abs_diff = 1.98e-5`）
  - 静态-192 `minirbt_h256_static192.onnx`（39.4 MiB, `max_abs_diff = 2.00e-4`）

### 5.3 SimPO 错例挖掘、三轮消融与母版合并

- **Train-only 挖掘**（`reverse_kd`, 10,000 条, `1,086.6 s`）：Train EM **90.70%**，挖出 **`930` 对真实错例**（零合成伪负例）：`action` 476、`multi` 423、**`clarify` 27/27（100%）**、`reject` 4/44；按子集 `train` 771、`asr` 159；主错误码 `wrong_intent` 681、`hallucinated_slot` 82、`wrong_slot_value` 79、`missing_slot` 67、`false_reject_or_miss_reject` 20、`json_parse_fail` 1。
- **三轮参考无模型 SimPO 消融**（`beta=2.0, gamma=0.5`, 接 `reverse_kd` 继续 LoRA，Dev `n=500`）：

| 版本 | `lr` / `ep` / `sft_w` / `bo` | 全集 EM (Dev) | ID EM | ASR EM | OOD EM | Reject F1 | Clarify F1 | 诊断结论 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `simpo_v1` | `2e-5` / 2 / `0.1` / 1 | 30.00% (150) | 39.84% | 17.50% | 0.00% | 0.00% | 39.60% | **似然位移坍缩**：`chosen_avg_logp` 由 `-0.17` 跌至 `-0.88`，`clarify` 误触发 61 次 |
| `simpo_v2` | `5e-6` / 1 / `1.0` / 4 | 76.40% (382) | 85.55% | 83.75% | 12.50% | 0.00% | 45.98% | 反位移生效（+46.4 pp），但 `bo=4` 放大 `clarify:reject=108:16` 吞噬全部 `reject` |
| **`simpo_v3` [母版]** | `5e-6` / 1 / `1.0` / 1 | **79.80% (399)\*** | **89.06%** | **83.75%** | **33.33%** | **85.71% (FP=0)** | **66.67%** | 自然错例分布 + NLL 锚点，`chosen_avg_logp` 稳守 `-0.13` 附近 |

> \*`79.80%` 为 Step 3 默认 `generation_config.json`（`repetition_penalty=1.1`）口径；修正为 `1.0` 真贪婪后 `lora_sft` = 68.40%、`forward_kd` = 69.20%、`reverse_kd` = 69.60%、**`simpo_v3` = 77.80%**，选型排序完全一致。

- **母版合并**：`training/merge_lora.py` 在 **FP32** 中合并 `simpo_v3` LoRA 并存为 BF16（`mother_05b_best_merged`, `999.5 MB`），16/16 Dev 贪婪输出与未合并 LoRA **100.0% 一致**。

---

## 6. Step 4｜量化恢复、关键排障、`.om` 编译与 Locked Test 终评

### 6.1 关键工程排障记录

1. **`llama.cpp` 构建**（commit `9c6a37dab2ee86d34a054ec69a984fc26c108d56`）：本机 `schannel` TLS 握手失败改用 `git -c http.sslBackend=openssl` 克隆上传；远端以 CUDA `13.0` `sm_89` 编出 `llama-quantize / llama-imatrix / llama-server / llama-completion`；因缺 `poetry.core.masonry.api`，经 venv `site-packages/llama_cpp_gguf.pth` 挂载同源 `gguf-py`。
2. **重大发现 — `generation_config.json` 隐藏 `repetition_penalty=1.1`**：`05b_best_f16`（`77.80%`）与 PyTorch BF16（`79.80%`）出现 `2.00 pp` 偏差且 `/tokenize` 3/3 精确一致。逐项排查确认 `Qwen2.5-0.5B/1.5B-Instruct/generation_config.json` 默认含 `"repetition_penalty": 1.1`（`7B` 为 `1.05`），`transformers` 在 `do_sample=False` 时仍对系统提示中出现过的 JSON 符号（如 `{"`）施加 `logit / 1.1` 惩罚（例：`dev_id_0001` 首 token `{"` 由 `28.24` 压至 `25.67 < 26.03 '['`）。补丁 `eval/run_locked_test.py` 与 `training/eval_student_zero_shot.py` 显式锁定 `repetition_penalty=1.0` 后，PyTorch BF16 与 `llama.cpp` FP16 GGUF 在 Dev（`77.80% vs 77.80%`）与 Locked Test（`72.12% vs 72.12%`）均达成 **`0.00 pp` 零误差对齐**。
3. **`Q4_0` block-32 伪量化网格校验**：`fake_quant_q4_0.py` 与 `llama-quantize` 导出的 `05b_best_q4_0.gguf`（精确识别全部 **168 个 `Q4_0` 线性层**，`token_embd.weight` 保留 `Q8_0`）逐元素比对 3 层 952 万参数：**`exact_match_rate = 1.0`，`max_abs_diff = 0.0`**。
4. **`QAT` 全参恢复学习率诊断（Dev-only）**：首轮 `lr=1e-5 / 200 步` 使 `matched_fp16_ctrl` 掉 `8.40 pp`（`77.80% → 69.40%`，`Clarify F1 → 0%`），`qat_q4_0` 掉至 `68.40%`；降为温和恢复 **`lr=1.5e-6 / 100 步 / warmup=0.1`** 后，`Q4_0-QAT → Q4_0` 回升至 **74.80%**（高于 `Q4_0 RTN` **73.80%** 与 `matched FP16 → Q4_0` **74.20%**）。
5. **结构级 GBNF Dev 准入（未通过，如实未启用）**：无领域枚举、兼容 OOD 的 `quantization/nlu_schema.gbnf` 使 `Best Q4` 与 `公共 Q4_K_M` Dev EM 均 `+0.20 pp`（`78.00% / 76.00%`），但两者均残留 **`PF = 2`**（`dev_multi_0002`、`dev_multi_0041` 重复 JSON 键 `recommended_dishes` / `hotel_facility`）。因上下文无关文法无法表达对象键唯一性约束，严格按 `PF == 0` 准入线标为**未启用**。
6. **Ascend 310B4 交叉编译**：x86 CANN `7.0.RC1`（隔离 Python 3.9 + `runtime/lib64/stub/x86_64`）以 `--soc_version=Ascend310B4 --precision_mode=force_fp16` 一次成功编译 `minirbt_h256_fp16.om`（**20.2 MiB**）。*注：AMCT INT8 `.om` 暂未编译，待 Step 5 确认是否作为 P0 补验。*

### 6.2 Locked Test（`n=800`）终评总表（唯一一次运行）

**表 1｜后训练与白盒蒸馏消融表（PyTorch BF16+SDPA，`repetition_penalty=1.0`）**

| 模型 / 方法 | 全集 EM | ID Intent Acc | ID Slot F1 | ID EM | 多意图/短多轮 EM | 合成 ASR EM (较 ID) | OOD EM | Reject F1 | Clarify F1 | JSON 合法率 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen2.5-7B` Teacher (LoRA) | 79.00% (632) | 84.00% | 93.90% | 84.00% | 90.00% | 76.00% (-8.00 pp) | 38.75% | 90.91% | 87.10% | 100.00% |
| `MiniRBT-H256` 30ep（支持子集 `n=143`） | N/A | 93.26% | 95.74% | 88.76% | N/A | 17.14% | N/A | N/A | N/A | 82.52% |
| `Qwen2.5-0.5B` 未微调 (`fewshot5`) | 1.88% (15) | 10.00% | 11.50% | 4.33% | 0.00% | 1.00% (-3.33 pp) | 0.00% | 0.00% | 0.00% | 83.12% |
| `Qwen2.5-1.5B` 未微调 (`fewshot5`) | 11.00% (88) | 29.67% | 26.57% | 14.00% | 4.67% | 6.00% (-8.00 pp) | 0.00% | 81.97% | 10.81% | 96.88% |
| `0.5B` LoRA SFT [Best SFT] | 64.75% (518) | 74.33% | 89.43% | 73.67% | 84.00% | 68.00% (-5.67 pp) | 0.00% | 81.48% | 10.53% | 100.00% |
| `0.5B` Full SFT | 64.75% (518) | 74.67% | 89.51% | 74.00% | 84.67% | 67.50% (-6.50 pp) | 1.25% | 88.00% | 0.00% | 99.75% |
| `0.5B` Forward-KL KD | 65.50% (524) | 76.00% | 89.26% | 75.33% | 85.33% | 66.50% (-8.83 pp) | 3.75% | 83.54% | 5.56% | 100.00% |
| `0.5B` Reverse-KL KD [Best KD] | 64.75% (518) | 75.00% | 88.86% | 73.33% | 84.67% | 67.00% (-6.33 pp) | 2.50% | 76.92% | 0.00% | 99.88% |
| **`0.5B` Best KD + SimPO (`v3`)** | **72.12% (577)** | **98.33%** | **97.34%** | **94.33%** | 46.00% | **88.50% (-5.83 pp)** | 0.00% | 75.86% | **75.32%** | 99.75% |

**表 2｜低比特量化掉点与恢复对比表（`llama.cpp` GGUF，`commit 9c6a37da`）**

| 量化 / 恢复方案 | 体积 (MB) | 全集 EM | ID EM | ID Slot F1 | 合成 ASR EM | OOD EM | Reject F1 | Clarify F1 | JSON 合法率 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0.5B` Best FP16 | 948.1 | 72.12% (577) | 94.33% | 97.34% | 89.00% | 0.00% | 77.19% | 75.32% | 99.75% |
| `0.5B` 同步数 FP16 对照（100 步） | 948.1 | 68.75% (550) | 76.67% | 90.16% | 69.50% | 10.00% | 75.00% | 70.42% | 99.75% |
| `0.5B` 同步数 FP16 → Q4_0 | 335.9 | 67.62% (541) | 93.67% | 97.13% | 83.50% | 0.00% | 44.44% | 38.60% | 99.88% |
| `0.5B` Q8_0 | 506.5 | 71.75% (574) | 94.33% | 97.23% | 88.50% | 0.00% | 71.43% | 73.42% | 99.75% |
| `0.5B` Q4_0 (RTN) | 335.9 | 67.62% (541) | 93.00% | 96.77% | 84.00% | 0.00% | 44.44% | 44.07% | 99.75% |
| `0.5B` Q4_0-QAT → Q4_0 | 335.9 | 67.75% (542) | 93.33% | 97.01% | 85.00% | 0.00% | 44.44% | 39.29% | 99.88% |
| `0.5B` Q4_K_M（双板公共基线） | 379.4 | 71.38% (571) | 93.33% | 96.50% | 88.50% | 0.00% | 86.08% | 67.86% | 99.75% |
| **`0.5B` Q4_K_M + `imatrix`** | **379.4** | **72.38% (579)** | 93.33% | 96.01% | **89.50%** | 0.00% | **87.88%** | 68.75% | 99.62% |
| `1.5B` 未微调 `Q4_K_M` | 940.4 | 5.88% (47) | 8.67% | 16.93% | 2.50% | 0.00% | 44.44% | 20.51% | 96.25% |
| GBNF（Best Q4 / 公共 Q4_K_M） | — | 未启用 | — | — | — | — | — | — | Dev 均因重复键 `PF=2` 未过准入 |

**四组预注册确认性配对检验（GBNF OFF，Holm-Bonferroni α=0.05，10k 组 Bootstrap，seed=`20261224`）**

| 对比组 | EM 差值 (pp) | 95% CI (pp) | 胜/负 (`b/c`) | 原始 McNemar `p` | Holm 校正 `p` | 正向显著 |
| :--- | ---: | :---: | :---: | ---: | ---: | :---: |
| `best_kd_vs_best_sft` | `+0.00` | `[-1.00, +1.00]` | 9 / 9 | `1` | `1` | 否 |
| **`kd_simpo_vs_best_kd`** | **`+7.37`** | **`[+3.62, +11.12]`** | **149 / 90** | **`0.000163781`** | **`0.000655123`** | **是** |
| `q4_0_qat_vs_q4_0_ptq` | `+0.12` | `[-0.50, +0.75]` | 4 / 3 | `1` | `1` | 否 |
| `q4_k_m_imatrix_vs_q4_k_m` | `+1.00` | `[-0.62, +2.62]` | 26 / 18 | `0.291215` | `0.873646` | 否 |

**客观结论与权衡**：
- **核心收益**：SimPO 是唯一通过 Holm 校正的显著正向提升（`+7.37 pp`），以 **1/14 参数量**达到 7B 教师 **91.3%** 的全集 EM；`0.5B Q4_K_M`（379 MB）较 FP16（948 MB，2.5× 压缩）仅掉 `-0.74 pp`，加 `imatrix` 后达 **72.38%**（几乎零掉点且保护 `Reject F1` 至 **87.88%**）。
- **负结果与根因**：① `reverse_kd vs lora_sft` 在更难的 Locked Test OOD 上差距消失（全集 `+0.00 pp`）；② `SimPO v3` 出现明显“单意图/边界强对齐 vs 多意图（`84.67% → 46.00%`）/ OOD（`0.00%`）回落”权衡（错例挖掘阶段受默认 `repetition_penalty=1.1` 影响，导致 `reverse_kd` 偏多生成 `[...]` 而被 SimPO 抑制）；③ `Q4_0-QAT` 因温和 `lr` 恢复幅度有限（`+0.12 pp`, `p=1`），性价比远逊于免训练 `Q4_K_M + imatrix`。**按纪律不重跑 Locked Test。**

---

## 7. 安全事件、运维复盘与本机备份校验

### 7.1 安全与运维事件

1. **12-24 公网 SSH 密码暴破与内存盘挖矿应急处置**：UTC `11:27:40` 外部攻击者经云端公网映射暴力破解 `root` 密码后，在内存盘植入挖矿与隧道进程。已备份取证并终止全部进程、清空残留、核验教师权重/数据/20 个 KD 分片 SHA-256 零篡改；实施 SSH 加固（禁用密码与键盘交互登录、限制 `MaxAuthTries=3`、轮换强随机密码、事后移除临时公钥）。*建议后续重启云端前直接重置/重建实例并轮换凭据。*
2. **12-25 凌晨漏设定时唤醒导致空转**：`03:25` 启动 Locked Test（实际于 `03:58` 完成）后未调用定时唤醒，实例空转至早间用户手动关机。早间改用无卡模式开机完成回传校验并立即关机。

### 7.2 18/18 部署与报告产物校验清单（`artifacts/step4/backup_sha256_verified.json`）

| 产物文件 | 大小 (Bytes) | SHA-256（前 16 位） | 状态 |
| :--- | ---: | :--- | :---: |
| `05b_best_f16.gguf` | 994,156,544 | `91a342dc6a80c32d` | OK |
| `05b_best_q8_0.gguf` | 531,073,504 | `564726d0f94f01dc` | OK |
| `05b_best_q4_k_m.gguf` | 397,813,216 | `df1b02f8a41ebc07` | OK |
| `05b_best_q4_k_m_imatrix.gguf` | 397,813,408 | `4e9ae83b01e1b5d8` | OK |
| `05b_best_q4_0.gguf` | 352,160,224 | `5224f652c5c2adea` | OK |
| `05b_qat_q4_0_to_q4_0.gguf` | 352,160,192 | `b177880e7af111c4` | OK |
| `15b_base_q4_k_m.gguf` | 986,055,328 | `a3502255c6595f7d` | OK |
| `imatrix.dat` | 2,039,040 | `ab4999d0c3fd95c9` | OK |
| `minirbt_h256.onnx` | 41,334,935 | `4e4c5070f64c8ece` | OK |
| `minirbt_h256_static192.onnx` | 41,281,532 | `02d1411d1899966e` | OK |
| `minirbt_h256_fp16.om` | 21,158,995 | `16f244bcd52b3619` | OK |
| `atc_fp16.log` | 98 | `7cfe74d029151a43` | OK |
| `frozen_runs.json` | 13,235 | `db5da45851837ec4` | OK |
| `minirbt_h256_e30_artifacts.tar.gz` | 114,604,757 | `6bda939492026ec0` | OK |
| `simpo_artifacts.tar.gz` | 35,272,736 | `421181f79a51289e` | OK |
| `step4_dev_quant.tar.gz` | 1,238,998 | `97b8962b9e7758f2` | OK |
| `step4_locked_test.tar.gz` | 1,661,227 | `2305d400f82401ad` | OK |
| `step4_cloud_logs.tar.gz` | 29,665 | `92958d3f50016717` | OK |

- **关机确认**：18/18 校验通过后执行 `/usr/bin/shutdown`（exit `0`），20 秒后探测 SSH 返回 `Connection closed`（exit `255`）。

---

## 8. 质量检查、公开仓库状态与下一步

- **本机复验**：`pytest` **111 passed, 5 skipped**（无 CUDA 跳过 PyTorch 测试）；`ruff check .` 全过；`ruff format --check`（54 文件）全过；`uv lock --check` 与 `python -m data_pipeline.validate_dataset` 全过；离线重跑 `eval.compare_runs` 与 `eval.summarize_step4_tables` **比特级 100% 复现**。
- **公开仓库**：`Jcc-plus/EdgeNLU-KD` 已创建并推送，仅包含代码、配置、冻结清单、统计摘要与脱敏文档，排除 `artifacts/`、模型、数据与原始日志。
- **Step 5（昇腾 310B4 收口，TW-T609 暂停）**：已完成 `MiniRBT-H256` NPU `.om` 三轮正式压测（[21 号报告](21_ascend_step5_validation.md)）、**24 层 `Qwen2.5-0.5B` 原生 NPU `.om` 全链路/Phase C 100-req/Dev-500 全量对齐**（[23 号报告](23_ascend_qwen25_05b_om_deployment.md)），以及 ARM CPU 烟雾与三组短探针归档。ARM CPU 长压测由用户决定不再执行，Jetson/TW-T609 暂停（无正式数据）。
- **Step 6（最终交付）**：已基于 `results/step4_table1_table2_summary.json` 与 `results/step5_ascend_summary.json` 生成三张核心结果图、填齐表 1–4 并更新 README 与 [24 号汇总报告](24_step6_final_summary.md)。

---

## 9. Step 5 后续｜Qwen2.5-0.5B 两层昇腾原型与 KV Decode 验证

> 说明：本节“原型内部第 4–8 步”沿用 Qwen 原型排障过程编号，仅用于该原型，不与项目外层 Step 5/6 混用。

### 9.1 原型导出与静态 S64 异常现象

- 从 `artifacts/step4/deploy/05b_best_f16.gguf` 导出 Qwen2.5-0.5B 两层原型：hidden `896`、14 heads、2 KV heads、head_dim `64`、vocab `151936`、`max_kv_len=1024`，输出 `logits + new_k + new_v`。
- 初始导出 `qwen25_05b_l2_static_s1.onnx`（331,940,174 B）、`qwen25_05b_l2_static_s64.onnx`（331,940,175 B，SHA-256 `fee8bfad...65f72`）与动态 `qwen25_05b_l2_dyn_s.onnx`（331,940,188 B），并生成固定参考输入 `ref_s1.npz` / `ref_s64.npz`。原始 S64 ONNX 通过 ONNX Checker，ORT 参考 argmax `58292`。
- 同参数 ATC 编译（`Ascend310B4`、`ND`、`allow_fp32_to_fp16`）后，S1 OM 正常：argmax `141943/141943`、logits max abs `0.015625`、execute `23.266 ms`。S64 OM 异常：argmax `92163` vs 参考 `58292`，logits max abs `2.232421875`、`new_k` max `2.25`、`new_v` max `0.462890625`；动态档位 S64 同步复现 `92163`，S1 正常；输入回读 0 失配。

### 9.2 跨行错位定位

| 实验 | 关键结果 | 结论 |
| :--- | :--- | :--- |
| 原始输出分析 | Layer 0 V 去 bias 后每 token/head 可由标量 α 精确拟合（残差 ≤`8.8e-5`），α 范围 `0.7213–1.4380`；S1 无异常；排除 head/通道/整体缩放/H2D | 误差始于 Layer 0 attention RMSNorm 的逐行标量 |
| 13 组单 token 扰动 | 异常块 `8–15`、`25–32`、`42–49`、`57–62` 内改第 `t+1` 行会改变第 `t` 行 V，实测 α 与 `RMS(token_t)/RMS(token_{t+1})` 相对误差 ≤`0.015%`；非相邻行无影响；边界行 `16/33/50/63` 不随下一行变化但自身异常 | 因果性证实 RMSNorm 分母跨行错位 |
| 独立 RMSNorm Probe A/B/C | 完整 RMSNorm / 分母 / 广播 Div 全部正常（max abs `3.05e-5` / `1.86e-9` / `1.53e-5`） | 独立算子不必然出错，问题依赖主图编译上下文 |
| 主图 ACL Dump | Embedding、TransData、Cast 与 ORT 逐位一致；最早异常为 fused `Square+ReduceMean`（kernel `te_fused_op_square_reduce_mean_d_82221dd9...`）：`30` 行正常、`30` 行精确等于下一行、`4` 行边界不匹配；后续 Add+Sqrt/Div/Mul/Cast/V 均忠实执行自身输入 | 锁定到主图 fused `Square+ReduceMean` 的 `FRACTAL_NZ` 输入归约路径；两层模型五处 RMSNorm 均值均使用该 kernel |

### 9.3 原型内部第 6 步：MatMul-mean 等价改写与修复验证

- 仅将 5 处 RMSNorm 的 `ReduceMean(axes=[-1], keepdims=1)` 替换为共享 FP32 `(896,1)` 常量 MatMul（`1/896`）；新 ONNX `qwen25_05b_l2_static_s64_matmulmean.onnx`（331,943,737 B，SHA-256 `2aa4b9d7...bfb6eaf`）156 节点仅 5 处变化，ORT 与原始 ONNX logits 最大差 `0.0078125`、argmax 均为 `58292`。
- 同参数 ATC 约 6 分 40 秒编译成功，产出 `qwen25_05b_l2_static_s64_matmulmean.om`（604,907,842 B，SHA-256 `b739c608...bd6ff7a7`）；编译图 193 节点，`82221dd9` 与 fused `Square+ReduceMean` 均由 `15/5` 次降至 `0`，五处均值变为 `BatchMatMulV2`。
- 编译器实际在均值路径插入 FP32→FP16 Cast，并使用 FP16 权重与 epsilon bias（约 `0.42%` 平方值下溢、`17.67%` subnormal，均方相对误差约 `0.023%–0.039%`）；该方案是模型级等价规避，不是纯 FP32 修复，也不代表已定位 CANN 内部根因。

| 验证项 | 原始 S64 OM | MatMul-mean 修复版 |
| :--- | ---: | ---: |
| 板端 argmax（参考 `58292`） | `92163` | **`58292`** |
| logits 对 ORT max abs / mean abs / cosine | `2.2324` / `0.3825` / `0.99019` | `0.066406` / `0.010092` / `0.9999934` |
| Layer 0 V 逐行 α 最大偏差 | `0.438110` | **`2.968e-4`** |
| 五处 RMSNorm 定向 Dump（25 节点） | 跨行错配 | **五处均 64/64 本行匹配，无下一行读取** |
| 13 组扰动当前行 L0 V 变化 | 最大 `0.03864` | **全部 `0.0` 且逐位相等** |
| execute P50（同轮对照） | `28.308 ms` | **`27.690 ms`（-2.18%）** |

### 9.4 原型内部第 7 步：真实连续 KV Decode 三链路与负对照

- 复用修复版 S64 OM 与原始 S1 OM，串行加载/释放（避免 4 GB 统一内存下双 OM 常驻）；执行 Prefill + 3 步真实贪婪 Decode + 零 KV 负对照，重复 3 个周期。
- 三条对照链路：A（S64 ONNX + S1 ONNX）、B（S64 NPU + S1 ONNX）、C（S64 NPU + S1 NPU）。

| 阶段 | 输入位置 | A/B/C 输出 Token |
| :--- | ---: | ---: |
| Prefill | 0–63 | `58292` |
| Decode 1 | 64 | `144709` |
| Decode 2 | 65 | `119436` |
| Decode 3 | 66 | `87531` |
| 零 KV 负对照 | 64 | `127112` |

- C vs A logits max abs ≤`0.1015625`、mean abs ≤`0.017112`、cosine ≥`0.9999702`；三次重复全部一致。
- KV Cache 写入/保留审计 12/12 通过；最终有效长度 `67`，历史有效区逐位不变、写入区与新 K/V 逐位相等、未用区保持 0；15/15 步 H2D/D2H 回读 0 失配，无 NaN/Inf。
- 零 KV 负对照证明历史 KV 生效：板端 logits 最大绝对差 `14.73828125`（ORT 对照 `14.8046875`）。
- 板端峰值 RSS `1523.26 MB`，最低可用 DDR `1056.68 MB`，Swap 最高 `174.32 MB`（无 OOM），NPU 健康全程正常；双 OM 串行切换均值约 `7.65 s/周期`，与纯推理 execute 约 `0.10–0.16 s/周期` 明确分开，不作为正式性能数据。

### 9.5 单 OM 动态档位回归与 Step 8 输入准备

- **Step 8 输入清单（未执行）**：`step8_inputs_v1/` 从 `stress_prompts_ascend.json` 取 100 条请求，token 长度 `566–767`（均值 `645.84`），计划 3 轮 `41,580` 次模型调用；本轮未开展长序列压测。
- **动态单 OM**：`qwen25_05b_l2_dyn_s_matmulmean.onnx`（331,943,750 B，`rmsnorm_mean_op=matmul`）经 `--dynamic_dims="1,1,1,1,1025;64,64,64,64,1088"` 一次编译成功，产出 `qwen25_05b_l2_dyn_s_matmulmean.om`（605,657,617 B，SHA-256 `07deb58d...`）。编译图 432 节点、两个动态批次分支，无 `82221dd9`/fused `Square+ReduceMean`，两个分支各保留 5 处 RMSNorm MatMul-mean（共 10 处 `BatchMatMulV2`）。
- **Test A 单步 smoke**：S1 argmax `141943`、logits max abs `0.016113`，execute `23.285 ms`；S64 argmax `58292`、logits max abs `0.066406`，execute `26.879 ms`；输入回读与有限性检查通过。smoke JSON 中 S1 `new_k/new_v` 的 `size_matches=false` 为脚本误将 ACL 最大档位容量 `32768 B` 与实际 `512 B` 比较，数据和 shape 正确，板端 KV 脚本已改用 `capacity_fits`。
- **Test B 单 OM 连续 KV Decode**：单 OM 加载 1 次（`3315.259 ms`）、卸载 1 次（`358.41 ms`），3 个周期均输出 `[58292, 144709, 119436, 87531]`，负对照均为 `127112`，三轮阶段输出与最终 KV Cache 逐位一致；相对 ORT 链路 A logits max abs `0.0547–0.0977`、cosine `0.999972–0.999995`；负对照板端 logits 最大差 `14.771484375`（ORT `14.8046875`）；KV 审计、回读、有限性全部通过。
- **资源与耗时**：加载后可用 DDR `1243.19 MB`，卸载后 `1815.77 MB`；峰值 RSS `1540.23 MB`，VmSwap 为 0，NPU 健康 `OK`；execute Prefill `26.9–27.1 ms`、Decode `23.4–23.7 ms`；`cycle_wall_ms` 约 `3.4–3.7 s` 含多次 `npu-smi` 采样，不作纯推理耗时。
- **边界与待办**：动态档位仅覆盖 `S=1` 与 `S=64` 两档，非任意序列长度；`dyn_s_matmulmean/` 目前仅有原始产物和 `verify_local.py`，尚无正式报告与汇总分析目录。

### 9.6 昇腾社区工单材料与归档

- 标题：`CANN 7.0.RC1 310B4 ATC RMSNorm融合节点疑似跨行精度异常`（42 字符）；建议问题类型 `产品与技术问题 / CANN / 模型开发`；已整理五段式表单草稿，尚未正式提交。
- 附件包 `artifacts/step5/qwen_om_poc/ascend310b4_rmsnorm_ticket_attachment.zip`（385,111 B，34 文件）：包含 Step 6/7 报告、原始/修复版编译图 JSON 与统计、RMSNorm Dump/扰动/精度表、ATC 日志、KV Decode 三链路/负对照/审计/内存/耗时表与 README；不包含约 332 MB ONNX、约 605 MB OM 与原始 Dump 二进制，README 列明大小与 SHA-256；已脱敏并扫描无本机绝对路径、用户名、内网 IP。
- 产物索引：Step 6 报告在 `artifacts/step5/qwen_om_poc/matmulmean_fix/step6_matmulmean_fix_report.md`，Step 7 报告在 `.../kv_decode_validation/step7_kv_decode_validation_report.md`，动态验证在 `.../dyn_s_matmulmean/`。

## 关联文档

- [Step 3 P0 Dev 报告](15_step3_p0_dev_results.md) ｜ [Step 3B SimPO 与母版选型](16_step3_simpo_and_mother_selection.md) ｜ [Step 4 量化与终评报告](17_step4_quantization_and_locked_test_results.md) ｜ [完整执行日志](10_execution_log.md)
