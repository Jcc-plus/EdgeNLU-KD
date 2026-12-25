# 14｜Step 2 训练前就绪报告（除正式训练外已全部完成）

核验时间：2026-12-24 17:40（UTC+08:00）

## 1. 结论

Step 2 中**除实际启动训练（MiniRBT 正式 5 轮训练、7B 教师 BF16 LoRA 正式训练）及其后续依赖步骤（教师 Dev 准入、Top-64 正式提取）外，所有前置工程、依赖安装、对齐审计、脚本实现、单元测试与烟雾验证均已完成并校验通过。**

远端 AutoDL RTX 4090 当前空闲（`0%`、`0 MiB`、`12.57 W`），无残留训练或烟雾进程；数据盘 `/root/rivermind-data` 已用 21 GB / 49 GB，剩余 **28 GB**（43%）。

## 2. 本轮新增与升级的模块

| 模块 | 作用 | 验证状态 |
| :--- | :--- | :--- |
| [`training/encoding.py`](../training/encoding.py) | 统一 `teacher_sft_zero_shot_v1` 编码与前缀 `-100` mask（供教师训练、准入评测、LogProb 提取与 Step 3 学生训练复用） | 本地 + 远端 `pytest` 通过 |
| [`training/check_tokenizer_alignment.py`](../training/check_tokenizer_alignment.py) | 核对 7B / 0.5B / 1.5B 的词表、特殊符号、聊天模板、7 类样本编码与权重输出维度 | 远端实测完成，见第 3 节 |
| [`training/train_minirbt.py`](../training/train_minirbt.py) | 增加每轮原子 `last_checkpoint.pt`、`--resume-from` 断点续训、`--limit`、GPU 峰值显存记录，修复报告字段类型 | 远端 CUDA 2 轮断点续训 + `eval_nlu` 烟雾通过 |
| [`training/export_minirbt_onnx.py`](../training/export_minirbt_onnx.py) | 导出 ONNX（`dynamo=False`，opset 14，动态 batch/seq 或可选静态长度），`onnx.checker` + `onnxruntime` CPU 数值校验并保存 I/O 样例 | 远端未训练烟雾导出通过，见第 4 节 |
| [`training/train_teacher_lora.py`](../training/train_teacher_lora.py) | 改为复用 `training.encoding`，记录 `effective_max_steps` / `optim` / `limit` | 远端最长样本 `bs=1` / `bs=2` 1 步显存探测通过 |
| [`training/eval_teacher_admission.py`](../training/eval_teacher_admission.py) | 加载 LoRA adapter 执行 Dev 500 贪心生成，调用 `eval.eval_nlu` 与 `eval.compare_runs` 判定 3 项冻结准入门槛（ID EM +5 pp、全 Dev EM 更高、McNemar `p < 0.05`），支持 `--resume` 与 `--evaluate-only` | 本地 + 远端单元测试覆盖通过/失败双分支 |
| [`training/extract_logits.py`](../training/extract_logits.py) | 严格仅 Train 提取 Top-64 `int32` + `float16` + FP32 Tail（硬闸门要求 `admission_report.json` 中 `admitted: true`；支持 `--valid-vocab-size` 切掉未用 padding 行），分片 `.npz` 原子落盘、`--resume`、`--verify-only` 与乱序重编码对齐抽查 | 远端 8 条双分片烟雾通过，见第 4 节 |
| [`tests/test_step2_pipeline.py`](../tests/test_step2_pipeline.py) | 覆盖前缀 mask、历史裁剪、准入闸门、三项门槛、padding 行拦截、`K+1` 桶级 KL 对全词表 FP32 KL 与分片校验往返 | 远端 4/4 passed |
| [`scripts/run_step2_training.sh`](../scripts/run_step2_training.sh) | 一键触发 `minirbt` / `teacher` / `admit` / `extract` | `bash -n` 通过 |
| [`scripts/verify_step2_smoke.sh`](../scripts/verify_step2_smoke.sh) | 可复现的非训练烟雾验证脚本 | 远端全链路退出码 0 |

## 3. 关键发现：Qwen2.5-7B 与 0.5B 词表维度差异（已规避）

报告产物：[`artifacts/step2/step2_tokenizer_alignment.json`](../artifacts/step2/step2_tokenizer_alignment.json)。

- **完全一致的部分**：7B、0.5B、1.5B 三者的 `tokenizer_len` 均为 `151,665`（`vocab_size=151,643` + 22 个特殊/新增符号），`get_vocab()` 映射 **0 个差异**，特殊符号（`<|endoftext|>=151643`、`<|im_start|>=151644`、`<|im_end|>=151645`）完全一致，`chat_template` SHA-256（`cd8e9439...27f`）完全一致，7 类探测样本（`single_crosswoz`、`multi_action`、`with_history`、`synthetic_device`、`reject`、`clarify`、`dev_ood`）的 token ID 序列 **100% 一致**；目标结尾均为 `[..., <|im_end|>(151645), \n(198)]`。
- **唯一差异**：`Qwen2.5-7B-Instruct` 的 `embed_tokens` / `lm_head` 为 `[152064, 3584]`（`tie_word_embeddings=false`），而 `0.5B` 与 `1.5B` 均为 `151,936`。多出的 **128 行（ID `151936..152063`）全部位于 `tokenizer_len=151665` 之外**，属于对齐用的未用 padding 行。
- **工程处理**：在 `extract_logits.py` 中增加 `--valid-vocab-size 151936`（已写入 `run_step2_training.sh`），在 `log_softmax`、`topk` 和 `tail_logp` **之前**截掉 `[151936, 152064)`，防止未用行进入 `topk_ids`（否则 Step 3 `gather` 会越界崩溃）或污染 Tail 概率质量。同时保留报告字段 `raw_output_dim_exact_match: false` 如实记录。

## 4. 环境补齐、长度分布与烟雾结果

### 4.1 远端依赖补齐

已向 `/root/rivermind-data/venvs/edge_nlu` 安装并写入 [`training/requirements-step2.lock.txt`](../training/requirements-step2.lock.txt)（未改动 `torch==2.12.1+cu130` 与 `triton==3.7.1`）：

- `scipy==1.18.1`（`eval.compare_runs` / 准入检验必需，此前缺失）
- `onnx==1.24.0`
- `onnxruntime==1.32.0`
- `ml_dtypes==0.7.0`
- `flatbuffers==26.12.11`

`pip check` 结果：`No broken requirements found.`

旧的无效/中断目录已重命名保留审计证据：`teacher_lora_e1_b2_ga8_v1_invalid_1step`、`dev_minirbt_h256_v1_interrupted`。

### 4.2 烟雾验证指标

- **本地检查**：`ruff check` 0 错误、`ruff format --check` 29 files already formatted、`pytest` **103 passed, 2 skipped**（2 项跳过因本机无 `torch`）。
- **远端 `pytest`（带 `torch`）**：`test_minirbt_data.py` + `test_step2_pipeline.py` + `test_prompting.py` + `test_compare_runs.py` **18 passed**；补充 padding 拦截测试后 `test_step2_pipeline.py` **4 passed**。
- **MiniRBT CUDA 断点续训烟雾**：32 条样本第 1 轮 GPU 耗时 **1.40 s**，从 `last_checkpoint.pt` 续训第 2 轮耗时 **1.32 s**，`eval.eval_nlu` 衔接正常。
- **MiniRBT ONNX 烟雾**（[`smoke_minirbt_onnx_report.json`](../artifacts/step2/smoke_minirbt_onnx_report.json)，opset 14，动态 batch/seq，41,334,935 B ≈ 39.4 MB）：`onnx.checker` 通过；16 条真实 Dev 样本对比 PyTorch FP32：`intent_max_abs_diff=1.46e-6`、`slot_max_abs_diff=2.56e-6`、两者 `argmax_match_rate=1.0`。
- **Top-64 + Tail 离线提取烟雾**（[`smoke_logits_top64_manifest.json`](../artifacts/step2/smoke_logits_top64_manifest.json)，基座 7B、8 条、2 分片、`valid_vocab_size=151936`）：
  - `verified: true`，无 NaN/Inf，乱序重编码抽查 4/4 一致；
  - 质量守恒误差：`max_mass_error=3.07e-4`、`mean_mass_error=2.59e-5`；
  - `mean_topk_mass=91.05%`（未微调基座下限 `32.22%`）；
  - 8 条样本（均值 18.38 tokens/条）占 `62,292 B`、耗时 `1.45 s`；按全量 10,000 条真实均值 `34.34` tokens/条折算，缓存体积约 **135–150 MB**。

### 4.3 训练集 10,000 条真实长度与 7B 最长样本显存探测

在 `teacher_sft_zero_shot_v1`、`max_length=1024` 下 **10,000 条 0 跳过**：

- `MAX_LEN=907`、`P99=792`、`P95=755`、`MEDIAN=679`、`MIN=567`、`MEAN_TOTAL=674.12`、`MEAN_TARGET=34.34`。

使用全集最长 4 条样本（871–907 tokens）各跑 1 步（`adamw_torch_fused` + 梯度检查点 + SDPA）：

| Batch 配置 | 峰值分配显存 | 峰值保留显存 | 距 24,564 MiB 余量 | 建议 |
| :--- | ---: | ---: | ---: | :--- |
| `bs=1, grad_accum=4` | 16.30 GiB | 18.31 GiB | ~5.7 GiB | **默认安全配置**（脚本默认 `TEACHER_BS=1 TEACHER_GA=16`） |
| `bs=2, grad_accum=2` | 18.04 GiB | 21.88 GiB | ~2.1 GiB | 仅作提速可选；历史首跑曾飙至 23.01 GiB，长训有 OOM 风险 |

> 历史注：本轮烟雾过程中仍出现一次 SSH `Connection reset`，后台脚本（PPID=1）未受影响完整跑完，验证了正式长训必须走 `nohup` 脱机运行。

## 5. 待用户启动的正式训练与后续命令

在远端 `/root/rivermind-data/EdgeNLU-KD` 按顺序执行即可（**此时仅差训练本身**）：

```bash
# 1. MiniRBT-H256 GPU 训练（5 轮，预计 < 1 分钟）+ eval_nlu + 正式 ONNX 导出
bash scripts/run_step2_training.sh minirbt

# 2. Qwen2.5-7B-Instruct 教师 BF16 LoRA 后台脱机训练（默认 bs=1, ga=16, 1 epoch）
#    若追求速度可自行覆写：TEACHER_BS=2 TEACHER_GA=8 bash scripts/run_step2_training.sh teacher
bash scripts/run_step2_training.sh teacher

# 3. 训练完成后，Dev 500 准入评估（对照 0.5B 少样本基线检查 3 项门槛）
bash scripts/run_step2_training.sh admit

# 4. 仅当 admission_report.json 中 "admitted": true 时放行，提取 Train Top-64 + Tail 缓存
bash scripts/run_step2_training.sh extract
```

## 6. 原始日志

- `artifacts/logs/2026-12-24/step2-prep-pytest-onnx.log`
- `artifacts/logs/2026-12-24/step2-prep-gpu-smoke.log`
- `artifacts/step2/step2_tokenizer_alignment.json`
- `artifacts/step2/smoke_minirbt_onnx_report.json`
- `artifacts/step2/smoke_logits_top64_manifest.json`
