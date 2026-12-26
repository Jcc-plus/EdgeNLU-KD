# 24｜Step 6：最终结果汇总报告（表 1–4、复现命令与局限性）

完成时间：2026-12-26（UTC+08:00）

> **口径与完整性说明**：所有精度数据来自 `results/step4_table1_table2_summary.json`（Locked Test `n=800` 唯一终评，离线比特级复现），所有端侧数据来自 `results/step5_ascend_summary.json`（`Atlas 200I A2 / Ascend310B4` 实测）。**严禁估算缺失项**：`TW-T600 / T609` 正式测试已按排期**暂停（未执行）**；昇腾 ARM CPU 长压测已停止，仅列出已归档的 `n=3–5` 短探针实测；`npu-smi` 功耗仅覆盖 NPU 设备轨，不等同于整板或墙插功耗。

---

## 1. 四张核心实验验收表（最终版）

### 表 1｜后训练与白盒蒸馏消融表（Locked Test `n=800`，PyTorch BF16+SDPA，`rep_pen=1.0`）

| 模型 / 方法 | 全集 EM | ID Intent Acc | ID Slot F1 | ID EM | 多意图/短多轮 EM | 合成 ASR EM (较 ID) | OOD EM | Reject F1 | Clarify F1 | JSON 合法率 | 备注 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `Qwen2.5-7B` Teacher (LoRA) | 79.00% (632) | 84.00% | 93.90% | 84.00% | 90.00% | 76.00% (-8.00 pp) | 38.75% | 90.91% | 87.10% | 100.00% | 教师参考值 |
| 判别式基线 (`MiniRBT-H256` 30ep) | N/A | 93.26% | 95.74% | 88.76% | N/A | 17.14% | N/A | N/A | N/A | 82.52% | 支持子集 `n=143` |
| `Qwen2.5-0.5B-Instruct` 未微调 | 1.88% (15) | 10.00% | 11.50% | 4.33% | 0.00% | 1.00% (-3.33 pp) | 0.00% | 0.00% | 0.00% | 83.12% | `fewshot5` 基线 |
| `Qwen2.5-1.5B-Instruct` 未微调 | 11.00% (88) | 29.67% | 26.57% | 14.00% | 4.67% | 6.00% (-8.00 pp) | 0.00% | 81.97% | 10.81% | 96.88% | 跨尺寸 `fewshot5` 基线 |
| `Qwen2.5-0.5B` LoRA SFT | 64.75% (518) | 74.33% | 89.43% | 73.67% | 84.00% | 68.00% (-5.67 pp) | 0.00% | 81.48% | 10.53% | 100.00% | Best SFT (Dev 选型) |
| `Qwen2.5-0.5B` Full SFT | 64.75% (518) | 74.67% | 89.51% | 74.00% | 84.67% | 67.50% (-6.50 pp) | 1.25% | 88.00% | 0.00% | 99.75% | 全参 SFT 对照 |
| `Qwen2.5-0.5B` Forward-KL KD | 65.50% (524) | 76.00% | 89.26% | 75.33% | 85.33% | 66.50% (-8.83 pp) | 3.75% | 83.54% | 5.56% | 100.00% | Top-64 + Tail |
| `Qwen2.5-0.5B` Reverse-KL KD | 64.75% (518) | 75.00% | 88.86% | 73.33% | 84.67% | 67.00% (-6.33 pp) | 2.50% | 76.92% | 0.00% | 99.88% | Best KD (Dev 选型) |
| **`Qwen2.5-0.5B` Best KD + SimPO (`v3`)** | **72.12% (577)** | **98.33%** | **97.34%** | **94.33%** | 46.00% | **88.50% (-5.83 pp)** | 0.00% | 75.86% | **75.32%** | 99.75% | 量化母版（Holm 显著） |

*预注册确认性检验（Holm α=0.05，10k group-bootstrap）*：`best_kd_vs_best_sft` `+0.00 pp`（`p=1`）；**`kd_simpo_vs_best_kd` `+7.37 pp`（`95% CI [+3.62, +11.12]`, `b/c=149/90`, Holm `p=0.000655`, 显著正向提升）**。

![后训练与白盒蒸馏消融对比](../results/figures/fig1_posttrain_ablation.png)

### 表 2｜低比特量化掉点与恢复对比表（Locked Test `n=800`，`llama.cpp` GGUF）

| 量化 / 恢复方案 | 体积 (MB) | 全集 EM | ID EM | ID Slot F1 | 合成 ASR EM | OOD EM | Reject F1 | Clarify F1 | JSON 合法率 | 备注 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `0.5B` Best FP16 | 948.1 | 72.12% (577) | 94.33% | 97.34% | 89.00% | 0.00% | 77.19% | 75.32% | 99.75% | 无损参考基准 |
| `0.5B` 同步数 FP16 对照 | 948.1 | 68.75% (550) | 76.67% | 90.16% | 69.50% | 10.00% | 75.00% | 70.42% | 99.75% | 100 步 `lr=1.5e-6` |
| `0.5B` 同步数 FP16 → Q4_0 | 335.9 | 67.62% (541) | 93.67% | 97.13% | 83.50% | 0.00% | 44.44% | 38.60% | 99.88% | 对照组导出 |
| `0.5B` Q8_0 | 506.5 | 71.75% (574) | 94.33% | 97.23% | 88.50% | 0.00% | 71.43% | 73.42% | 99.75% | 8-bit PTQ |
| `0.5B` Q4_0 (RTN) | 335.9 | 67.62% (541) | 93.00% | 96.77% | 84.00% | 0.00% | 44.44% | 44.07% | 99.75% | 朴素 INT4 基线 |
| `0.5B` Q4_0-QAT → Q4_0 | 335.9 | 67.75% (542) | 93.33% | 97.01% | 85.00% | 0.00% | 44.44% | 39.29% | 99.88% | block-32 比特级对齐 |
| `0.5B` Q4_K_M | 379.4 | 71.38% (571) | 93.33% | 96.50% | 88.50% | 0.00% | 86.08% | 67.86% | 99.75% | 公共量化基线 |
| **`0.5B` Q4_K_M + `imatrix`** | **379.4** | **72.38% (579)** | 93.33% | 96.01% | **89.50%** | 0.00% | **87.88%** | 68.75% | 99.62% | 2.5× 压缩近乎无损 |
| `1.5B` 未微调 `Q4_K_M` | 940.4 | 5.88% (47) | 8.67% | 16.93% | 2.50% | 0.00% | 44.44% | 20.51% | 96.25% | 跨尺寸对照 |
| GBNF（Best Q4 / 公共 Q4_K_M） | — | 未启用 | — | — | — | — | — | — | — | Dev 重复键 `PF=2` 未过准入 |

*预注册确认性检验*：`q4_0_qat_vs_q4_0_ptq` `+0.12 pp`（`4/3`, `p=1`）；`q4_k_m_imatrix_vs_q4_k_m` `+1.00 pp`（`26/18`, Holm `p=0.874`），均未达显著。

![低比特量化掉点与恢复对比](../results/figures/fig2_quantization_recovery.png)

### 表 3｜端侧真机性能、内存与功耗实测表（昇腾 310B4 收口；TW-T609 暂停）

| 平台与路线 | 模型 / 量化 / 后端 | 口径 | Prefix Cache | TTFT P50 / P95 (ms) | Decode (tok/s) | E2E P50 / P95 (ms) | 峰值 RSS / Swap (MB) | 平均功耗 (W) [轨] | 总 / 净能耗 (J/q) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 昇腾 310B4 `[P0]` (NPU) | `MiniRBT-H256` `.om` (FP16) | 3 轮正式 (`~3212/轮`) | — | N/A | N/A | **9.14 / 9.24** | `387.5 / 0` | `7.99` [NPU 轨] | **`0.075 / 0.011`** |
| **昇腾 310B4 `[P2 超额]` (NPU)** | **`0.5B` 24L `.om` (FP16, extemb+scaled_mm)** | 1 轮 100 req | 关 | 1744.0 / 1914.9 | 8.25 | 4010.8 / 5486.9 | `2268.5 / 180.1` | `8.55` [NPU 轨] | `36.39 / 7.21` |
| **昇腾 310B4 `[P2 超额]` (NPU)** | **`0.5B` 24L `.om` (FP16, extemb+scaled_mm)** | 1 轮 100 req | **开** | **329.5 / 491.7** | **8.26** | **2648.3 / 4200.1** | `2268.5 / 179.6` | **`8.49` [NPU 轨]** | **`24.64 / 4.73`** |
| 昇腾 310B4 (NPU, 全量 Dev) | `0.5B` 24L `.om` (FP16, 双槽 LCP) | 500 条 Dev | 开 | 328.6 / 496.8 | 8.29 | 2380.8 / 4156.5 | `2264.0 / 183.1` | `8.48` [NPU 轨] | N/A（评测模式） |
| 昇腾 310B4 `[P0]` (ARM CPU) | `0.5B Q4_K_M` (`llama.cpp` NEON) | 短探针 `n=3` | 关 | 39387.8 / 42385.7 | 7.22 | 41726.9 / 44621.0 | `638.1 / 0` | N/A（无 CPU 轨） | N/A |
| 昇腾 310B4 `[P0]` (ARM CPU) | `0.5B Q4_K_M` (`llama.cpp` NEON) | 短探针 `n=5` | 开 | 8691.7 / 9857.2 | 6.97 | 11252.6 / 13798.7 | `638.1 / 0` | N/A（无 CPU 轨） | N/A |
| 昇腾 310B4 `[P1]` (ARM CPU) | `1.5B Base Q4_K_M` (`few_shot5`) | 短探针 `n=3` | 开 | 12943.0 / 24916.8 | 2.97 | 27784.6 / 31207.3 | `1114.9 / 0` | N/A（无 CPU 轨） | N/A |
| TW-T600 / T609 32GB | TRT / `llama.cpp` CUDA 10.2 | — | — | 暂停（未执行） | — | — | — | 无 `VDD_*` 轨 | — |

> 注：24L NPU `.om` 在 500 条 Dev 上与 `dev_05b_best_f16` 逐字符一致率达 **`497/500 (99.40%)`**（EM `78.00%` vs `77.80%`，exact McNemar `p=1.0`）；Phase C 中 `off_vs_on = 100/100`、5 步 Schema 切换 `5/5` 比特一致。昇腾 ARM CPU 正式 100-req/三轮长压测因 Prefill `~39 s/req`（三轮约 4.5 h）已停止，仅保留上述短探针。

![昇腾 310B4 真机部署 Pareto 与 Prefill 对比](../results/figures/fig3_ascend_pareto.png)

### 表 4｜端侧硬件瓶颈与工程排障复盘表

| 编号 | 平台 / 环节 | 异常现象 | 根因定位 | 解决方案 / 规避策略 | 量化前后对比 |
| :---: | :--- | :--- | :--- | :--- | :--- |
| 1 | 昇腾 310B4 / CANN `7.0.RC1` | 2 层 `S=64` 输出错位（`argmax 92163 vs 58292`），`S=1` 正常 | 主图 fused `Square+ReduceMean`（kernel `82221dd9`）在 `FRACTAL_NZ` 路径跨行移位（30/64 行读到下一行） | 共享 `(896,1)` 常量 `MatMul(1/896)` 等价替换 `ReduceMean` | `S=64` max_abs `2.232 → 0.066`；`argmax` 恢复匹配；`exec -2.18%` |
| 2 | 昇腾 310B4 / 24 层 Qwen `.om` | 24L `S=64` 灾难性发散（`logits cos=-0.160`, `new_v cos=0.160`） | Position-0 Massive Activation（`max\|x\|=1,658`, `x²=2.75e6`）在 ATC 插入的 `FP32→FP16` Cast 后饱和至 `65,504`（低估 42×） | 代数等价 **L1-Scaled `MatMulMean`**：`s=16·mean(\|x\|)+1e-4`, `u=x/s`, `ε_s=ε/s²` | `S=64` `cos -0.160 → 0.999983`；Dev-500 **`497/500 (99.40%)`**；耗时仅 `+2.5%` |
| 3 | 昇腾 310B4 / 4 GB 统一内存 | 24L `.om` 加载体积过大、首次加载短暂 `npu_health=Alarm` | 图内 `Gather` 触发 260 MiB 重复权重拷贝；`scp` 后留存 `2.3 GiB` 文件页缓存 | `--external-embed` 剥离词表为 mmap；加载前 `drop_caches` | 2L `.om` `578 → 318 MB`；24L 冷加载 `18.0 → 9.2 s`，运行稳态 `OK` |
| 4 | 评测协议 / `Qwen2.5` | PyTorch BF16（`79.80%`）与 GGUF FP16（`77.80%`）出现 `2.00 pp` 假偏差 | `generation_config.json` 隐藏 `"repetition_penalty": 1.1`，在 `do_sample=False` 时惩罚 JSON 符号 `{"` | 评测脚本显式锁定 `repetition_penalty=1.0` | Dev 与 Locked Test 偏差均归零（**`0.00 pp`**） |
| 5 | 训练 / SimPO `v1→v3` | `v1` EM 坍缩至 `30.0%`；`v2` `Reject F1 → 0%` | `v1` 缺 NLL 锚点引发似然位移；`v2` 过采样 `clarify` 吞噬 `reject` | `lr=5e-6, e=1, sft_w=1.0, bo=1` 自然错例分布 | Dev EM `30.0% → 76.4% → 79.8%`；Test **`+7.37 pp`（Holm `p=0.000655`）** |
| 6 | 量化与 GBNF | 启用 GBNF 后仍有 `PF=2` 未过准入；`Q4_0` 边界 F1 腰斩 | 上下文无关文法无法禁止重复 JSON 键；朴素 RTN 损伤低频边界权重 | 严格按 `PF==0` 保持 GBNF 未启用；主推 `Q4_K_M + imatrix` | `Reject F1`：`Q4_0 44.4%` vs `Q4_K_M+imatrix 87.9%` |
| 7 | TW-T609 / TensorRT `7.1.3` | `MiniRBT` opset-14 ONNX 构建 `.engine` 失败 | `GreaterOrEqual` 无 importer 且 zero-D `ConstantOfShape → And` 不兼容 | 已备兼容重写脚本 `deploy_tw_t600/make_minirbt_trt71_onnx.py` | 当前分支暂停，待后续恢复验证 |

---

## 2. 可复现命令索引

```bash
# Step 1：数据集完整性与零泄漏校验
uv run python -m data_pipeline.validate_dataset --dataset-dir artifacts/datasets/edge_nlu_v1 --manifest-dir data_pipeline/manifests/edge_nlu_v1

# Step 4：离线复现表 1/2 与四组确认性配对统计（比特级一致）
uv run python -m eval.compare_runs --pair-spec <pair_spec.json> --output <out.json>
uv run python -m eval.summarize_step4_tables --locked-dir artifacts/step4/locked_test/step4_locked_test --out-dir <out>

# Step 5（昇腾 310B4）：24 层 .om 导出、推理与 Dev-500 评分（详见 deploy_ascend310b/README.md）
uv run python -m deploy_ascend310b.export_qwen25_static_kv_onnx --gguf <05b_best_f16.gguf> --num-layers 24 --max-kv-len 1024 --rmsnorm-mean-op scaled_matmul --external-embed --out-dir <out>
uv run python -m deploy_ascend310b.score_qwen_om_dev --inputs-json <dev500_inputs.json> --npu-outputs <dev500_npu_outputs_scaled.json> --out-dir <out> --prefix dev500

# Step 6：一键复现三张结果图
uv run --offline --no-project --python 3.12 --with matplotlib --with numpy python -m eval.plot_results

# 代码风格与单元测试
uv run ruff check --exclude deploy_ascend310b/poc_debug .
uv run pytest
```

---

## 3. 局限性、负结果与诚实总结

- **显著有效的关键手段**：① **SimPO `v3`**（`+7.37 pp`, Holm `p=0.000655`），补齐 `clarify` 弱项并大幅拉升 ID/ASR；② **`Q4_K_M` 系列**（相对 `FP16` 仅 `-0.74 pp`，加 `imatrix` 反超至 `72.38%`）；③ **昇腾 24 层原生 NPU `.om`**（较同板 ARM CPU Prefill 加速 **22.6–26.4×**，双槽 Prefix Cache 进一步将 TTFT 压低 **5.29×** 至 `330 ms`）。
- **未显著或负结果**：① `reverse_kd vs lora_sft` 在更难的 Locked Test 上持平（`+0.00 pp`）；② `SimPO v3` 存在单意图/边界强对齐 vs 多意图（`84.67% → 46.00%`）/ OOD（`0.00%`）回落的权衡；③ `Q4_0-QAT` 仅 `+0.12 pp`（`p=1`）；④ `Q4_K_M + imatrix vs Q4_K_M` 的 `+1.00 pp` 未达显著（`p=0.874`）；⑤ GBNF 因无法禁止重复 JSON 键（`PF=2`）严格未启用。
- **工程未完成/暂停项**：`TW-T600 / T609` 正式性能测试暂停；昇腾 ARM CPU 仅保留短探针（长压测未执行）；24L NPU `.om` 目前为 FP16（存在恒定 `~180 MB` `VmSwap`）且压测为 1 轮 100 req，后续可继续探索 INT8 权重量化以清零 Swap。
