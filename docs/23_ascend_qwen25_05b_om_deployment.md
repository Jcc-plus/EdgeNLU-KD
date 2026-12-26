# 23｜昇腾 310B4 24 层 Qwen2.5-0.5B 原生 NPU `.om` 全链路部署与评测报告

完成时间：2026-12-26（UTC+08:00）

> **边界说明**：本报告覆盖 `Atlas 200I A2 / Ascend310B4`（4 GB 统一 DDR，CANN `7.0.RC1`）上 24 层 `Qwen2.5-0.5B`（`05b_best_f16.gguf` 母版）原生 NPU `.om` 的导出、双 Bug 根因定位与修复、Gate 1–3 验证、Phase C 100-req 压测及全量 Dev-500 端到端对齐评测。全程**未接触 `locked_test.jsonl`**；`npu-smi` 功耗仅代表 NPU 设备轨，不等同于整板或墙插功耗；`TW-T600 / T609` 分支已按排期暂停。

## 1. 目标与系统架构设计

在两层原型验证通过（[浓缩执行日志 §9](18_condensed_execution_log.md)）后，本阶段直接面向 4 GB 统一内存上限落地 **24 层完整 `Qwen2.5-0.5B`** 原生 NPU 部署，设计要点如下：

1. **外部 Embedding（`--external-embed`）**：剥离图内 `Gather` 节点，将 `token_embd.weight` 单独导出为 mmap 映射的 `token_embd_fp16.npy`（`[151936, 896]` FP16，`272,269,440 B`），消除 ATC 在 `Gather` 与 `Gemm(transB=1)` 之间的重复权重拷贝，节省 **260 MiB** 显存/文件体积（2 层 `.om` 实测由 `578 MB` 降至 `318 MB`）。
2. **单 OM 双动态档位**：通过 `--dynamic_dims` 合并 Prefill（`S=64`）与 Decode（`S=1`）进同一份 `.om`，运行时经 CANN `7.0.RC1` 24 维扁平 `aclmdlIODims` 切换，彻底避免 4 GB 板端双 OM 加载/卸载切换开销。
3. **分块 Prefill 因果尾部掩码**：`deploy_ascend310b/qwen_om_engine.py` 按 `S=64` 分块执行并在尾块构造因果掩码，确保所有 padding KV 列恒为 `-10000.0`，不污染有效 token 注意力或 KV Cache。
4. **双槽位精确 LCP `PrefixCache`**：缓存固定指令与最多 2 份 Schema（如 `base` / `dev_ood`）的静态 KV 快照，每次查询仅计算最长公共前缀之后的新增 token，切换 Schema 时自动精准回退至公共前缀（约 `186 tok`）。
5. **最终编译制品**（x86 CANN `7.0.RC1` 交叉编译，433 s）：
   - ONNX：`qwen25_05b_l24_dyn_s_extemb_scaled_mm.onnx`（`988,290,250 B` / `942.51 MB`，2,060 ops，SHA-256 `e0a6990a67f1c6671e914001c36a6a18bedeefcf8b4807fc04aa91a3d9a1ac45`）
   - OM：`qwen25_05b_l24_dyn_s_extemb_scaled_mm.om`（`1,000,123,914 B` / `954 MB`，SHA-256 `70e46932a71580bc97d12e0eeb9290209344ce1d295d3db21f0b8014d2fee315`）
   - 外部词表：`token_embd_fp16.npy`（SHA-256 `f4e43cec9b007816cb7c81940c13cab0ce644a69236da97f13f1c4064d65112d`）

## 2. 双重底层精度排障

### 2.1 Bug #1：CANN `7.0.RC1` `FRACTAL_NZ` 融合 `Square+ReduceMean` 跨行移位

- **现象**：2 层模型 `S=64` 输出错误（`argmax 92163` vs 参考 `58292`，`logits max_abs = 2.2324`），而 `S=1` 正常。
- **定位**：13 组单 token 扰动与主图 ACL Dump 锁定最早异常位于 fused `Square+ReduceMean`（kernel `te_fused_op_square_reduce_mean_d_82221dd9...`）：64 行中有 30 行精确读取了下一行的均方分母、4 行边界错位。
- **规避**：以 `(896, 1)` 常量 `MatMul(1/896)` 等价替换 `ReduceMean`（`--rmsnorm-mean-op matmul`）。2 层与 24 层编译图检查均确认 `82221dd9` 与 fused `Square+ReduceMean` 出现次数归零（`L24_8222=0`, `L24_FUSED=0`）。

### 2.2 Bug #2：24 层 `S=64` Position-0 Massive Activation 触发 FP16 平方饱和

- **现象**：仅使用 `matmul` 均值改写的 24 层 `.om`（`qwen25_05b_l24_dyn_s_extemb_matmulmean.om`）在 `S=1` 正常（`264/264`, `cos=0.999699`），但 `S=64` 出现灾难性发散：`logits cos = -0.159988`、`max_abs = 17.5586`、`new_v cos = 0.159682`、`argmax = 16499`（参考 `68`）。
- **根因**：ATC 在 `MatMulMean` 路径插入 `FP32 → FP16` Cast；而 `Qwen2.5-0.5B` 在 Position-0 存在典型的 Attention Sink / Massive Activation（第 3 层 `max|x|=767`，第 4–21 层达 **`1,658`**）。平方后 $x^2 \approx 2.75 \times 10^6$ 在 FP16 下饱和截断为 **`65,504`**（低估约 **42×**），导致 RMSNorm 分母彻底崩塌并逐层放大。
- **修复 — 代数等价 L1-Scaled `MatMulMean`（`--rmsnorm-mean-op scaled_matmul`）**：
  - 对每行输入 $x \in \mathbb{R}^{896}$ 计算 L1 均值 $\mu_1 = \text{MatMul}(|x|, \mathbf{1}/896)$；
  - 构造动态缩放因子 $s = 16\mu_1 + 10^{-4}$ 与归一化输入 $u = x / s$（保证 $|u_j|$ 有界、$u_j^2 \le 3136$ 不触发 FP16 上溢，且 $\text{mean}(u^2) \ge 0.0039$ 不触发下溢）；
  - 同步缩放 $\varepsilon_s = \varepsilon / s^2$，完成 RMSNorm 后与原始输出严格代数等价。
- **验证效果**（Gate 2，对比本地 ORT FP32 参考）：

| 指标 | 修复前（`matmul`） | 修复后（`scaled_matmul`） |
| :--- | ---: | ---: |
| `S=1` logits argmax / cosine / max_abs | `264/264` / `0.999699` / `0.5801` | **`264/264`** / **`0.999984`** / **`0.1367`** |
| `S=64` logits argmax（参考 `68`） | `16499` ❌ | **`68` ✅** |
| `S=64` logits cosine / max_abs | `-0.159988` / `17.5586` | **`0.999983`** / **`0.0469`** |
| `S=64` `new_v` cosine | `0.159682` | **`0.999976`** |
| `S=1` / `S=64` 纯 `execute P50` | `110.24 ms` / `150.50 ms` | `112.78 ms` / `154.30 ms`（仅 +2.3% / +2.5% 开销） |

> 注：首次冷加载前因 `scp` 写入 952 MB `.om` 留存 `2.3 GiB` 文件页缓存，触发了短暂的 `npu_health=Alarm` 与 `165 MB` Swap（`load_total_ms = 18.0 s`）。加载前执行一次 `sync && echo 3 > /proc/sys/vm/drop_caches` 释放页缓存后，Gate 2 `load_total_ms` 降至 `9.20 s`、`VmSwap = 0.0 MB`、全程 `npu_health=OK`。

## 3. Gate 1–3 与全量 Dev-500 端到端精度验证

- **Gate 1（图检查）**：`L24_8222=0`，`L24_FUSED=0`。
- **Gate 2（单步 Parity）**：`S=1` `264/264`（`112.78 ms`）、`S=64` `68/68`（`154.30 ms`），`VmSwap=0.0 MB`，`npu_health=OK`。
- **Gate 3（分层 Dev-32）**：与归档 `dev_05b_best_f16` **32/32 逐字符完全一致**（EM `26/32 = 81.25%`，Slot F1 `0.7931`，JSON/Schema `100%`），冷缓存 `TTFT P50 = 1.66 s`，`Decode = 8.22 tok/s`。
- **全量 Dev-500**（`dev.jsonl` 500 条，token 长度 `557–760`，均值 `642.76`，双槽 `PrefixCache` 开启，总墙钟 `1285.12 s` ≈ 21m25s）：
  - **逐字符完全一致率**：**`497 / 500`（99.40%）**，仅 3 条文本差异、1 条 EM 翻转。
  - **配对统计检验**（`eval.compare_runs`，10,000 次 group-bootstrap）：`diff = +0.20 pp`，95% CI `[0.00, +0.60]`，`both_correct=389`、`both_wrong=110`、`b=1`、`c=0`、exact McNemar **`p = 1.0`**（统计学无显著差异，达到与 FP16 参考等价精度）。

| 指标 | 昇腾 310B4 24L `.om` (FP16) | 参考 `dev_05b_best_f16` |
| :--- | ---: | ---: |
| Overall EM (`n=500`) | **78.00% (390/500)** | 77.80% (389/500) |
| Slot Micro-F1 | **0.8722** | 0.8708 |
| ID Intent Acc | 0.9727 | 0.9727 |
| Reject F1 | 0.8108 | 0.8108 |
| Clarify F1 | 0.6667 | 0.6667 |
| JSON Parse / Schema Valid | 99.20% / 99.20% | 99.20% / 99.20% |

| 子集 (`n`) | NPU `.om` EM / Slot-F1 | 参考 FP16 EM / Slot-F1 | JSON / Schema |
| :--- | ---: | ---: | ---: |
| `id` (256) | 93.36% (239) / 0.9619 | 93.36% (239) / 0.9619 | 100.0% / 100.0% |
| `multi_turn` (100) | 46.00% (46) / 0.7926 | 46.00% (46) / 0.7926 | 96.0% / 96.0% |
| `asr` (80) | **87.50% (70) / 0.8936** | 86.25% (69) / 0.8851 | 100.0% / 100.0% |
| `ood` (24) | 20.83% (5) / 0.3421 | 20.83% (5) / 0.3421 | 100.0% / 100.0% |
| `boundary` (40) | 75.00% (30) / — | 75.00% (30) / — | 100.0% / 100.0% |

**全部 3 条文本差异明细**：
1. `dev_asr_0037`（`asr`，EM `false → true`）：参考 `"道轻乳酪蛋糕"`，NPU `"轻乳酪蛋糕"`（命中真值）。
2. `dev_history_0042`（`multi_turn`，双错未翻转）：NPU 多输出 `"requested_phone":"true"`（两者均非单 JSON 对象）。
3. `syn_dev_ood_translate_text_c6d1db9634`（`ood`，双错未翻转）：参考 `missing_slots=["target_language","text"]`，NPU `["target_language"]`。

**Dev-500 运行时与板端遥测**（230 个 5 s 采样点）：`load_total_ms = 26.18 s`（冷缓存读盘）、`TTFT P50 / P95 = 328.56 / 496.77 ms`、`E2E P50 / P95 = 2380.77 / 4156.45 ms`、`Decode = 8.29 tok/s`、平均 LCP 命中 `551.6 tok`（第 477 条切入 `dev_ood` 后，其余 23 条均命中 `607–608 tok`、`TTFT ≈ 170 ms`）、平均功耗 **`8.48 W`**（峰值 `8.5 W`）、最高温度 **`44.0°C`**、AI Core 平均 **`70.13%`**、`npu-smi` 内存峰值 `2984 / 3513 MB`（`acl_ddr_free_min = 533.44 MB`）、`VmHWM = 2263.95 MB`、进程 `VmSwap` 稳态 `183.11 → 179.91 MB`（无泄漏/增长）、`all_health_ok = true`。

## 4. Phase C｜100-Req 压测与 Prefix Cache / Schema 切换

使用独立压测集 `stress100_inputs.json`（零样本，100 条请求 + 5 步 Schema 切换，`max_new_tokens=128`，空载 NPU 轨功率 `6.86 W`）：

| 模式 | 墙钟 (s) | TTFT P50 / P95 (ms) | E2E P50 / P95 (ms) | Decode (tok/s) | LCP 命中 (tok) | 功耗 (W) [NPU 轨] | 总 / 净能耗 (J/q) | AI Core (%) | 温度峰值 | `VmSwap` 峰值 |
| :--- | ---: | :---: | :---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: |
| Cache OFF (100 req) | 425.47 | 1744.02 / 1914.88 | 4010.84 / 5486.94 | 8.254 | 0.0 | 8.554 | 36.394 / 7.207 | 67.31% | 44.0°C | 180.12 MB |
| **Cache ON (100 req)** | **290.32** | **329.53 / 491.73** | **2648.29 / 4200.05** | **8.259** | **545.2**（热 550.7） | **8.488** | **24.642 / 4.726** | **69.80%** | 44.0°C | 179.63 MB |

- **一致性校验**：`off_vs_on_output_match = 100/100`；5 步 Schema 切换（`base_cold → base_warm → ood_switch_1 → ood_warm_2 → base_switch_back`）**5/5 SHA-256 比特级一致**，跨 Schema 切换准确命中公共前缀 `186 tok`（`TTFT ≈ 1.12 s`），同 Schema 热请求命中 `551–607 tok`（`TTFT = 0.17–0.49 s`）。
- **核心收益**：Prefix Cache 使 **`TTFT P50` 加速 5.29×（`1744 → 330 ms`）**、`E2E P50` 缩短 **34.0%**、总能耗降低 **32.3%**、净增量能耗降低 **34.4%**。

## 5. 昇腾 310B4 同板对比与诚实边界

| 路线 / 模型 | 测量口径 | TTFT P50 | E2E P50 | Decode | 内存 / Swap | 功耗 / 能耗 [NPU 轨] |
| :--- | :--- | ---: | ---: | ---: | :--- | :--- |
| `MiniRBT-H256` NPU `.om` (FP16) | 3 轮正式（`n≈3212/轮`） | N/A | **9.14 ms** | N/A | `VmHWM=387.5 MB`, Swap `0` | `7.99 W` / `0.0747 J/q`（净 `0.0113`） |
| `0.5B` 24L NPU `.om` (FP16, Cache ON) | 1 轮 100 req | **329.53 ms** | **2648.29 ms** | **8.26 tok/s** | `VmHWM=2268 MB`, Swap `~180 MB` 稳态 | `8.49 W` / `24.64 J/q`（净 `4.73`） |
| `0.5B` 24L NPU `.om` (FP16, Cache OFF) | 1 轮 100 req | 1744.02 ms | 4010.84 ms | 8.25 tok/s | `VmHWM=2268 MB`, Swap `~180 MB` 稳态 | `8.55 W` / `36.39 J/q`（净 `7.21`） |
| `0.5B Q4_K_M` ARM CPU (Cache ON) | 短探针 `n=5` | 8691.74 ms | 11252.60 ms | 6.97 tok/s | `VmHWM=638 MB`, Swap `0` | N/A（仅 NPU 空闲轨 `8.34 W`） |
| `0.5B Q4_K_M` ARM CPU (Cache OFF) | 短探针 `n=3` | 39387.83 ms | 41726.92 ms | 7.22 tok/s | `VmHWM=638 MB`, Swap `0` | N/A（仅 NPU 空闲轨 `8.33 W`） |
| `1.5B Base Q4_K_M` ARM CPU (Cache ON) | 短探针 `n=3`（`few_shot5`） | 12942.97 ms | 27784.65 ms | 2.97 tok/s | `VmHWM=1115 MB`, Swap `0` | N/A（仅 NPU 空闲轨 `8.43 W`） |

- **关键结论**：在同板 `Ascend310B4` 上，**原生 24L NPU FP16 `.om` 相对 ARM CPU `Q4_K_M` 实现 Prefill TTFT 加速 22.6×（OFF）/ 26.4×（ON），Decode 提升 +18.5%（`8.26 vs 6.97 tok/s`）**，且精度达到 Dev-500 与 FP16 GGUF `99.40%` 逐字符对齐。
- **诚实局限**：① ARM CPU 长压测因 Prefill `~39 s/req`（100 req 关缓存约 71 min，三轮约 4.5 h）由用户决定不再补跑，仅归档短探针数据；② 24L `.om` 为 FP16（`954 MB`），在 4 GB 统一内存下加载阶段出现恒定 `~180 MB` `VmSwap`（整个 205 req 压测与 500 req Dev 运行期间未增长），仍建议后续探索 INT8 权重压缩以完全清零 Swap；③ 24L NPU 压测目前为 1 轮 100 req（非表 3 原规划 3 轮）。
- **关联汇总数据**：[`results/step5_ascend_summary.json`](../results/step5_ascend_summary.json) ｜ **脚本目录**：[`deploy_ascend310b/README.md`](../deploy_ascend310b/README.md)。
