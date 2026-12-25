# 21｜昇腾 310B4 Step 5 实测：判别式 NPU 与 0.5B CPU

核验时间：2026-12-25 18:45–19:28（UTC+08:00）

> 本轮只测试昇腾 310B4。编译与运行文件均在 `/tmp` 独立目录中，没有安装系统包、修改 CANN、覆盖原有文件或使用 Locked Test。判别式 NPU 使用 5 条归档 Dev I/O 一致性与 100 条 `stress.jsonl` 性能输入；生成式 CPU 使用固定 Dev 风格烟雾和 100 条 stress 分词负载。

## 1. 判别式 `.om`：固定 Dev 一致性

模型：`minirbt_h256_fp16.om`，21,158,995 B，SHA-256 `16f244bc...d651f`；输入为 3 个 INT64 `[1,192]`，输出为 FP32 `[1,11]` 与 `[1,192,41]`。

通过 pyACL 在同一进程加载一次模型，对归档中 5 条固定 Dev 样本逐个执行：

| 样例 | 有效长度 | Intent | 有效槽位 | Intent max abs diff | Slot valid max abs diff |
| :--- | ---: | :---: | :---: | ---: | ---: |
| `dev_asr_0001` | 18 | 一致 | 18/18 | 0.003256 | 0.036607 |
| `dev_asr_0003` | 30 | 一致 | 30/30 | 0.004711 | 0.037773 |
| `dev_asr_0006` | 20 | 一致 | 20/20 | 0.002257 | 0.006968 |
| `dev_asr_0014` | 33 | 一致 | 33/33 | 0.003664 | 0.031013 |
| `dev_asr_0037` | 24 | 一致 | 24/24 | 0.004819 | 0.019896 |

汇总：Intent **5/5**，有效槽位 **125/125**；所有输出有限；无 ACL 错误。数值差异来自 NPU 的 `force_fp16` 执行路径，argmax 没有变化。这里的 5 条是归档中保存了完整 I/O 的 Dev 样例，不等同于重新运行 100 条 MiniRBT Dev 准确率评估。

## 2. 判别式 `.om`：Step 5 三轮性能

压测输入为 `edge_nlu_v1/stress.jsonl` 的 100 条请求；使用固定 revision 的 MiniRBT 词表（`hfl/minirbt-h256` commit `446e1b4012b10946f479563005700c54c9db3f7c`，词表 SHA-256 `45bbac6b...b291c`）分词，并按文件顺序循环。输入长度 min/mean/max 为 **8 / 31.0 / 68** tokens，全部截断上限 192；没有读取 Locked Test。

协议：模型加载后先空载采样 20 秒，再预热 10 秒；每轮运行到至少 30 秒且至少 1,000 次请求；3 轮独立；每 5 秒在独立线程运行一次 `npu-smi info`，同时读取 `/proc/meminfo` 和 `/proc/<pid>`。每轮每秒延迟均按 `H2D → acl.mdl.execute → stream sync → D2H → argmax` 计。

| 指标（三轮中位数 ± 标准差） | 结果 |
| :--- | ---: |
| 每轮请求数 | 3,210 ± 2.89 |
| 每轮时长 | 30.007 ± 0.0025 s |
| 吞吐 | **106.97 ± 0.11 req/s** |
| 端到端单条 P50 / P95 | **9.138 ± 0.005 ms / 9.237 ± 0.014 ms** |
| 纯 `acl.mdl.execute` P50 / P95 | **8.870 ± 0.002 ms / 8.939 ± 0.008 ms** |
| NPU 内存 | 2,183 ± 2.1 MB（空载约 2,178 MB；设备总量 3,513 MB） |
| NPU 功率（设备轨） | **7.99 ± 0.01 W**；空载 **6.78 W** |
| NPU 温度峰值 | 44.0 ± 0.6℃（空载约 41.8℃） |
| AI Core 平均占用 | 19.71%（采样瞬时峰值 23%） |
| 总 NPU 轨能耗 / query | **0.07465 ± 0.00008 J** |
| 净增量 NPU 轨能耗 / query | **0.01127 ± 0.00012 J** |

补充内存口径：

- 进程在 ACL 初始化前 RSS 约 20.2 MiB；加载并分配设备 buffer 后 RSS 约 381.7 MiB；三轮结束峰值 HWM 约 **387.5 MiB**。
- 系统 `MemAvailable` 由 2,635.7 MiB 降至 setup 后 2,375.8 MiB、三轮后 2,367.7 MiB；相对初始化前系统可用内存减少约 **268.0 MiB**。
- 进程 `VmSwap` 及每轮遥测最大值均为 **0 B**；正式三轮期间 `ru_majflt` 增量为 **0**，未观察到换页。
- `/proc/meminfo` 的 Swap 总量约 8 GiB，三轮前后 `SwapFree` 保持一致。注：CPU 路线烟雾时发现系统已有约 2.3 MiB 历史 Swap 使用，不是本次昇腾进程产生，后续正式 CPU 测量将按进程 `VmSwap=0` 单独核验。

功率说明：这里的 **W 与 J/query 只对应 `npu-smi` 的 NPU 设备轨**，不是整板或墙插功耗；`npu-smi` 以 0.1 W 粒度显示，且 `npu-smi info` 在后台每 5 秒采样一次。结果只能用于同轨比较，不能与 Jetson 温度/功耗轨混比。

## 3. `llama.cpp` ARM CPU：0.5B Q4_K_M 烟雾

### 3.1 编译

- 源码：`ggml-org/llama.cpp` commit `9c6a37dab2ee86d34a054ec69a984fc26c108d56`，以本机归档的只读 `git archive` 上传；
- 板端编译目录：`/tmp/edge_nlu_step5_llama_cpu_20261225_1`；
- 编译器：GCC 11.4.0；CMake 3.22.1 + Unix Makefiles（板端没有 Ninja，首次 Ninja 失败后仅改用 Make）；
- CMake：`Release`、`GGML_CPU=ON`、`GGML_NATIVE=ON`、`GGML_CUDA=OFF`、`GGML_BACKEND_DL=OFF`、`LLAMA_BUILD_SERVER=OFF`、`LLAMA_BUILD_APP=OFF`、`LLAMA_BUILD_TESTS=OFF`；
- 构建目标：`llama-completion`、`llama-bench`；完整构建约 **19.6 分钟**，未安装任何新工具链。

### 3.2 最小生成烟雾

模型：`05b_best_q4_k_m.gguf`，397,813,216 B，SHA-256 `df1b02f8...9a99c`。

命令语义：`-t 4 -tb 4 -ngl 0 -c 512 -b 128 -ub 128 -n 32 --temp 0 --top-k 1 --top-p 1 --repeat-penalty 1.0 -s 0 --load-mode mmap --no-conversation --perf`。

结果：**退出码 0**，生成 31 个 token，运行日志报告 CPU 后端 `NEON=1 ARM_FMA=1 LLAMAFILE=1 OPENMP=1 REPACK=1`；没有可用 GPU，`-ngl 0` 警告符合 CPU-only 预期。

| 阶段 | 结果 |
| :--- | ---: |
| 模型加载 | 1,550.53 ms |
| Prompt eval（14 tokens） | 873.03 ms / 14 tokens = **16.04 tok/s** |
| Decode（31 runs） | 3,863.22 ms = **8.02 tok/s** |
| 生成总耗时（不含外部计时开销） | 4,784.90 ms / 45 tokens（prompt+output） |
| 端到端 shell wall time | 约 7 s（含加载、统计与进程开销） |

`llama-bench` 微基准（4 threads、mmap、`-ngl 0`、3 次重复）：

| 测试 | 吞吐 |
| :--- | ---: |
| `pp14` | 15.94 ± 0.41 tok/s |
| `pp64` | 17.09 ± 0.03 tok/s |
| `tg32` | 8.41 ± 0.05 tok/s |

`llama-bench` 内部显示 `qwen2 1B Q4_K - Medium` 是运行时架构标签，并同时报告 **494.03 M 参数、373.71 MiB**；对象仍是本项目的 Qwen2.5-0.5B-Instruct Q4_K_M 文件。

### 3.3 边界

- 这只是 CPU 最小烟雾与吞吐探针，不是完整表 3：尚未构建 `llama-server` 或统一客户端，也尚未完成 Prefix Cache 关/开、TTFT P50/P95、单请求端到端分布和三轮 100 请求正式协议。
- 板端只保留任务输入、源码、构建目录和模型在专用 `/tmp`；测试结束时根分区约剩 13 GB，NPU 保持空载 6.7 W / 42℃。CPU 构建临时目录暂留以便下一轮继续，不属于系统安装或持久配置。
- 该 P0 已证明“可编译、可加载、可生成”，但正式性能结论要等下一步 `llama-server`/基准脚本完成。

## 4. 当前结论

| 昇腾 P0 项 | 证据 | 状态 |
| :--- | :--- | :---: |
| MiniRBT `.om` 在 NPU 加载并执行 | Dev 5/5 intent、125/125 有效槽位一致 | **通过** |
| FP16 `.om` 正式三轮性能 | 3,210 req/轮、30 s、P50 9.138 ms、P95 9.237 ms | **通过** |
| 0.5B Q4_K_M ARM CPU 编译/生成 | `llama-completion` 生成 31 token，8.02 tok/s | **通过** |
| 0.5B CPU 缓存/TTFT/三轮正式表 3 | 待服务器或统一客户端 | 未开始 |
| AMCT INT8 `.om` | 尚无产物 | 待确认是否属于本轮 P0 |

## 5. 机器与原始数据

- NPU 报告：`artifacts/step5/benchmark/ascend/results/report_full.json`
- 逐请求时延：`artifacts/step5/benchmark/ascend/results/latency_full.csv`
- 分词清单：`artifacts/step5/benchmark/ascend/input_manifest.json`
- NPU 日志：`artifacts/logs/2026-12-25/step5-ascend-npu-benchmark-*.log`
- CPU 日志：`artifacts/logs/2026-12-25/step5-ascend-llama-cpu-*.log`
- 运行器：`deploy_ascend310b/benchmark_minirbt_acl.py`
