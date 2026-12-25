# 05｜Step 0 昇腾 310B 板端体检报告

核验时间：2026-12-24 15:05–15:08（UTC+08:00）

## 1. 结论

昇腾板已完成第一轮只读体检，可以继续作为项目的主目标板。实际产品为 **Atlas 200I A2，NPU 型号 Ascend 310B4**。CANN 工具链完整，`atc --help` 可正常执行；资源与存储比计划中的“4 GB”更紧，后续必须按实测值安排模型、编译和测量，不能用标称容量替代。

原始体检日志保存在本机 `artifacts/step0/ascend310b_probe_2026-12-24.txt`。该文件由 [`probe_step0_boards.sh`](../scripts/probe_step0_boards.sh) 生成，不包含训练或部署产物。

## 2. 硬件与系统

| 项目 | 板端实测 |
| :--- | :--- |
| 产品 / NPU | Atlas 200I A2；1 个 Ascend 310B4（V1），健康状态 OK |
| 操作系统 | Ubuntu 22.04.5 LTS，Linux 5.10.0+ |
| CPU | AArch64，4 个在线 CPU，支持 NEON/FP/ASIMD/SVE 等特性 |
| 系统内存 | MemTotal 3,598,100 kB，约 3.43 GiB；本次可用约 2.5 GiB |
| NPU 可见内存 | 3513 MB，时钟 1596 MHz |
| Swap | `/swapfile` 8 GiB，体检时已用 0 B；正式测量仍须隔离或验证 `VmSwap=0` |
| 存储 | 58 GB eMMC；根分区 57.6 GB，已用 41 GB，可用约 14 GB（76%） |
| 温度接口 | 未发现 `/sys/class/thermal/thermal_zone*`、hwmon 或 `npu-smi sensors` 支持 |

## 3. CANN 与编译环境

| 项目 | 实测版本 / 路径 |
| :--- | :--- |
| `npu-smi` | 23.0.rc3 |
| CANN runtime / toolkit / compiler / OPP | 7.0.0.5.242，目录版本 `7.0.RC1` |
| 目标平台配置 | `Ascend310B4.ini` 与对应 OPP 数据已安装 |
| `atc` | `/usr/local/Ascend/ascend-toolkit/latest/bin/atc`；加载 `/usr/local/Ascend/ascend-toolkit/set_env.sh` 后进入 PATH |
| 编译器 | g++ / gcc 11.4.0 |
| 构建工具 | CMake 3.22.1，GNU Make 4.3，Git 2.34.1；未发现 Ninja |
| Python | `/usr/bin/python3` 3.10.12；未发现 `pip`、`torch`、`onnx`、`onnxruntime`，已存在 `numpy` |

`atc --version` 不是此版本支持的命令；版本应读取工具包 `version.info`。后续编译命令必须先显式加载 `set_env.sh`，Step 4 的 x86 交叉编译环境也应对齐 CANN `7.0.RC1`，或经小样例验证兼容后再固定。

## 4. NPU 遥测初值

短时只读采样观察到：

- 实时 NPU 功耗约 6.6–7.2 W。
- NPU 温度约 30–34℃。
- AI Core 使用率 0%，AI CPU 使用率约 1–2%，控制 CPU 约 5–17%。
- NPU 内存占用在 41–50% 间波动；设备不支持 `proc-mem` / `proc-usage`，因此不能把占用直接归因到某个业务进程。

这些值只用于确认遥测可读，**不是正式空载基准或性能结果**。体检时桌面和远程会话仍在运行，内存占用也随会话变化。Step 5 必须在固定桌面、进程、温度和电源边界下重新测量空载基线。

## 5. 对后续实验的约束

- 0.5B Q4_K_M 权重约 390 MB，容量上有希望运行，但必须把运行时、KV Cache、进程和系统占用计入，并在真机实测中验证是否能稳定驻留。
- 系统报告约 2.5 GiB 可用内存且已有 8 GiB Swap。正式性能测试前要验证无换页，不能把落入 Swap 后被强杀或长时间卡顿的结果当作端侧性能。
- 根分区仅剩约 14 GB。板端只保留当前实验所需的少量模型、构建目录和受控日志；完整训练产物与多份备份留在云端或本机。
- `npu-smi` 可读取 NPU 功率、温度和内存状态，可作为板载遥测来源；它只代表可用 NPU 遥测边界，不等同于整板或墙插功耗。
- 判别式 `.om` 的精确目标平台为 `Ascend310B4`。Step 4 需保存编译日志、校验目标 SoC 与 CANN 版本，并在退卡前确认产物可在本板运行。
- 当前 Python 3.10 环境缺少 `pip` 与常用 ML 包，但没有 `atc` 或 AscendCL C++ 路线所必需的工具链缺口；是否安装 Python 依赖留到实际脚本需求明确后执行，不在 Step 0 擅自改动系统。

## 6. Step 0 状态

- [x] 硬件身份、CPU、内存、存储与 Swap 基线。
- [x] CANN、编译器、Python 与构建工具检查。
- [x] `npu-smi` 功率、温度、内存和健康字段可用性。
- [x] 明确 `.om` 目标平台配置与交叉编译版本约束。
- [ ] TW-T600 板端体检，用户要求暂缓。
- [ ] Step 5 正式开始前重新测量无干扰空载基线。
