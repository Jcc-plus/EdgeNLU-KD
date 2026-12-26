# 04｜执行记录与 Step 0 环境基线

最后核验：2026-12-26（UTC+08:00）

## 1. 当前状态

- 当前阶段：**Step 1–4 全部完成；Step 5 昇腾 310B4 分支收口**（判别式 `MiniRBT-H256` NPU `.om` 正式三轮 + 24 层 `Qwen2.5-0.5B` 原生 NPU `.om` 全链路/Phase C 100-req/全量 Dev-500 99.40% 对齐 + ARM CPU 编译/烟雾与三组短探针归档）；ARM CPU 长压测由用户决定不执行，`TW-T600 / T609` 分支当前暂停；已进入 **Step 6 最终交付**。
- 所有增量执行摘要统一记录在[项目执行日志](10_execution_log.md)（浓缩版见[详细浓缩执行日志](18_condensed_execution_log.md)），原始机器日志位于 `artifacts/logs/`。
- 项目状态：已有可追溯的教师准入、四组 P0 学生、SimPO、量化、Locked Test (`n=800`) 与昇腾 310B4 双路线（`MiniRBT` + 24L `Qwen2.5-0.5B` 原生 `.om`）实测结果；Jetson / TW-T609 无正式性能数据并如实标注暂停。
- 目标硬件已由用户确认：昇腾 310B4 4 GB 已完整实测；第二块板实测为 `Jetson-AGX-T609-GMSL2-SENYUN`（32 GB 可见内存、Volta `sm_72`、CUDA `10.2`、TensorRT `7.1.3`、无 `VDD_*` 电源轨）。
- 仓库状态：已发布到公开 GitHub 仓库 [`Jcc-plus/EdgeNLU-KD`](https://github.com/Jcc-plus/EdgeNLU-KD)；大型数据和模型产物继续由 Git 忽略。
- 已完成范围：Step 1–4 的代码、冻结配置、统计结果和本地备份校验；Step 5 昇腾 `MiniRBT` NPU 正式三轮、24L `Qwen2.5-0.5B` 原生 NPU `.om` 全链路（含双 Bug 修复、100-req 压测与 Dev-500）、ARM CPU 烟雾及三组短探针归档；工程目录已整理（2L 原型排障脚本归档至 `deploy_ascend310b/poc_debug/`）；Step 6 绘图、四张表、README 与最终汇总报告已完成。

## 2. 本机环境基线

| 项目 | 实测记录 |
| :--- | :--- |
| 项目路径 | 本机工作目录（公开文档不记录绝对路径） |
| 设备 | Lenovo 21U4，Windows 11 家庭中文版 64 位，Build 26300 |
| CPU | AMD Ryzen 7 H 255，8 核 16 线程 |
| 内存 | 23.31 GiB 可见内存，盘点时空闲 10.35 GiB |
| GPU | AMD Radeon 780M；未发现 NVIDIA GPU、`nvidia-smi` 或 CUDA |
| 磁盘 | C: 151.0 GB，可用 17.0 GB；D: 323.7 GB，可用 117.4 GB；E: 476.9 GB，可用 430.9 GB |
| Git | 2.55.0.windows.3 |
| Python | `python` 仍是 Windows Store 占位入口；`uv` 0.11.13 已安装，并管理 CPython 3.12.13 与 3.14.5 |
| 编译与容器 | `cmake`、`ninja`、`cl`、`docker` 不在当前 PATH；WSL 尚未安装 |
| 现有文件 | 计划与执行文档、Step 1 评测/审计代码及测试、锁文件；第三方原始数据与生成日志位于 Git 忽略的 `artifacts/`，没有真实模型结果 |

## 3. 目标硬件记录

### TW-T600 厂商参数

以下为用户提供的产品规格，尚未在板端运行命令核实：

- AI 性能：32 TOPS。
- GPU：512-core NVIDIA Volta architecture GPU，48 Tensor Cores，最大 1377 MHz。
- CPU：8-core NVIDIA Carmel Arm v8.2 64-bit，8 MB L2 + 4 MB L3，最大 2.2 GHz。
- 内存：32 GB 256-bit LPDDR4x，136.5 GB/s。
- 存储：32 GB eMMC 5.1；是否安装可选 M.2 NVMe 待核实。
- 供电：12–36 V；核心板加主板额定功耗 40 W，不含外设。
- 散热：被动散热；工作温度范围 -10℃ 至 50℃。
- 外接功率计：无或暂不使用；优先采集系统实际提供的温度、频率和电源轨，缺少的字段记为 `N/A`。

该参数组合属于 Jetson AGX Xavier 32 GB 级别，而不是原计划的 Jetson Xavier NX 8 GB。实际模块、载板、L4T/JetPack、CUDA、TensorRT、功率模式与遥测字段仍以 Step 0 板端结果为准。

### 昇腾 310B

- 已完成只读 SSH 体检，实际为 **Atlas 200I A2 / Ascend 310B4**，Ubuntu 22.04.5，4 核 AArch64。
- 系统内存约 3.43 GiB，本次可用约 2.5 GiB；NPU 可见内存 3513 MB；8 GiB Swap 当前已用 0 B。
- 根分区可用约 14 GB；CANN 为 `7.0.RC1` / `7.0.0.5.242`，`atc` 需加载 `set_env.sh` 后使用。
- `npu-smi` 可读取 NPU 功率、温度与内存占用；完整证据与约束见[昇腾体检报告](05_step0_ascend310b.md)。

## 4. 对项目设计的影响

- 双板问题从“4 GB 与 8 GB 设备”改为“4 GB 昇腾 310B 与 32 GB TW-T600”。TW-T600 的约束更偏 GPU 算力、带宽、热稳定性与能耗，而不是模型是否放得下。
- 原定 10 W、15 W、20 W 固定档位不符合已知产品条件，全部撤销。Step 0 核实 `nvpmodel` 或实际系统支持的功率/频率模式后，再确定主模式和可选节能档。
- TW-T600 属于 Volta 架构，`sm_72` 仍可作为待验证的编译目标；不能在板端确认前假定 JetPack、TensorRT、`llama.cpp` 或 CANN 的具体兼容版本。
- 32 GB eMMC 对系统、工具链、模型和日志可能偏紧，需核实可用容量及是否已有 NVMe。
- 被动散热和 40 W 额定功耗使持续压测必须同步记录温度、CPU/GPU 频率与降频情况；额定值不等于实测稳态功耗。
- 无外接功率计不阻塞项目。只对板载日志实际提供的轨计算 `Total/Delta J/query`；若 TW-T600 没有整板输入遥测，结论必须限定在可测轨或不报告绝对能耗。
- 昇腾板可用内存约 2.5 GiB、根分区余量约 14 GB，正式部署必须控制并发模型、Swap 与板端留存文件；`npu-smi` 已能读取 NPU 侧功耗与温度。
- 负责人、个人排期、目标日期与每周投入时间不作为技术门槛，继续保留在通用路线图中作为估算方法。

## 5. 环境结论

- Step 1 的数据处理、评测和假数据自测可在本机执行。进入 Step 1 时用 `uv` 建立独立的 Python 3.12 环境，不依赖失效的系统 `python` 入口。
- 本机无 NVIDIA CUDA，Teacher/Student 训练、GGUF 量化与统一终评按计划使用云端 RTX 4090。
- 本机未安装 WSL；Step 4 的 CANN x86 编译与 Step 5 的板端工作应在匹配的 Linux 环境完成。
- E 盘可用空间约 430.9 GB；第三方原始数据、模型和大型产物不得直接提交 Git。

## 6. Step 0 检查表

- [x] 盘点本机 OS、CPU、内存、GPU、磁盘与常用工具。
- [x] 初始化本地 Git，建立最小的大型产物忽略规则。
- [x] 确认昇腾 310B 可用。
- [x] 记录 TW-T600 厂商参数并撤销 Xavier NX 8 GB / 10–20 W 假设。
- [x] 确认当前没有新增外接功率计预算要求。
- [x] 连接昇腾 310B，记录精确 SoC、内存、存储、CANN、工具链、温度与功耗字段。
- [x] 连接 Jetson/TW-T600，记录 T609 GMSL2 载板、32 GB 可见内存、L4T R32.5 / JetPack 4.5、CUDA 10.2、TensorRT 7.1、存储、功率模式与温度；保留 16 GB/32 GB 软件标识冲突及电源轨缺失边界，详见[Step 5 双板环境复检](19_step5_board_preflight.md)。
- [ ] 根据两块板的板端结果固定表 3 的真实主模式并更新技术设计。

TW-T600 暂不可查不阻塞本机 Step 1；在 Step 5 前必须补齐板端体检并把候选参数替换为实测结果，不能把厂商参数写成实测结论。
