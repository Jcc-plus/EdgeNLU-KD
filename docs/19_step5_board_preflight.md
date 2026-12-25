# 19｜Step 5 双板连接与环境复检

核验时间：2026-12-25 18:04–18:07（UTC+08:00）

> 本次只做连接与环境检查：未安装软件、未写入板端业务文件、未运行模型推理或性能压测。Jetson 登录使用交互式密码认证，密码未写入命令日志或本文档。

## 1. 总结

两块板均已连通，Step 0 遗留的设备身份问题已经补齐：

- **昇腾板**：Atlas 200I A2 / Ascend 310B4 已登录，系统、CANN、NPU 内存、功耗、温度和进程状态正常，可直接进入 `.om` 最小加载验证。
- **Jetson**：USB RNDIS、串口、SSH、存储、CUDA 和 TensorRT 已确认。硬件属于 AGX Xavier 32 GB 级别的 Volta 平台，但设备树、`jetson_release` 与启动配置中的 16 GB/32 GB 模块标识存在冲突，应按实测 32 GB 内存使用并保留这一识别差异。
- **尚未完成**：两块板都还没有运行本项目的模型产物，因此现在只能说“环境检查完成”，不能写成 Step 5 部署或推理验证完成。

## 2. 昇腾 310B4

| 项目 | 本次实测 |
| :--- | :--- |
| 平台 | Atlas 200I A2；Ascend 310B4 V1；健康状态 `OK` |
| CPU / OS | 4 核 AArch64；Ubuntu 22.04.5；Linux 5.10.0+ |
| 内存 | 系统总内存约 3.4 GiB，可用约 2.6 GiB；Swap 8 GiB 已用 0 B |
| NPU | 3513 MB，1596 MHz；当前模式 `8T_1.0GHz` |
| 存储 | 根分区 57 GB，已用 42 GB，可用约 14 GB |
| CANN | `7.0.RC1` / `7.0.0.5.242`；加载 `set_env.sh` 后 `atc` 可执行 |
| 空载遥测 | NPU 6.8–6.9 W，41℃；AI Core 0%，AI CPU 0%，控制 CPU 3–4%，NPU 内存占用 44% |
| 编译工具 | g++ 11.4、gcc 11.4、CMake 3.22.1、Make 4.3、Git 2.34.1、Python 3.10.12 |

### 判断

1. 硬件与 CANN 与本项目 `minirbt_h256_fp16.om` 的 `Ascend310B4` 编译目标匹配。
2. 21.2 MB 的 `.om` 和 379.4 MB 的 `Q4_K_M` 对 14 GB 剩余空间压力可控，但板端仍应避免堆积多套模型与日志。
3. 仍需验证：
   - AscendCL 能否加载 `minirbt_h256_fp16.om`，固定 Dev 输入输出是否与 ONNX 参考一致；
   - AArch64 `llama.cpp` 能否编译并在 ARM CPU 上运行 `0.5B Q4_K_M`；
   - 正式测量期间 Swap 是否保持 0；
   - 路线图中的 AMCT INT8 `.om` 是否为本轮 P0。

## 3. Jetson / TW-T600

### 3.1 硬件身份与边界

| 证据源 | 实测值 |
| :--- | :--- |
| 主机 / OS | `xavier`；Ubuntu 18.04.6；Linux 4.9.201-tegra |
| 设备树型号 | `Jetson-AGX-T609-GMSL2-SENYUN` |
| 设备树兼容项 | `nvidia,galen`、`nvidia,jetson-xavier`、`nvidia,p2822-0000+p2888-0001`、`nvidia,tegra194` |
| 启动控制 | `TNSPEC 2888-400-0004...jetson-xavier`；兼容项指向 AGX Xavier DevKit |
| `jetson_release` | AGX Xavier `[16GB]`；Module `P2888-0001`，Board `P2822-0000`，GPU 架构 `7.2` |
| 操作系统内存 | `MemTotal 32,695,256 kB`，约 31.18 GiB；`free -h` 显示 31 GiB |

设备树、旧版 `jetson_release` 和启动配置对 16 GB/32 GB 模块标识报告不一致，但内核可见物理内存明确为约 32 GB。现有证据支持“AGX Xavier 32 GB 级 Volta 平台 / T609 GMSL2 载板”，不能在软件层确认厂商型号字符串就是 TW-T600；后续统一以“T609/AGX Xavier 32 GB”记录，不把厂商标称写成硬件寄存器读数。

### 3.2 计算与软件栈

| 项目 | 本次实测 |
| :--- | :--- |
| CPU | 8 核 NVIDIA Carmel；支持频率 115.2 MHz–2265.6 MHz |
| 内存 / Swap | 31 GiB 可见，当前可用约 29 GiB；8×2 GiB zram Swap，已用 0 B |
| 存储 | 477 GB NVMe 为根分区，已用 121 GB、可用约 324 GB；32 GB eMMC 分区可用约 7.5 GB |
| JetPack / L4T | JetPack 4.5；L4T R32.5.0 |
| CUDA | 10.2.89；`/usr/local/cuda/bin/nvcc` 可用，但默认 PATH 中没有 `nvcc` |
| cuDNN / TensorRT | cuDNN 8.0.0.180；TensorRT 7.1.3.0 |
| TensorRT 工具 | `/usr/src/tensorrt/bin/trtexec` 存在且 `--help` 可运行；Python `tensorrt 7.1.3.0` 可导入 |
| Python / 数值包 | Python 3.6.9；NumPy 1.13.3；未安装 `onnx`、`onnxruntime`、`torch` |
| 编译工具 | g++/gcc 7.5、CMake 3.10.2、Ninja、Make 4.1、Git 2.17.1 |

### 3.3 功率模式与遥测

`/etc/nvpmodel.conf` 暴露 8 个模式：

| ID | 模式 |
| :---: | :--- |
| 0 | `MAXN` |
| 1 | `MODE_10W` |
| 2 | `MODE_15W` |
| 3 | `MODE_30W_ALL`（当前） |
| 4 | `MODE_30W_6CORE` |
| 5 | `MODE_30W_4CORE` |
| 6 | `MODE_30W_2CORE` |
| 7 | `MODE_15W_DESKTOP` |

当前 `MODE_30W_ALL` 下 8 核在线、CPU 运行在约 1.19 GHz，GPU 可用频率上限约 905 MHz（空闲 318.75 MHz）。硬件支持的 GPU 频率最高可到 1377 MHz，后续主模式必须固定后再比较，不能把不同 nvpmodel 档位混在同一行。

- `tegrastats` 可读 CPU、GPU、EMC、内存及温度；空闲时 CPU/GPU/Tdiode 约 25.5–27.5℃。
- `PMIC@100C` 与 `thermal_zone4` 的 100000 读数与其余温度明显不一致，暂按可疑哨兵值处理，不能据此宣称过热。
- INA3221 设备节点存在，但当前没有对应 hwmon 字段，`tegrastats` 也不输出 `VDD_*` 电源轨。**现有权限下无法计算单次查询总能耗/净增量能耗**；Step 5 若需要能耗列，须先找到可验证的板载功率读取路径，否则按计划记 `N/A`，不得用额定 40 W 代替实测。
- `nvidia` 用户属于 `sudo`，但没有免密 sudo；本次未执行任何提权操作。

### 3.4 连接状况

USB RNDIS 和 NCM 均枚举成功，SSH 使用 RNDIS 链路可登录。Windows 的 RNDIS 地址曾短暂消失后自动恢复，因此本次 SSH 显式绑定 RNDIS 源地址；长传输与正式压测前应排查或固定该链路，避免断线影响日志。

## 4. 依赖与兼容性风险

1. **Jetson 工具链较旧**：CUDA 10.2、TensorRT 7.1、GCC 7.5、CMake 3.10。Step 4 的 `llama.cpp` 是在 CUDA 13 / `sm_89` 上构建，不能直接复制到 `sm_72` Jetson；需验证旧 CUDA 兼容提交、在板编译或独立交叉编译。
2. **TensorRT ONNX 兼容性**：`minirbt_h256_static192.onnx` 为 opset 14；TensorRT 7.1 对动态/静态 BERT 子图的支持必须用真实模型验证，不能只凭 `trtexec --help` 判定可构建。
3. **Python 版本**：Jetson 为 Python 3.6.9 且缺 ONNX Runtime/PyTorch；优先使用 `trtexec`、少量 C++ 运行时代码和板端 `llama.cpp`，避免把训练环境整体搬到板上。
4. **能耗口径**：昇腾只能读 NPU 轨；Jetson 当前未暴露可用的 INA 电源轨。两块板都应在表 3 明确遥测边界。
5. **硬件识别差异**：32 GB 物理内存已确认，但模块/载板的 16 GB 与 32 GB 标识冲突，不据此假定厂商型号或后续 TensorRT/TW-T600 参数。

## 5. 下一步最小验证顺序

1. 上传 `minirbt_h256_fp16.om`，用固定 Dev 样本完成 AscendCL 加载、输出对比和无 Swap 检查。
2. 在 Jetson 上先尝试由 `minirbt_h256_static192.onnx` 构建 TensorRT 7.1 `.engine`，记录失败算子或成功精度回归。
3. 验证 CUDA 10.2 / `sm_72` 可构建的 `llama.cpp` 版本，再上传 `0.5B Q4_K_M` 做最小 ARM CPU / CUDA 推理。
4. 最小烟雾通过后，才进入缓存对照与 10 分钟固定负载测量。

## 6. 机器日志

- `artifacts/logs/2026-12-25/step5-board-recheck-ascend.log`
- `artifacts/logs/2026-12-25/step5-board-recheck-jetson.log`
- `artifacts/logs/2026-12-25/step5-board-recheck-jetson-supplement.log`
- `artifacts/logs/2026-12-25/step5-board-recheck-jetson-power.log`
