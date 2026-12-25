# 11｜Step 2 云端 GPU 环境基线

核验时间：2026-12-24 16:13（UTC+08:00）

## 1. 结论

AutoDL/智川云实例已经通过专用 SSH 密钥连接并完成只读体检。实际 GPU 为完整的 **NVIDIA GeForce RTX 4090，24564 MiB 显存、128 SM、compute capability 8.9**，满足项目单卡 24 GB 训练假设。预热后的 BF16 4096×4096 矩阵乘实测约 142.4 TFLOP/s，未观察到缩水算力。

实例的容器真实配额是 **13 个 CPU 配额、60 GiB 内存**；`lscpu`/`free` 显示的 112 逻辑 CPU、503 GiB 是宿主机视图，不能用于任务规划。容器无 Swap。

## 2. 连接与数据路径

- 本机 SSH 别名：`autodl`。
- 专用 Ed25519 密钥；公钥登记后使用无密码登录，具体本机路径不写入公开仓库。
- 密码仅用于首次建立连接，没有写入仓库、日志或 SSH 配置。
- 远端主机名：`jupyter-1yq6b4e4qbwkvw2h`。
- 系统盘：30 GB overlay，可用约 30 GB。
- 数据盘：实际挂载点为 **`/root/rivermind-data`**，49 GB 可用。
- 原计划假设的 `/root/autodl-tmp` 在该实例不存在，后续所有模型、缓存、虚拟环境和检查点统一放到 `/root/rivermind-data/`。
- 数据盘在释放实例时不保存，退卡前必须下载全部必需产物。

## 3. 硬件与系统

| 项目 | 实测 |
| :--- | :--- |
| 系统 | Ubuntu 22.04.5 LTS，x86_64，内核 5.15.0-94-generic |
| CPU 配额 | cgroup `cpu.max=1300000 100000`，即 13 个 CPU |
| 内存配额 | cgroup `memory.max=64424509440`，即 60 GiB |
| Swap | 无 |
| GPU | NVIDIA GeForce RTX 4090，1 张 |
| 显存 | 24564 MiB；体检时空闲约 24081 MiB |
| GPU 参数 | compute capability 8.9，128 SM，最大功耗 450 W |
| 驱动 | 580.119.02 |

## 4. CUDA 与 Python

| 项目 | 实测 |
| :--- | :--- |
| NVIDIA CUDA Driver 上限 | 13.0 |
| `nvcc` | CUDA 13.0，V13.0.88 |
| Python | `/opt/conda/bin/python`，3.12.13 |
| PyTorch | `2.12.1+cu130` |
| PyTorch CUDA | 13.0 |
| cuDNN | 92000 |
| Triton | 3.7.1 |
| 编译器/构建 | gcc/g++ 11.4、CMake 3.22.1、Ninja、Git 2.34、Make |
| BF16 | `torch.cuda.is_bf16_supported() == True` |

已安装且可导入：`torch`、`triton`。

尚未安装：`transformers`、`datasets`、`accelerate`、`peft`、`flash_attn`、`bitsandbytes`、`safetensors`、`huggingface_hub`、`onnx`、`onnxruntime`、`llama_cpp`。这些包将在数据盘上的隔离环境中按训练需求安装和锁定，不直接用当前裸镜像开始训练。

## 5. GPU 烟雾测试

- BF16 4096×4096 矩阵乘首次执行含初始化耗时，不用于算力判断。
- 预热后 5 次耗时为 0.965–1.007 ms，最佳 0.965 ms。
- 对应 BF16 有效算力约 **142.37 TFLOP/s**。
- 结果形状正确且全部有限，BF16 计算链路可用。

以上是环境与算力健康检查，不是模型性能结果。

## 6. 存储规划

待下载的基础模型权重大致为：

- Qwen2.5-7B-Instruct BF16：约 15 GB；
- Qwen2.5-1.5B-Instruct：约 3 GB；
- Qwen2.5-0.5B-Instruct：约 1 GB。

基础模型合计约 19 GB。49 GB 数据盘可以开始 Step 2，但同时保存 Hugging Face 缓存、训练检查点、教师缓存和 GGUF 会很快接近上限。执行规则：

- 模型、HF 缓存、虚拟环境、检查点和输出全部位于 `/root/rivermind-data/`；
- 只保留当前配置与选定 checkpoint，不保留全部评估副本；
- 下载前核对磁盘，下载后记录 SHA/大小；
- 若 Full SFT 检查点或额外备份接近 35 GB，优先扩容数据盘，不挤压系统盘；
- 退卡前下载模型无关的必需产物并校验，清理可重新下载的缓存。

## 7. 日志

- 原始环境日志：`artifacts/logs/2026-12-24/autodl-step2-baseline.log`。
- 连接建立日志：`artifacts/logs/2026-12-24/autodl-connection-setup.log`。
- 本机无密码登录由 `~/.ssh/config` 的 `autodl` 别名提供。
