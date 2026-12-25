# 12｜Step 2 训练环境与基础模型就绪报告

完成时间：2026-12-24 16:52（UTC+08:00）

## 1. 结论

AutoDL/智川云 RTX 4090 已具备 Step 2 运行条件：

- 隔离 Python 环境位于 `/root/rivermind-data/venvs/edge_nlu`；
- 项目 v1 数据与代码已同步到 `/root/rivermind-data/EdgeNLU-KD`，远端重新验证 11,600 条全部通过；
- Qwen2.5-0.5B、1.5B 与 7B Instruct 三个官方模型快照已下载到数据盘，共 37 个文件、约 19 GB，全部按文件 SHA-256 校验；
- 0.5B 和 7B 已完成实际 BF16 加载与短生成；
- FlashAttention-2 未安装，正式训练先用 PyTorch SDPA；该选择记录为明确的工程回退，不伪装成 FlashAttention 实验。

## 2. Python 与训练依赖

隔离环境采用 `python -m venv --system-site-packages`，复用镜像内的 PyTorch/Triton，其余包装在数据盘。精确版本见 [`training/requirements-step2.lock.txt`](../training/requirements-step2.lock.txt)。

核心版本：

| 包 | 版本 |
| :--- | :--- |
| PyTorch | `2.12.1+cu130` |
| Triton | `3.7.1` |
| Transformers | `5.24.1` |
| Tokenizers | `0.23.3` |
| Accelerate | `1.16.0` |
| PEFT | `0.22.0` |
| Datasets | `4.8.5` |
| Safetensors | `0.8.0` |
| Hugging Face Hub | `1.33.0` |
| hf_transfer | `0.1.9` |
| SentencePiece | `0.2.3` |
| pytest | `9.2.0` |

`pip check` 通过，所有核心包均可导入，CUDA 设备仍为 RTX 4090。

### 已记录的安装失败与修正

1. 第一次尝试升级 pip/setuptools 后，pip 26.3.1 的代理路径出现 `PoolKey` 错误，setuptools 84.2 也与镜像 PyTorch 要求的 `<82` 冲突。清空新建虚拟环境，保留镜像 pip 25.0.1 与 setuptools 81.0.0 后安装成功。
2. `flash-attn==2.8.3.post2` 无 CUDA 13/PyTorch 2.12 预编译 wheel。默认源码构建覆盖多套 GPU 架构，停止后改为仅 `sm_89` 重试；仍需 73 个 CUDA 编译单元，在机时成本与 P0 必要性评估后停止。最终未安装 `flash_attn`，PyTorch 未被替换。
3. 初次 pip 重试时 `--force-reinstall` 一度试图拉取 torch 2.16，在安装前终止并确认实际仍为镜像 `2.12.1+cu130`；后续使用 `--no-deps` 避免升级基础运行时。

## 3. 网络与模型来源

实例最初 DNS 解析失败，且没有 `/etc/network_turbo`。通过 SSH 反向 SOCKS 临时通道完成了包查询与部分下载验证，随后诊断出实例公网 TCP 本身可用、DNS 随后恢复；最终模型直连下载，速度明显高于隧道。

ModelScope 是 Qwen 官方发布渠道之一。三个仓库均使用其 API 读取每个文件的路径、大小、文件 revision 和 SHA-256，再通过固定文件 revision 下载。快照元数据保存在各模型目录的 `modelscope_snapshot.json`，下载器为 [`download_modelscope.py`](../training/download_modelscope.py)。

大文件使用 128 MiB 分块、8 路并行和断点续传，合并后校验完整 SHA-256。并发连接出现间歇 DNS 失败时自动重试，没有跳过校验。

## 4. 基础模型

| 模型 | ModelScope 仓库 | 文件数 | 总字节 | 主权重 SHA-256 |
| :--- | :--- | ---: | ---: | :--- |
| Qwen2.5-0.5B-Instruct | `Qwen/Qwen2.5-0.5B-Instruct` | 11 | 999,604,128 | `fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe` |
| Qwen2.5-1.5B-Instruct | `Qwen/Qwen2.5-1.5B-Instruct` | 11 | 3,098,973,449 | `dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee` |
| Qwen2.5-7B-Instruct | `Qwen/Qwen2.5-7B-Instruct` | 15 | 15,242,807,272 | 四个分片哈希见快照 manifest |

7B 四个分片 SHA-256：

- `model-00001-of-00004.safetensors`：`a1333e6293854747c481288ea83b348226af178dd565c49b6f9495ba1966aba7`
- `model-00002-of-00004.safetensors`：`f5d25a2772cb825164a2a2c0fb6d51a87e282abf21e4dd75bc5cfb3cd0ea6185`
- `model-00003-of-00004.safetensors`：`8efdec4c1bc12317ae1a38dc42b595ce777738a64deea3fcb8a0a91381bcdfd5`
- `model-00004-of-00004.safetensors`：`1a72d403cdf0c1ec3cb7f289f17b394a01e64394c2e9b3c0f94dbce3faf879bd`

模型位于：

```text
/root/rivermind-data/models/Qwen2.5-0.5B-Instruct
/root/rivermind-data/models/Qwen2.5-1.5B-Instruct
/root/rivermind-data/models/Qwen2.5-7B-Instruct
```

`--verify-only` 再次重算了全部 37 个文件的大小和 SHA-256，全部通过。数据盘共使用约 19 GB，剩余约 31 GB；Python 环境约 499 MB，项目同步目录约 24 MB。

## 5. BF16 加载与短生成

### 0.5B

- 加载：约 5.1 秒。
- GPU 峰值分配显存：953.7 MB。
- GPU 峰值保留显存：960.0 MB。
- 短生成完成，但输出为 `{"intent":"设置","slot1":"温度"}`，明显不符合 Schema。

这证明加载、聊天模板与生成链路可用，不代表基线准确率；正式结果必须由统一 Dev 评测产生。

### 7B

- 加载：约 9.98 秒。
- 短生成：约 2.40 秒。
- GPU 峰值分配显存：14,543.5 MB。
- GPU 峰值保留显存：14,556.0 MB。
- 输出包含 Markdown 围栏、中文键名和非规范槽位，说明未微调教师直接输出 NLU JSON 仍有明显格式问题，需要后续 SFT。

7B BF16 权重加载有约 9.4 GB 显存余量，适合 24 GB 卡上的 BF16 LoRA + 梯度检查点；全参数微调不在范围内。

## 6. 项目同步

本地生成云同步包 `edge_nlu_v1_cloud_bundle.tar.gz`：

- 大小 3,868,120 字节。
- SHA-256：`afbbd9ea2947e18eac020c03c5fb46a64245c03a0fd12e681cb1ad966f07784d`。
- 远端解压到 `/root/rivermind-data/EdgeNLU-KD`。
- 远端运行 `data_pipeline.validate_dataset` 通过：11,600 条、2,916 个组、5 个数据文件与 5 个 manifest 哈希全部一致。

## 7. 原始日志

- `artifacts/logs/2026-12-24/autodl-step2-baseline.log`
- `artifacts/logs/2026-12-24/autodl-step2-network-check.log`
- `artifacts/logs/2026-12-24/autodl-step2-python-env.log`
- `artifacts/logs/2026-12-24/autodl-step2-python-install.log`（失败）
- `artifacts/logs/2026-12-24/autodl-step2-python-install-retry.log`（成功）
- `artifacts/logs/2026-12-24/autodl-step2-python-verify.log`
- `artifacts/logs/2026-12-24/autodl-step2-flashattn-install.log`（失败/停止）
- `artifacts/logs/2026-12-24/autodl-step2-flashattn-sm89-install.log`（失败/停止）
- `artifacts/logs/2026-12-24/autodl-step2-model-metadata.log`
- `artifacts/logs/2026-12-24/autodl-step2-download-qwen05.log`
- `artifacts/logs/2026-12-24/autodl-step2-download-qwen15.log`
- `artifacts/logs/2026-12-24/autodl-step2-download-qwen7b.log`
- `artifacts/logs/2026-12-24/autodl-step2-models-verify.log`
- `artifacts/logs/2026-12-24/autodl-step2-smoke-qwen05.log`
- `artifacts/logs/2026-12-24/autodl-step2-smoke-qwen7b.log`

## 8. 下一步

实现统一的 Schema 提示、严格输出协议和生成评测入口，在 Dev 上先运行未微调 0.5B 与 1.5B 少样本基线。基线推理配置和预测必须归档；不得读取 Locked Test 做提示开发或选型。
