# 20｜Step 5 最小烟雾验证：Ascend `.om` 与 Jetson TensorRT

核验时间：2026-12-25 18:13–18:39（UTC+08:00）

> 本次目标是验证现有部署文件能否在真实设备加载并执行一次固定 Dev 样例，不安装依赖、不改系统配置、不修改已有文件。Jetson 的所有实验文件只写入本次新建的 `/tmp/edge_nlu_step5_smoke_jetson_20261225T1820`，日志回传后已删除该临时目录。

## 1. 结论

| 验证项 | 结果 |
| :--- | :--- |
| 昇腾 310B4 加载 `minirbt_h256_fp16.om` | **通过** |
| 昇腾两个固定 Dev 样例的 intent / 有效槽位 argmax | **全部一致** |
| AscendCL 输出有限性、形状、字节数与内存/模型清理 | **通过** |
| Jetson TensorRT 7.1 解析原始静态 ONNX | **失败：`GreaterOrEqual` 不受支持** |
| Jetson TensorRT 7.1 解析第一次兼容改写 | **失败：`Constant` / `elementwiseCheck`** |
| Jetson TensorRT 7.1 解析第二次兼容改写 | **失败：`ConstantOfShape` 子图仍不受支持** |
| Jetson TensorRT engine 产生 | **否** |

因此，昇腾判别式部署已经越过“能加载、能执行、输出一致”的最小门槛；Jetson TensorRT 需要先解决 ONNX 导出兼容性，尚未进入 engine 性能验证。

## 2. 昇腾 310B4：实现与结果

### 2.1 新增运行器

新增 [`deploy_ascend310b/ascendcl_smoke.cpp`](../deploy_ascend310b/ascendcl_smoke.cpp)，使用板端现有 CANN 头文件和 AscendCL 动态库编译；它只做一次固定样例推理：

1. 校验模型有 3 个输入和 2 个输出；
2. 按模型输入名读取 `input_ids`、`attention_mask`、`token_type_ids` 三份 little-endian INT64 raw 文件，各 1536 B；
3. 识别 ATC 改写后的输出后缀，分别保存 44 B 的 `intent_logits.bin` 和 31,488 B 的 `slot_logits.bin`；
4. 显式释放 dataset、data buffer、device memory、模型、context 和 device。

ATC 实际把输出名改写为：

```text
PartitionedCall_/intent_head/Gemm_add_184:0:intent_logits
/slot_head/Add:0:slot_logits
```

运行器已兼容该前缀/后缀形式，不改变模型或 CANN。

### 2.2 固定样例与复现结果

参考输出由记录中保存的主机 ONNX Runtime 1.32.0 FP32 计算；比较脚本以归档中已冻结的 ORT argmax 和本次重算 logits 双重核对。

| 样例 | 推理方式 | 有效长度 | Intent argmax | Slot argmax | 结果 |
| :--- | :--- | ---: | :---: | :---: | :---: |
| `dev_asr_0001` | pyACL 单样本脚本 | 18 | `1 / 1` | `18 / 18` | **通过** |
| `dev_asr_0003` | C++ AscendCL 运行器 | 30 | `2 / 2` | `30 / 30` | **通过** |

`dev_asr_0003` 的数值误差：

- intent：max abs diff `0.004711`，mean abs diff `0.000863`；
- 前 30 个有效槽位：max abs diff `0.037773`，mean abs diff `0.001309`；
- padding 位置不参与 argmax 一致性统计，最大 logits 差 `0.144754`。

这些差异来自 NPU 的 `force_fp16` 执行路径；两个样例的意图与有效槽位 argmax 均未改变。输出均无 NaN/Inf，输出形状分别严格匹配 `[1,11]` 与 `[1,192,41]`。

### 2.3 运行资源

- 推理前后系统可用内存约 2.6 GiB，Swap 使用量始终为 **0 B**；
- NPU 内存占用在运行前后均约 1923–1925 MB（含系统既有占用），无持续增长；
- NPU 电源/温度为约 6.7–6.9 W、41℃，AI Core 使用率在单次短推理窗口内未形成可持续峰值；
- `dev_asr_0001` 的 pyACL `execute` 单次约 9.17 ms；`total_seconds ≈ 1.39 s` 包含进程初始化、模型加载、执行和清理，**不作为正式性能指标**；
- 模型与三个输入在板端的 SHA-256 与本机归档逐项一致。

### 2.4 产物

- `artifacts/step5/smoke/ascend_minirbt_static192_sample0.json`
- `artifacts/step5/smoke/ascend_minirbt_static192_sample0_repeat.json`
- `artifacts/step5/smoke/ascend/dev_asr_0003/comparison.json`
- `artifacts/step5/smoke/ascend/dev_asr_0003/reference/*`
- `artifacts/step5/smoke/ascend/dev_asr_0003/device_output/*`
- `artifacts/logs/2026-12-25/step5-ascend-om-smoke.log`
- `artifacts/logs/2026-12-25/step5-ascend-smoke.log`
- `artifacts/logs/2026-12-25/step5-ascend-smoke-repeat-report-fetch.log`

## 3. Jetson：TensorRT 7.1 兼容性验证

### 3.1 设备与环境边界

- 系统自带 `/usr/src/tensorrt/bin/trtexec`，TensorRT `7.1.3`，CUDA `10.2.89`，GPU `sm_72`；
- 静态输入模型为原归档 `artifacts/step4/deploy/minirbt_h256_static192.onnx`，SHA-256 `02d1411d...6f9ad`；
- 不修改原有 ONNX；派生测试文件只写入新建 `/tmp/edge_nlu_step5_smoke_jetson_20261225T1820`；
- TensorRT 解析均以 FP32 模式尝试，未安装或升级 Jetson 上的任何包。

### 3.2 原始 ONNX

命令：

```bash
/usr/src/tensorrt/bin/trtexec \
  --onnx=minirbt_h256_static192.onnx \
  --saveEngine=minirbt_h256_static192_fp32.engine \
  --workspace=2048 --iterations=1 --warmUp=0 --duration=0
```

TensorRT 7.1 结果：**失败，未生成 engine**。

直接错误：

```text
[TRT] Your ONNX model has been generated with INT64 weights, while TensorRT does not natively support INT64. Attempting to cast down to INT32.
[TRT] (Unnamed Layer* 27) [Constant]: constant weights has count 0 but 1 was expected
[TRT] ModelImporter.cpp:135: No importer registered for op: GreaterOrEqual. Attempting to import as plugin.
[TRT] INVALID_ARGUMENT: getPluginCreator could not find plugin GreaterOrEqual
[TRT] Failed to parse onnx file
```

并伴随：

```text
[TRT] (Unnamed Layer* 27) [Constant]: constant weights has count 0 but 1 was expected
```

### 3.3 临时兼容改写

为区分“只有 `GreaterOrEqual` 不支持”与“整个导出图不兼容”，在主机临时生成两次派生模型，均未覆盖原文件：

1. **compat v1**：把常量 `GreaterOrEqual` 折叠为 bool 常数，删除无用 Constant；ONNX checker 通过。
2. **compat v2**：在 v1 基础上把 56 个标量 float Constant 规范为 `[1]`，再做常量裁剪。ONNX Runtime 单线程对归档中的 5 个固定输入验证：intent 5/5、有效槽位 125/125 argmax 一致；最大 logits 差约 `1.0e-5`。

两次改写的结果仍然是 **TensorRT 7.1 解析失败**。详细日志定位到 `/encoder/ConstantOfShape`→`/encoder/And` 子图，TensorRT 对 PyTorch 2.12 导出的零维 `ConstantOfShape` 形状处理报：

```text
[TRT] (Unnamed Layer* 27) [Constant]: constant weights has count 0 but 1 was expected
ERROR: onnx2trt_utils.cpp:658 ... elementwiseCheck(inputs, binary_op)
```

结论：当前模型并非只差一个 `GreaterOrEqual` 替换，而是包含了 PyTorch 2.12/ONNX 1.24 新导出器生成的静态形状/零维常量结构，超出本机 TensorRT 7.1 的导入约定。继续在 Jetson 上手工改图风险高，也不是当前最小版本兼容路径。

### 3.4 连接与清理

- USB RNDIS 地址会周期性丢失并造成 SSH reset；自动化登录仅用于让构建进程立即启动，TensorRT 进程用 `nohup setsid` 在 `/tmp` 后台运行并从日志读取结果；
- 原模型和所有派生模型的日志均已回传主机；
- 检查 `/home/nvidia` 未发现 TensorRT cache 或 engine 文件；系统包、CUDA、TensorRT、`nvpmodel` 和已有项目文件未改动；
- 本次为 Jetson 创建的临时目录 `/tmp/edge_nlu_step5_smoke_jetson_20261225T1820` 已在确认无进程运行后删除；
- 凭证未写入任何项目日志。

## 4. 下一步决策

Jetson 的下一步不应是升级 JetPack 或改动现有系统，而是生成一个面向 TensorRT 7.1 的兼容 ONNX：

1. 在主机或云端使用较旧的 PyTorch ONNX exporter / opset 11–12，显式导出静态 `[1,192]`；
2. 或在主机侧把 BERT attention-mask 子图改写为简单的 `Unsqueeze`/广播 mask，并用归档 Dev 输入对比输出；
3. 在 Jetson 上仅以 `/tmp` 方式再次运行 `trtexec`，通过后再做 FP16/INT8 engine 与输出一致性；
4. `llama.cpp` 的 CUDA 10.2 / `sm_72` 兼容验证单独进行，不与 ONNX 兼容性混在同一次变更中。

昇腾侧则可以进入下一步：把 C++ smoke 固定样例扩展为批量 Dev 一致性检查，并在正式测时前固定空载、Swap 与进程边界。

## 5. 本次新增/验证产物

- 代码：[`deploy_ascend310b/ascendcl_smoke.cpp`](../deploy_ascend310b/ascendcl_smoke.cpp)
- AscendCL 对比：`artifacts/step5/smoke/ascend/dev_asr_0003/comparison.json`
- TensorRT 原始构建日志：`artifacts/logs/2026-12-25/jetson-trtexec-build-original-remote.log`
- TensorRT 兼容构建日志：`artifacts/logs/2026-12-25/jetson-trtexec-build-compat-v2-verbose-remote.log`
- 派生模型校验：`artifacts/step5/smoke/jetson/compat_v2_onnx_report.json`
- 远程目录清理：`artifacts/logs/2026-12-25/step5-jetson-tmp-cleanup.log`
