# `deploy_tw_t600/`｜TW-T609 / Jetson AGX Xavier 32GB 分支（当前暂停）

**状态：已暂停（未执行正式性能测试）。**

本分支已完成板端环境复检（L4T `32.5.0` / JetPack `4.5`、CUDA `10.2.89`、TensorRT `7.1.3`、32 GB 可见内存、8 档 `nvpmodel`、无 `VDD_*` 电源轨）与 `MiniRBT-H256` 原始/compat v1/v2 ONNX 的 `trtexec` 构建诊断（受阻于 opset-14 与零维常量 `ConstantOfShape → And` 兼容问题）。按当前排期优先收口昇腾 310B4 与 Step 6，后续恢复时从本目录继续：

| 文件 | 说明 |
| :--- | :--- |
| `make_minirbt_trt71_onnx.py` | 面向 TensorRT 7.1 的静态兼容 ONNX 重写脚本（待板端重新验证 `trtexec`） |
| `requirements-trt71-export.txt` | TensorRT 7.1 导出依赖参考 |

详见 [Step 5 双板环境复检](../docs/19_step5_board_preflight.md) 与 [Step 5 最小烟雾结果](../docs/20_step5_smoke_results.md)。
