# 22｜CANN 8.5 升级尝试与兼容性边界

核验时间：2026-12-25 20:09–20:21（UTC+08:00）

## 1. 结论

**CANN 没有成功升级，也没有替换现有 CANN。** 现有板端环境仍是：

| 项目 | 当前值 |
| :--- | :--- |
| 板卡 / NPU | Atlas 200I A2 / Ascend 310B4 |
| 系统 | Ubuntu 22.04.5，Linux 5.10.0+ |
| CANN toolkit | `7.0.RC1` / `7.0.0.5.242` |
| Driver | `23.0.rc3` / `V100R001C13SPC005B246` |
| ACL 验证 | `acl.get_soc_name()` 仍返回 `Ascend310B4`，版本 `(1,7,0,0)` |

## 2. 官方包与隔离安装

已经下载并核对：

- `Ascend-cann-toolkit_8.5.0_linux-aarch64.run`：
  - 1,104,309,667 B
  - SHA-256 `246df0d060d1918ffcde076ba21eebef578d7607b0203c0e055a5e7bc097fdf1`
- `Ascend-cann-310b-ops_8.5.0_linux-aarch64.run`：
  - 867,560,168 B
  - SHA-256 `cf82604d0cc1f6a26b3ef9c605f43c9d2ca0de19b41362ed44f8967d63b1e50e`

两个包在板端重新传输并校验通过，`--info` 与 `--check` 可执行，`--check` 报告压缩包 SHA-256 校验正确。安装前已确认 CANN 8.5 支持 310B ops 包。

## 3. 为什么没有升级成功

### 3.1 驱动兼容性检查

使用隔离路径：

```text
--install --quiet --install-path=/tmp/edge_nlu_cann850/isolated
```

安装器返回：

```text
install failed:check driver compatibility failed.
You can add --force to force install or upgrade the driver
```

说明当前驱动 `23.0.rc3` 不在 CANN 8.5 安装器的兼容范围内。

### 3.2 强制隔离安装仍失败

使用 `--force` 后，`cann-ge-executor` 开始安装，但在 `cann-ge-compiler` 阶段因板端没有 `pip3` 失败：

```text
pip3: command not found
[ERROR] cann-ge-compiler_8.5.0_linux-aarch64.run install failed
```

安装器随后执行了回滚；隔离目录内没有留下可用的 ACL 头文件或库。

### 3.3 系统恢复

安装器在检查前曾把 `/etc/Ascend/ascend_cann_install.info` 备份到时间戳目录；每次失败后已把原文件恢复到：

```text
/etc/Ascend/ascend_cann_install.info
Install_Path=/usr/local/Ascend
```

失败的隔离安装目录已删除。现有 `/usr/local/Ascend/ascend-toolkit/latest` 仍是 7.0.RC1，驱动仍是 23.0.rc3，`acl.get_soc_name()` 仍可返回 `Ascend310B4`。安装器和 `--check` 在 `/var/log/ascend_seclog` 留下安装诊断日志；没有替换系统 CANN 文件。

## 4. 对 llama.cpp CANN 后端的影响

在 CANN 7.0.RC1 下：

- `llama.cpp` commit `9c6a37da` 的 CANN CMake 配置可以通过；
- 自动识别 SOC 为 `Ascend310B4`；
- 编译 `ggml-cann` 失败，缺少：
  - `aclnnop/aclnn_gelu_v2.h`
  - `ACL_INT4` 类型

`llama.cpp` 官方 CANN 文档只列出 **910B / 310P** 为已验证设备，310B4 没有出现在支持矩阵；数据类型支持表列出 FP16、Q4_0、Q8_0，不列 Q4_K_M。即使升级 CANN toolkit，若不同时更新匹配的驱动/固件，仍存在运行时 ABI 不兼容风险。

## 5. 建议的后续路线

1. **不直接强制修改系统 CANN/驱动**：当前板卡的 CANN7、驱动和 ACL 都能正常运行，直接覆盖会带来不可恢复风险。
2. **路线 A：先试旧版 `llama.cpp` CANN 后端**：寻找与 CANN 7 及 310B ACLNN 头文件匹配的历史版本，在独立 `/tmp` 构建；若编译通过，再用 Q4_0 GGUF 测 `-ngl` 和实际 NPU/CPU 回退。
3. **路线 B：原生 `.om`**：需要在主机/云端导出带 KV Cache 的 Qwen ONNX，再用 CANN ATC 编译 `.om`，并以 AscendCL/MindSpore Lite 实现自回归循环；当前仓库只有 MiniRBT 的 ONNX，Qwen 导出与 KV Cache 需要新增工程。
4. 若要正式升级 CANN 8.5，应先在可恢复镜像/备用板上验证匹配的 **CANN toolkit + 310B ops + driver/firmware** 组合，再迁移；不建议在当前唯一可用板上做强制覆盖。

## 6. 机器日志

- `artifacts/logs/2026-12-25/step5-ascend-cann850-upload.log`
- `artifacts/logs/2026-12-25/step5-ascend-cann850-installer-help.log`
- `artifacts/logs/2026-12-25/step5-ascend-cann850-installer-info.log`
- `artifacts/logs/2026-12-25/step5-ascend-cann850-toolkit-install.log`
- `artifacts/logs/2026-12-25/step5-ascend-cann850-restore-system-info.log`
- `artifacts/logs/2026-12-25/step5-ascend-cann850-install-restore.log`
- `artifacts/logs/2026-12-25/step5-ascend-cann850-failed-install-cleanup.log`
- `artifacts/logs/2026-12-25/step5-ascend-llama-cann-configure.log`
- `artifacts/logs/2026-12-25/step5-ascend-llama-cann-build.log`
