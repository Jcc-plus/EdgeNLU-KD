# 14｜USB 连接 Jetson 的只读发现记录

核验时间：2026-12-24 18:01（UTC+08:00）

## 1. 当前结论

本机已识别一台通过 USB Device Mode 连接的 NVIDIA Jetson 设备，USB 网络与 USB 串口均正常枚举。设备已经启动并进入 Linux 登录提示，但尚未完成用户认证，因此还不能确认实际内存容量、完整模块/载板型号、CUDA、TensorRT、功率模式和遥测。

现有证据与 Xavier 级、`t186ref`、L4T R32.5 平台一致，也与之前 TW-T600 规格方向相符；**登录前不把“TW-T600 / 32 GB”写成已实测结论**。

## 2. USB 枚举

| 项目 | 实测 |
| :--- | :--- |
| USB VID/PID | NVIDIA `0955:7020` |
| USB接口 | RNDIS、NCM、USB UART、USB Mass Storage |
| RNDIS主机地址 | `192.168.55.100` |
| Jetson USB地址 | `192.168.55.1` |
| USB串口 | `COM7`，Linux侧 `ttyGS0` |
| USB磁盘 | `F:`，`L4T-README`，约16 MB，只读 |

USB网卡对端ARPH地址和静态IP均可解析；SSH服务端口有响应并返回：

```text
SSH-2.0-OpenSSH_7.6p1 Ubuntu-4ubuntu0.7
```

该设备SSH需要 `publickey,password`，当前常用用户名均未配置本机公钥，不能非交互登录。

## 3. 串口与USB盘证据

COM7只读输出：

```text
Ubuntu 18.04.6 LTS xavier ttyGS0
xavier login:
```

USB只读盘 `F:\version`：

- `nv_tegra_release`：`R32 (release), REVISION: 5.0`，`BOARD: t186ref`；
- `nvidia-l4t-core`：`32.5.0-20210115151051`；
- 模块标识：`2888-0004-400`；
- `plugin-manager` 中包含 `odm-data`、`normal-build`、`no-battery` 等配置。

L4T R32.5属于较旧JetPack代际。登录后必须检查实际Ubuntu/JetPack/CUDA/TensorRT、Python与`llama.cpp`工具链兼容性，不能沿用TW-T600假定版本。

## 4. 认证阻塞

已为这台设备生成专用公钥：

```text
ssh-ed25519 <公钥内容不在公开仓库展示>
SHA256:Mp1tVm4W3VagMU29hkkPfPYZzt8zth8CZn+NzKntE6A
```

下一步二选一：

1. 用户在现有串口/HDMI登录Jetson，把该公钥追加到 `~/.ssh/authorized_keys`，然后告知用户名；
2. 用户告知本机可使用的SSH用户名并用交互式方式输入密码，登录后立即登记上述公钥，不把密码写入日志或配置。

## 5. 获得访问后立即执行

使用现有 [`probe_step0_boards.sh`](../scripts/probe_step0_boards.sh) 的 `twt600` 模式，但先核实实际模块：

- `free -h`、设备树 model/compatible、`/etc/nv_tegra_release`；
- JetPack/L4T、CUDA、cuDNN、TensorRT、`trtexec`、编译器；
- RAM、32 GB eMMC/扩展NVMe、Swap、桌面、频率与温度；
- `nvpmodel -q --verbose`、`tegrastats` 实际字段、功率档与电源轨；
- 核对是否确实为 TW-T600 32 GB，若非则按真实模块修订部署方案。

原始发现日志：`artifacts/logs/2026-12-24/jetson-usb-discovery.log`。
