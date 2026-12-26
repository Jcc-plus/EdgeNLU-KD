# 10｜项目执行日志

本文件按时间追加所有实际执行摘要。历史记录只追加纠正说明，不回写覆盖。

## 日志规则

每个执行环节必须同时留下两份记录：

1. **机器原始日志**：写入 `artifacts/logs/YYYY-MM-DD/<topic>.log`，保留命令、退出码和关键输出。该目录被 Git 忽略，可包含本机路径和公开测试输出。
2. **公开执行摘要**：追加到本文件，记录时间、阶段、目标、实际操作、结果、异常、修改文件、验证、产物与下一步。

额外约束：

- 每项工作只有在代码/文档、验证结果和执行日志都完成后才算完成。
- 失败、配额不足、兼容问题和重试必须记录，不隐藏负结果。
- 不记录密码、令牌、私钥或受限第三方原始文本。
- 原始模型、数据集、日志和大型产物仅保存在 Git 忽略目录；Git 跟踪脱敏摘要与哈希 manifest。
- 提交前检查日志时间、产物路径、退出码和下一步是否一致。

## 2026-12-24 14:57｜Step 0 本机环境盘点

- **阶段**：Step 0。
- **目标**：确认真实本机资源、工具链和 Git 状态。
- **执行**：只读查询 Windows、CPU、内存、GPU、磁盘、Git、Python、uv、WSL、CMake/Ninja/Docker 等；初始化本地 `main` Git 分支。
- **结果**：Lenovo Windows 11、Ryzen 7 H 255、23.31 GiB 内存、AMD 780M、无 CUDA；E 盘可用约 430.9 GB；uv 0.11.13 管理 Python 3.12/3.14；系统 Python 为商店占位入口；原目录无 Git 和代码。
- **修改**：新增 `.gitignore`、`docs/04_execution_log.md`，更新 README 导航；未创建 commit。
- **验证**：环境查询命令成功；WSL 确认未安装；Git 状态为 `main` 无提交。
- **产物**：`docs/04_execution_log.md`。

## 2026-12-24 15:00｜硬件假设修订

- **阶段**：Step 0 设计修正。
- **触发**：用户提供实际 TW-T600 参数，并确认昇腾 310B 可用。
- **决策**：目标硬件由 8 GB Jetson Xavier NX 改为 32 GB TW-T600 Volta 平台；撤销 10/15/20 W 固定档位；记录 32 GB eMMC、40 W 额定值、被动散热和无外接功率计边界。
- **修改**：同步修订 README、目标指标、路线图、技术设计、执行记录和体检脚本。
- **验证**：全局搜索确认旧实验假设仅保留为历史说明；体检脚本通过 Bash 语法检查。
- **下一步**：登录实际板卡读取系统证据。

## 2026-12-24 15:05–15:08｜Step 0 昇腾 310B 体检

- **阶段**：Step 0，昇腾板。
- **连接**：使用既有 SSH 别名 `atlas`；没有记录凭据。
- **执行**：上传只读 `probe_step0_boards.sh`，采集系统、CANN、存储、Swap、温度、功率和已有工具链；完成后删除远程 `/tmp` 临时脚本。
- **结果**：Atlas 200I A2 / Ascend 310B4；Ubuntu 22.04.5；4 核 AArch64；系统内存约 3.43 GiB、可用约 2.5 GiB；NPU 内存 3513 MB；根分区可用约 14 GB；8 GiB Swap 未使用；CANN 7.0.RC1 / 7.0.0.5.242；`atc` 加载 `set_env.sh` 后可用；`npu-smi` 可读功率和温度。
- **异常与处理**：首次脚本出现 `printf --` 兼容问题和无关平台输出，修正为按平台选择后重跑；`atc --version` 不受支持，改用版本文件；`proc-mem` 不受支持，记录限制。
- **验证**：体检日志完整；远程未安装软件、未改系统配置；无 ATC 日志残留。
- **产物**：`docs/05_step0_ascend310b.md`、`artifacts/step0/ascend310b_probe_2026-12-24.txt`。
- **下一步**：TW-T600 体检按用户要求暂缓，利用独立本机路径进入 Step 1。

## 2026-12-24 15:09–15:28｜Step 1 基础底座

- **阶段**：Step 1。
- **目标**：建立 Python 环境、严格评测/统计协议和数据源合规审计。
- **执行**：`uv sync --python 3.12`；实现严格 JSON、Schema、EM、Slot F1、边界 F1、McNemar、Holm 和 Bootstrap；下载并校验 CrossWOZ；核查 RiSAWOZ、SMP、CATSLU、CLUE-NLU 许可。
- **结果**：Python 3.12.13；CrossWOZ Apache-2.0 纳入；RiSAWOZ 数据为 CC BY-NC 4.0；SMP 等因许可/官方条款未闭合排除。
- **异常与处理**：CrossWOZ zip 下载较慢，使用 GitHub raw 和逐文件 SHA-256；发现实际键是 `messages` 且动作顺序为 `[act_type, domain, slot, value]`，写入审计与映射约束。
- **验证**：初始评测测试 61 项、随后 63 项通过；20 条五类假数据端到端完成；Ruff 通过。
- **产物**：`eval/`、`tests/`、`docs/06_step1_data_source_audit.md`、`docs/07_step1_foundation_report.md`、`artifacts/step1/`。

## 2026-12-24 15:28–15:54｜Step 1 数据集 v1 冻结

- **阶段**：Step 1。
- **目标**：固定映射、标注规则、自编数据、分组防泄漏和五套清单。
- **执行**：实现 CrossWOZ 映射、标签 CSV、标注手册、`Select/General` 排除、近重复 LSH、自编 8 类设备意图与 reject/clarify、独立三套 ASR 噪声规则、配额分配、manifest 和独立 validator。
- **关键修正**：初始 ASR 候选因无历史约束只有 75 组，放宽为可携带短历史；首次 Train 差 365 条，扩充自编 set_ac/send_message 词表；发现 CrossWOZ 三值冲突会产生重复 action，改为唯一值笛卡尔展开并补回归测试；移除 synthetic Train 重复追加。
- **结果**：Train 10,000、Dev 500、Locked Test 800、Calibration 200、Stress 100；Locked Test 为 300/150/200/80/70，边界 35/35；所有 Dev/Test 每组一个计分目标；补齐后无跨 Split 近重复泄漏。
- **验证**：`pytest` 91 passed；Ruff 与格式通过；`uv lock --check` 通过；11,600 条记录、5 个数据文件哈希、5 个 manifest 哈希和 11,600 条 manifest 记录重验通过；Dev 500/500、Locked Test 800/800 Oracle EM。
- **产物**：`data_pipeline/`、`data_pipeline/manifests/edge_nlu_v1/`、`docs/08_step1_labeling_manual.md`、`docs/09_step1_dataset_v1_complete.md`、被 Git 忽略的 `artifacts/datasets/edge_nlu_v1/`。

## 2026-12-24 15:56｜建立强制日志制度

- **目标**：用户要求每次执行后留下日志。
- **执行**：将最终验证完整重跑并同时写入机器日志；新增本执行日志和规则；更新 README 与执行状态文档。
- **结果**：所有检查退出码为 0。
- **机器日志**：`artifacts/logs/2026-12-24/step1-final-verification.log`。
- **验证**：91 passed；Ruff/格式/锁文件/dataset validator 全部通过。
- **下一步**：Step 2 需要连接 AutoDL RTX 4090；后续每个云端或板端命令均按本规则记录。

## 2026-12-24 16:09｜AutoDL 实例就绪检查

- **阶段**：Step 2 前置。
- **用户提供**：截图显示 RTX 4090 Lite / 1 卡、系统盘 30 GB、数据盘 50 GB，实例仍处于“镜像拉取中”。
- **执行**：只读检查本机 `~/.ssh/config`、known_hosts、SSH 进程和已建立连接，未尝试登录未就绪实例。
- **结果**：本机仍只有昇腾别名 `atlas`；没有新的 AutoDL SSH 配置或连接。
- **验证**：确认当前无法开始云端体检；没有修改实例或触发计费操作。
- **机器日志**：`artifacts/logs/2026-12-24/autodl-readiness-check.log`。
- **下一步**：等待实例显示“运行中”，从 AutoDL 控制台取得 SSH 登录命令或复制登录指令；配置连接后再执行 GPU、CUDA、PyTorch、磁盘和网络体检。

## 2026-12-24 16:12｜AutoDL SSH 密钥连接

- **阶段**：Step 2 前置。
- **执行**：使用用户提供的运行中实例完成首次登录；生成专用 Ed25519 密钥，将公钥登记到远端，在本机 `~/.ssh/config` 增加无密码别名 `autodl`。
- **结果**：`ssh -o BatchMode=yes autodl` 登录成功，远端主机为 `jupyter-1yq6b4e4qbwkvw2h`。
- **安全**：控制台密码未写入项目文件、SSH 配置或日志；后续不再使用密码登录。
- **机器日志**：`artifacts/logs/2026-12-24/autodl-connection-setup.log`。

## 2026-12-24 16:13｜AutoDL GPU 与环境体检

- **阶段**：Step 2 环境基线。
- **执行**：上传并运行只读 `probe_autodl_env.sh`；补充读取 cgroup CPU/内存限制并运行 BF16 矩阵乘烟雾测试；完成后删除远端临时脚本。
- **结果**：RTX 4090 24564 MiB、128 SM、compute capability 8.9、450 W；容器配额 13 CPU / 60 GiB RAM；数据盘实际为 `/root/rivermind-data`，49 GB 可用；PyTorch 2.12.1+cu130、CUDA 13.0、Python 3.12.13、Triton 3.7.1；BF16 预热后有效算力约 142.37 TFLOP/s。
- **异常/修正**：计划中的 `/root/autodl-tmp` 不存在，改为 `/root/rivermind-data`；镜像缺 transformers/peft/accelerate/flash-attn 等训练依赖，需建立隔离环境后安装；`free/lscpu` 显示宿主机总量，已用 cgroup 核实真实配额。
- **验证**：GPU 可用、BF16 矩阵乘结果有限且形状正确；未安装软件或下载模型。
- **产物**：`docs/11_step2_cloud_environment.md`、`artifacts/logs/2026-12-24/autodl-step2-baseline.log`。
- **下一步**：在数据盘建立 Step 2 隔离 Python 环境，安装并锁定训练依赖，然后同步评测代码与 v1 数据。


## 2026-12-24 19:27–20:00｜Step 3 学生 SFT/KD 代码实现与 GPU Smoke 测试

- **阶段**：Step 3 前置测试（未启动正式 P0 训练，未读取 Locked Test）。
- **目标**：实现 0.5B 学生 LoRA/Full SFT 与 Forward/Reverse/Skew-KL 白盒蒸馏训练及零样本 Dev 评测，完成数值单测、对齐校验和小样本冒烟，实测正式训练耗时。
- **执行**：
  - 新增统一学生训练入口 `training/distill_student.py`（`--mode sft|forward_kl|reverse_kl|skew_kl`，`--finetune-type lora|full`），复用 Step 2–3 共享的 `training/encoding.py`（`encode_sft_example`，prompt_version `teacher_sft_zero_shot_v1`），保证各候选除目标函数与 LoRA/Full 包装外超参、数据编码与采样协议一致。
  - 新增 `training/kd_loss.py`（严格按 `docs/03_technical_design.md` §2.2：教师侧不再重复除温度；Top-64 FP16 + FP32 Tail 拼成 65 桶 log 空间归一化；学生侧全词表 FP32 log_softmax + `log1p(-sum_topk)` 尾桶；`total=(1-α)CE + α·T²·KL`，默认 `T=2.0`、`α=0.5`）。
  - 新增 `training/logits_cache.py`：一次性将 20 个分片（约 130 MiB）载入内存（启动时校验每个分片 SHA-256）；对训练样本的缓存 `target_ids` 做 100% 逐 token 预检；训练每个 micro-batch 再做 `torch.equal(shift_labels[valid_mask], cached_target_ids)` 硬断言。
  - 新增 `training/eval_student_zero_shot.py`：复用教师准入评测协议（贪心解码、`max_new_tokens=128`、左 padding、`run_evaluation`），支持 LoRA adapter 与 Full checkpoint；硬性拒绝任何 `split != "dev"` 行及文件名含 `locked` 的路径。
  - 性能修复（仅改当前 Python 进程，不改 site-packages 文件）：新增 `training/fast_attention.py` 修复 transformers 5.24 + torch 2.12 下 GQA + 4D float mask 触发 SDPA math 回退的问题（显式展开 KV 头并走 cuDNN / mem-efficient / flash 内核）；`StudentTrainer` 只对 `labels != -100` 的有效答案 hidden state 过 `lm_head`（避免为 ~95% prompt token 计算 `[B, L, V]` logits）。
  - 新增 `scripts/run_step3_training.sh`（正式候选入口，默认 `bs=8, ga=2` 有效 batch 16，`epochs=1`，`save_only_model=True` 防止撑满数据盘，训练后自动跑全量 Dev 500 评测）和 `scripts/verify_step3_smoke.sh`。
  - 环境补装：隔离 venv `/root/rivermind-data/venvs/edge_nlu` 补装缺失的纯 Python 测试依赖 `pypinyin`（`tests/test_synthetic_edge.py` 依赖，此前云端未装导致全量 pytest 收集失败）。未改动任何既有 Step 1/2 脚本。
- **结果**：
  - 全量 pytest **116 passed**（含新增 11 项 Step 3 单测；原 105 项无回归）。
  - GPU 数值一致性：`ce_fast == ce_stock_sdpa = 0.65775`（加速 SDPA 与原 stock sdpa 训练 CE 完全一致；与 eager CE=0.66283 的差异属正常 BF16 内核舍入差异）。此前已用 1 个 batch 验证「仅对有效答案过 lm_head」与「整序列过 lm_head 后取掩码」loss 差值为 `0.000000`。
  - 正式 1 万条 1 epoch 训练速度实测推算（32 optimizer steps，有效 batch 16）：
| `lora_sft` | lora / sft | 0.734 s | 7.64 min | 16.39 GiB | N/A（纯 SFT 直接用真值标签） | 1.000（仅 96 条小样本） |
| `full_sft` | full / sft | 0.415 s | 4.33 min | 13.75 GiB | N/A（纯 SFT 直接用真值标签） | 0.990（仅 96 条小样本） |
| `forward_kd` | lora / forward_kl | 0.776 s | 8.08 min | 16.56 GiB | 100% (512 条) | 0.969（仅 96 条小样本） |
| `reverse_kd` | lora / reverse_kl | 0.739 s | 7.70 min | 16.56 GiB | 100% (512 条) | 0.948（仅 96 条小样本） |
  - 全参 Reverse-KL 1 step 附加冒烟通过（峰值分配显存 10.87 GiB，对齐预检 32/32 精确一致）。
  - Dev 评测吞吐（batch_size=32）：约 4.2–8.4 请求/秒，推算全量 500 条 Dev 评测每组约 **1～2 分钟**。
  - Smoke 32 步内学习曲线正常：KD 分支 `kd_loss_raw` 由约 3.7 降至约 0.52–0.60，`ce_loss_raw` 由约 0.92 降至约 0.13–0.17；LoRA/Full SFT train_loss 由高位降至约 0.52–0.54。小样本 96 条 Dev JSON 解析成功率已达 95%–100%（仅作代码通路验证，不作模型选型结论）。
  - Locked Test 防误读负向测试通过：传入 `locked_test.jsonl` 立即以退出码 2 拒绝执行。
- **异常与处理**：
  - 首次全量 pytest 因隔离 venv 缺 `pypinyin` 收集失败 -> 补装后 116 全过。
  - 首轮 smoke 显存高达 20.5–21 GiB、单步 1.1–1.5s -> 定位为 SDPA math 回退 + 全序列 `lm_head` 浪费，修复后单步降至 0.42–0.78s、峰值分配显存降至 13.8–16.6 GiB（最长样本宽度下仍有充足余量）。
  - 测试期间（UTC 11:27:40–11:46:51）服务器被外部 SSH 密码暴破入侵并植入内存盘挖矿木马；经核查木马在 GPU 有负载时亦持续运行（`GUARD_YIELD` 计数为 0），但第一轮 smoke 并未出现连接或文件篡改。已完成应急处置与 SSH 加固，随后在无木马干净 GPU 上完整重跑本 smoke（上表数据均来自干净重跑）。详见下一条脱敏后的安全处置日志。
- **验证**：`tests/test_step3_kd.py` 11 项通过；全量 `pytest tests/` 116 项通过；5 组训练 smoke 全部退出码 0；三组 KD 的 `verified_samples` 分别为 512/512、512/512、32/32 且 `all_target_ids_exact_match=true`；4 组 LoRA/Full checkpoint 均通过落盘重载和 Dev 96 条生成评测。
- **产物**：
  - 日志：`artifacts/logs/2026-12-24/step3-smoke-verification.log`；各 smoke 运行目录 `/root/rivermind-data/runs/step3_smoke/`。
  - 新增文件 SHA-256：
  - `training/kd_loss.py`: `8961ea24a133dc8bf96641f0babf0aa619cca70cb41a7b13cf36162bebca1c13`
  - `training/logits_cache.py`: `ffc90b7a23880974702cbe81505b191316683a0c519a78393ebfc762d0020af9`
  - `training/fast_attention.py`: `c96446c464057c6a227658882c13bc0ed1441755955272328b1ee952b4263796`
  - `training/distill_student.py`: `a7e59e91f5fc40a3eae9563f2311e0e9a5d7f2825e3f2a7967fb390cc502a390`
  - `training/eval_student_zero_shot.py`: `efdf578122176640bd989bc30bd33c6952d4eb9c8de11e95de9e66619e3f0e0f`
  - `tests/test_step3_kd.py`: `06c35ccbb5c8d5bc2c99a25f11961a46be77750e5dfd99039654549e5e71a9df`
  - `scripts/run_step3_training.sh`: `62e439e9f999a40685eed8beeedc5c2397c469d34be55c9682b56b2a7ceda745`
  - `scripts/verify_step3_smoke.sh`: `f9dc722f171bf878d2e43f022fc48b8d801d89b8bbda7a06051272c44ce7366e`
- **下一步**：待用户确认正式候选微调方式（当前 `run_step3_training.sh` 默认 KD 使用 LoRA；Full KD 代码已冒烟支持，若需 Full KD 可通过 `--finetune-type full` 运行）及 epoch/lr 后，再启动 4 组 P0 正式训练与 Dev 选型；随后只从 Train 错例构造 SimPO 偏好对。

## 2026-12-24 19:27–20:00｜安全事件应急处置：SSH 暴破入侵挖矿木马清理与加固

- **事件**：UTC 11:27:40 外部攻击者经平台公网 SSH 映射端点对 `root` 密码暴力破解成功后登录。攻击者在 `/dev/shm/.gr/` 部署挖矿程序、守护脚本和 SSH 隧道脚本，并连接外部矿池；挖矿在 GPU 空闲时占用 100% 算力（448W，87°C）。
- **处置**：
  - 在云端受控目录备份完整木马样本、进程列表、网络连接、`authorized_keys` 和 `last` 记录。
  - 终止全部挖矿、守护、隧道进程（PID 19279、19281、19293、19297、19299），字节数/文件数核对一致后将 `/dev/shm/.gr` 从内存盘移除。复查 14 分钟无进程复活、无外部反弹连接，GPU 恢复 0%、0 MiB、27°C。
- **排查结论（只读核验）**：
  - `authorized_keys`（原用户密钥）未被加塞或修改，服务器上无私钥文件；未发现启动脚本、shell 配置、定时任务、动态链接预加载或账户数据库后门。
  - 完整性核验：教师 `adapter_config.json` SHA-256 与准入报告一致；`train.jsonl` / `dev.jsonl` SHA-256 与冻结清单一致；20 个教师缓存分片入侵后 SHA-256 全部通过；仓库原有代码文件零改动。判定为非持久化内存盘挖矿投递。
- **加固（已实测）**：
  - `/etc/ssh/sshd_config.d/99-security-hardening.conf`：设置 `PasswordAuthentication no`、`KbdInteractiveAuthentication no`、`PermitRootLogin prohibit-password`、`PubkeyAuthentication yes`、`MaxAuthTries 3`，`sshd -t` 校验通过后 SIGHUP 平滑重载 sshd（`sshd -T` 确认生效）。
  - 为临时运维会话生成专用 Ed25519 密钥并追加公钥到 `authorized_keys`，实测全新连接成功；事后移除临时公钥并保留用户原有公钥。
  - 重置 `root` 为随机强密码并限制文件权限，避免密码哈希离线爆破风险波及本地控制台或复用场景；凭据不写入项目。
- **残余风险与建议**：攻击者曾获得约 19 分钟容器内 root 权限，理论上可读取容器内数据或尝试向外发起连接（木马外联隧道已切断）；不能排除更隐蔽非持久化内存残留。最稳妥方案仍是后续在完成关键权重/数据备份后，在平台后台重装/重置实例或重置凭据并开启防火墙白名单，并向平台客服报备公网 SSH 端口被暴破一事。Code Server（8080）与 JupyterLab（8888）仍保持原样运行以便用户网页访问，其登录凭据安全建议用户在平台控制台另行确认。

## 2026-12-24 20:09–2026-12-25 01:41｜同步备份、Step 3 代码审查修复与 4 组 P0 正式训练完成

- **阶段**：Step 2 备份 + Step 3 代码审查 + Step 3 P0 训练与 Dev 选型。
- **同步与备份**：
  - 拉回 Step 3 8 个代码/脚本文件、更新后的本日志及 `step3-smoke-verification.log`（`step3_code_sync.tar.gz`，SHA-256 `8e4f42b5...26ff2c` 一致）；
  - 拉回 Step 2 备份 `step2_weights_and_kd_backup.tar.gz`（279 MB，SHA-256 `cb1097a2...c1e4` 一致），解压 33 文件 / 372.9 MiB 至 `artifacts/step2/backup/`（教师 `final_adapter`、20 个 KD 分片与清单、MiniRBT 最佳权重与正式 ONNX）。
- **代码审查与修复**：
  - 修复 `training/fast_attention.py` 第 63 行潜在 `NameError`（未定义 `_ORIG_SDP_ATTENTION_FORWARD` 改为 `ORIGINAL_SDP_ATTENTION_FORWARD`，为空回退 `_stock_sdpa_forward`）并同步远端；
  - 修复 `tests/test_step3_kd.py` 顶层裸 `import torch`（改为 `pytest.importorskip("torch")`）以兼容本机无 CUDA 环境，清理死代码与 `E741`；全仓库 35 个文件通过 `ruff check` 与 `ruff format --check`；
  - 本机 `pytest` 103 passed, 3 skipped；远端训练前闸门 `pytest` **116 passed in 24.97s**。
- **Step 3 P0 正式运行（`scripts/run_step3_p0_suite.sh`，1 epoch，`bs=8, ga=2`，Dev n=500）**：
  - `student_05b_full_sft_v1`：EM **65.40%**（327）、Slot F1 **82.91%**、JSON 99.4% / Schema 99.2%、训练 232.7 s、峰值分配 14.04 GiB；
  - `student_05b_lora_sft_v1` **[Best SFT]**：EM **65.60%**（328）、Slot F1 **82.35%**、JSON 100.0% / Schema 99.8%、训练 423.7 s、峰值分配 17.18 GiB；
  - `student_05b_forward_kl_kd_v1`：EM **66.40%**（332）、Slot F1 **82.45%**、OOD **16.67%**、JSON/Schema **100.0%**、对齐 10,000/10,000、训练 438.3 s、峰值分配 17.32 GiB；
  - `student_05b_reverse_kl_kd_v1` **[Best KD]**：EM **67.80%**（339）、ID **71.88%**、OOD **25.00%**、Slot F1 **83.65%**、JSON/Schema **100.0%**、对齐 10,000/10,000、训练 427.7 s、峰值分配 17.32 GiB。
- **Dev 配对统计与误差分析**（10k Bootstrap，seed=`20261224`，仅选型/诊断口径）：
  - `reverse_kd vs lora_sft`：`+2.20 pp`（`[+0.80, +4.00]`，`b=14, c=3`，`p=0.01273`）；`reverse_kd vs full_sft`：`+2.40 pp`（`p=0.00754`）；`reverse_kd vs forward_kd`：`+1.40 pp`（`p=0.1185`）；`reverse_kd vs 1.5B_base`：`+55.60 pp`（`p=2.82e-55`）；`reverse_kd vs 7B_teacher`：`-9.60 pp`（`b=2, c=50`）。
  - 核心发现：所有 4 个 0.5B 模型 `Clarify F1 = 0.00%`（0/20，Train 仅 24 条 = 0.24%）；`reverse_kd` 把 8 条 `clarify` 误判为 `reject`（其余 12 条落入普通设备意图），导致 `Reject F1` 从 `88.37%` 降至 `76.00%`（`reject` 召回仍为 95%）。
- **SSH 恢复备注**：`21:17` 检查时曾因本机公钥不在 `authorized_keys` 返回 `Permission denied (publickey)`，密码登录按加固策略已禁用（用户聊天发来的密码未回显或记录）；用户补回公钥后于 `01:39` 恢复连接，GPU 空闲（`0%`、`0 MiB`、`13.06 W`、`24°C`），数据盘剩 24 GB。
- **产物**：`docs/15_step3_p0_dev_results.md`、`artifacts/step3/runs/`、`artifacts/step3/dev_p0_paired_comparisons.json`、`artifacts/step3/backup/`。
- **下一步**：基于 `reverse_kd` 在 Train 上挖掘错例构造偏好对，实现并运行 **Best KD + SimPO**（P0），在 Dev 选定量化母版。

## 2026-12-25 01:44–01:51｜本机/云端全面审计对齐与自动关机实测

- **盘点与对齐**：全仓库 42 个 `.py` 通过 `ruff check` 与 `ruff format --check`；`uv lock --check`、`validate_dataset`（11,600 条 / 5+5 哈希）与敏感信息扫描通过；补记云端 `pypinyin==0.56.0` 至 `training/requirements-step2.lock.txt`；更新 `README.md`；同步 `README.md`、`docs/10–15`、`tests/test_step3_kd.py`、`requirements-step2.lock.txt` 到云端（云端 `test_step3_kd.py` 11 passed），实现本机/云端代码、脚本、锁文件与文档 SHA-256 一致。
- **安全状态**：云端 `/dev/shm` 为空、`authorized_keys` 仅剩 1 行（临时公钥已移除）。
- **关机实测**：用户要求测试容器内关机能力。在确认无训练进程后执行 `/usr/bin/shutdown`，返回 `SHUTDOWN_RC=0`；15 秒后探测 SSH 返回连接关闭，确认容器已关机（计费状态仍需用户在控制台复核）。
- **后续**：下次开机跑 `MiniRBT` 30 epoch + `SimPO` + Step 4 时，可按“训练校验 → 回传本机并核对 SHA-256 → 自动 `/usr/bin/shutdown`”闭环执行。

## 2026-12-24 21:26–21:32｜服务器登录与最新归档结果复核

- **目标**：登录云端查看最新结果，并尝试用户提供的8088端口转发。
- **登录结果**：平台 SSH 映射端点可达，但新实例只接受 publickey；当时本机公钥被拒绝，密码也在认证前被拒绝。8088 隧道未建立；未读取云端实时进程。
- **本地归档复核**：检查了19:01–20:12已备份的教师准入、MiniRBT、完整教师缓存和Step 3 smoke结果。
- **教师**：1轮、10,000条，训练3,584秒；Dev EM 387/500（77.4%）、ID EM 76.95%、Slot F1 89.49%、JSON/Schema合法率100%；准入三项全部通过。
- **MiniRBT**：支持子集100条上Intent Acc 98%、Slot token F1 80%、规范化EM 16/100；严格统一JSON合法仅17/100，说明BIO序列转统一Schema仍是瓶颈。
- **教师缓存**：20分片、10,000样本、343,391 token、135,494,752字节，完整性验证通过。
- **学生训练**：当前只有Step 3 smoke，无正式P0候选训练或正式Dev结果。
- **日志**：`artifacts/logs/2026-12-24/server-login-result-check.log`。
- **安全提示**：服务器曾遭root密码暴破及内存木马；当前公网SSH持续受攻击。重置实例/凭据前不应继续使用弱密码或重新开放密码登录。

## 2026-12-25 02:04–10:18｜Step 3B、Step 4 全链路完成、18/18 校验与云端自动关机

- **阶段**：Step 3B（MiniRBT 收敛 + SimPO + 母版合并）、Step 4（量化、`imatrix`、QAT、GBNF、Ascend `.om`、冻结清单、Locked Test `n=800` 唯一终评）、本机备份校验与关机。
- **云端清理**：删除旧 smoke/无效 run、教师中间 checkpoints 与已备份 release tarballs，`/root/rivermind-data` 释放约 5 GB（29 GB 可用）。
- **MiniRBT 30 轮重训与双 ONNX/Ascend `.om`**：
  - `dev_minirbt_h256_e30`（CUDA、`bs=32, lr=5e-4, 30 epoch`）：Dev 支持子集（`n=100`）严格 EM **75.00%**（+59.0 pp vs `v2` 16.0%）、Slot Micro-F1 **85.53%**（ID EM **81.58%**、多轮 **83.33%**、ASR **25.00%**）。
  - 导出动态 `minirbt_h256.onnx`（41.3 MB，max diff `1.98e-5`）与静态 `minirbt_h256_static192.onnx`（41.3 MB，max diff `2.00e-4`），ORT argmax 匹配率均 **100%**。
  - x86 CANN `7.0.RC1`（`/tmp/cann_py39` + `runtime/lib64/stub/x86_64`）交叉编译 `minirbt_h256_fp16.om`（21.2 MB，`Ascend310B4`, `force_fp16`, SHA-256 `16f244bcd52b36197d1f450077793c7852bf2d76ab66f07d4840dc78c12d651f`）一次成功。
- **SimPO 挖掘与三轮消融（Train-only / Dev 选型）**：
  - 挖掘 `reverse_kd` 全量 Train 10,000 条（`train_em=90.70%`）获 **`930`** 条真实错例（含 `clarify` 27/27、`reject` 4/44、`action` 476、`multi` 423）。
  - `simpo_v1`（`lr=2e-5, e=2, sft_w=0.1, bo=1`）：Dev EM **30.00%**（似然位移 + `clarify` 坍缩）；
  - `simpo_v2`（`lr=5e-6, e=1, sft_w=1.0, bo=4`）：Dev EM **76.40%**（修复位移，但 `bo=4` 吞掉全部 `reject`）；
  - `simpo_v3`（`lr=5e-6, e=1, sft_w=1.0, bo=1`）：Dev EM **79.80%**（`ID 89.06%`, `ASR 83.75%`, `OOD 33.33%`, `Reject F1 85.71%`, `Clarify F1 66.67%`）→ **选为 `0.5B Best` 母版**。
  - FP32 合并并存 BF16 至 `mother_05b_best_merged`，16/16 Dev 贪婪输出 100% 一致。
- **`llama.cpp`、GGUF、`Q4_0-QAT` 与重大排查**：
  - 本机用 `git -c http.sslBackend=openssl` 克隆 `llama.cpp`（commit `9c6a37dab2ee86d34a054ec69a984fc26c108d56`），上传云端以 CUDA 13.0 `sm_89` 编译成功；通过 `.pth` 挂载 `gguf-py`。
  - 导出全部 9 个 GGUF 与 `imatrix.dat`；`fake_quant_q4_0` 与真实 `05b_best_q4_0.gguf`（168 个 `Q4_0` 线性层）3 层 952 万元素校验 **`exact_match=1.0, max_abs_diff=0.0`**。
  - **关键发现**：`Qwen2.5-0.5B/1.5B-Instruct/generation_config.json` 自带 `"repetition_penalty": 1.1`（`7B` 为 `1.05`），导致 `transformers` 在 `do_sample=False` 时惩罚 JSON 符号 token（产生 PyTorch `79.80%` vs `llama.cpp` `77.80%` 的 `2.00 pp` 假偏差）。显式锁定 `repetition_penalty=1.0` 后，PyTorch BF16 **`simpo_v3`（77.80%）** 与 GGUF FP16 **`05b_best_f16`（77.80%）** 偏差归零（`0.00 pp`）。
  - QAT 首轮 `lr=1e-5, 200 步` 导致 `matched_fp16_ctrl` 掉至 `69.40%`；温和重跑（`100 步, lr=1.5e-6`）后 `Q4_0-QAT → Q4_0` Dev EM **74.80%**（vs `RTN` `73.80%`、`matched→Q4_0` `74.20%`）。
  - Best Q4 胜出者：`Q4_K_M + imatrix`（379.4 MB，Dev **77.80%**，较 FP16 零掉点）。
  - GBNF Dev 准入：`Best Q4 + GBNF` 与 `Q4_K_M + GBNF` 各出现 `PF=2`（`dev_multi_0002/0041` 重复 JSON 键，上下文无关语法无法阻止），严格按 `PF==0` 规则标为**未启用**。
- **冻结与 Locked Test（`n=800`）唯一终评（`2026-12-24T19:58:29Z` 完成）**：
  - 写入 `results/frozen_runs.json` 并运行 18 个唯一配置（表 1×9 + 表 2×9）；本机离线重跑 `compare_runs` 与 `summarize_step4_tables` **比特级 100% 复现**。
  - 关键结果：`7B Teacher` **79.00%**；`MiniRBT` 支持子集(`n=143`) ID EM **88.76%** / Slot F1 **95.74%**；`0.5B base` **1.88%**；`1.5B base` **11.00%**；`LoRA SFT` **64.75%**；`Full SFT` **64.75%**；`Forward-KL` **65.50%**；`Reverse-KL` **64.75%**；**`KD + SimPO v3` 72.12%**（ID **94.33%**, ASR **88.50%**, MT **46.00%**, OOD **0.00%**, Clarify F1 **75.32%**）；`FP16 GGUF` **72.12%**；`Q8_0` **71.75%**；`Q4_K_M` **71.38%**；**`Q4_K_M + imatrix` 72.38%**；`Q4_0 RTN` **67.62%**；`Q4_0-QAT` **67.75%**；`1.5B Q4_K_M` **5.88%**。
  - 四组预注册确认性检验（Holm α=0.05，10k 组 Bootstrap）：`best_kd_vs_best_sft` `+0.00 pp`（`p=1`）；**`kd_simpo_vs_best_kd` `+7.37 pp`（`[+3.62, +11.12]`, Holm `p=0.000655`, 正向显著）**；`q4_0_qat_vs_q4_0_ptq` `+0.12 pp`（`p=1`）；`q4_k_m_imatrix_vs_q4_k_m` `+1.00 pp`（Holm `p=0.874`）。
- **事故复盘**：昨晚 03:25 启动 `LT_PID=410806` 后漏设定时唤醒，导致服务器在 Locked Test 于 03:58 跑完后空转至用户早间手动关机。早间重新以无卡模式开机、恢复公钥后完成全部拉取。
- **备份校验与关机**：`artifacts/step4/backup_sha256_verified.json` 核验 **18/18 文件 SHA-256 全部通过**（含 7 个 GGUF、`imatrix.dat`、双 ONNX、`minirbt_h256_fp16.om`、冻结清单与全部报告日志）。校验完成后立即执行 `/usr/bin/shutdown`（exit `0`），20 秒后探测 `ssh autodl` 返回 `Connection closed`（exit `255`），确认关机。
- **产物**：`results/frozen_runs.json`、`docs/16_step3_simpo_and_mother_selection.md`、`docs/17_step4_quantization_and_locked_test_results.md`、`artifacts/step3/backup/`、`artifacts/step4/deploy/`、`artifacts/step4/dev_quant/`、`artifacts/step4/locked_test/`、`artifacts/logs/2026-12-25/`、`artifacts/step4/backup_sha256_verified.json`。
- **下一步**：进入 Step 5，在昇腾 310B4 与 TW-T600 双板上实测表 3 延迟、内存与能耗。

## 2026-12-25 10:54–10:58｜当前项目进度复核

- **阶段**：全项目只读进度审计；未启动训练、量化、板端负载或 Locked Test 推理。
- **实际进度**：Step 1 数据与评测、Step 2 教师/基线/缓存、Step 3 SFT/KD/SimPO、Step 4 量化/冻结/Locked Test 单次终评均已有本地归档；项目已到 **Step 5 入口**，但 Step 5 双板部署测量和 Step 6 图表/交付尚未开始。
- **本机复验**：`pytest` **111 passed, 5 skipped**（本机无 Torch，PyTorch 分支按测试设计跳过）；`ruff check .` 与 `uv lock --check` 通过；数据集 validator 复验 11,600 条、5 个数据哈希、5 个 manifest 哈希和 11,600 条 manifest 记录全部通过。首次直接执行 validator 因未以模块方式运行而报 `ModuleNotFoundError`，改用 `python -m data_pipeline.validate_dataset` 后通过；这是检查命令路径错误，不是数据失败。
- **产物复验**：重新计算 `artifacts/step4/backup_sha256_verified.json` 中 18 个本地文件，**18/18 匹配**；表 1/2 离线重生成 JSON 与 Markdown 均与原归档逐字节一致；四组确认性统计的差值、CI、McNemar、Holm 与显著性字段全部与原归档一致（新 JSON 仅 `pair_spec` 元数据路径不同）。
- **当前设备状态**：本机探测昇腾 `192.168.137.100:22` 超时；未发现 Jetson USB RNDIS 网卡，`192.168.55.1` 不可达，也无已建立 SSH 连接。故两块板此刻均离线，不能立即开始板端实测。Last known AutoDL state remains shutdown; platform billing status still needs manual confirmation.
- **发现的缺口/不一致**：
  - Step 0 的 TW-T600/Jetson 尚未认证，厂商标称 32 GB 参数不能当作实测结果；L4T R32.5、CUDA、TensorRT、功率模式、遥测与散热均待核验。
  - 现有 Ascend 部署产物只有 `minirbt_h256_fp16.om`；路线图/目标表写有 `FP16 / AMCT INT8`，但未发现 AMCT INT8 `.om` 产物或执行记录，需确认 INT8 是否属于本轮 P0 或单独补验。跨编译成功也不能替代板端加载运行与精度一致性检查。
  - `docs/17_step4_quantization_and_locked_test_results.md` 第 5 行的 Locked Test SHA-256 写错；数据文件、`results/frozen_runs.json`、18 组预测索引及实际哈希均为 `dfe4342653c30097101c47e8be496d53a025d189e9b0fc8b6e14f61d59c1a9f1`，本次未改动报告正文。
  - 路线图和旧执行记录中的阶段/排期字段未随实际完成情况同步；真实增量状态以本日志和第 11–17 号报告为准。
  - 本地 Git 在 `main` 分支仍是 0 次提交、无 remote，正文与代码均未受版本控制；大型模型/数据仍按规则被忽略。
- **风险**：AutoDL 曾遭 root 公网暴破并获得约 19 分钟权限，虽已清理加固、校验 18/18 备份并关机，后续若重启应先重建/重置实例、轮换凭据并复核计费。已消费的 Locked Test 不得再用于调参或重选母版。
- **机器日志**：`artifacts/logs/2026-12-25/progress-check.log`。
- **下一步**：等待用户重新连接昇腾和 USB Jetson；随后从 Step 5 前置体检开始，先补齐 TW-T600 实际环境并确认 Ascend `.om`/NPU 或 CPU 路线的首个最小烟雾测试，再进入正式测量。

## 2026-12-25 10:58–10:59｜GitHub 发布前预检

- **目标**：判断能否把这套项目直接提交到 GitHub，并检查本地 Git、认证、忽略规则和敏感信息。
- **Git 状态**：本地 `main` 无任何提交、无 remote，提交者姓名和邮箱均未配置。
- **GitHub 认证**：`gh` CLI 未安装；Git Credential Manager 存在，但没有已登记的 GitHub 账户；环境变量中也无 GitHub token。后续需要目标仓库信息、提交邮箱及一次 GitHub 登录/授权，或由用户提供已有仓库地址。
- **文件范围**：当前未忽略的候选文件 113 个，最大文件约 6.3 MB；`.gitignore` 已排除 `artifacts/`、模型权重、Checkpoint、GGUF/ONNX/OM、虚拟环境、缓存和 `.env`。
- **敏感扫描**：未发现私钥块、GitHub token 或明文密码赋值；未找到凭据类文件名。但 `docs/10_execution_log.md` 含云端公网地址、端口、IP 和安全事件供应商细节，适合保留在私有仓库，公开仓库发布前应脱敏。
- **建议**：当前项目尚缺 Step 5/6，优先创建私有仓库；若要公开，则先脱敏事故环境信息并修正已发现的 Step 4 报告哈希笔误。
- **机器日志**：`artifacts/logs/2026-12-25/github-publish-preflight.log`。

## 2026-12-25 18:04–18:07｜Step 5 双板重新连接与环境复检

- **阶段**：Step 5 前置检查；只读系统/工具链检查，未安装软件、未跑模型推理或压测。
- **昇腾**：`atlas` 直连恢复；实测 Atlas 200I A2 / Ascend 310B4、4 核、Ubuntu 22.04.5、系统内存 3.4 GiB（可用 2.6 GiB）、NPU 内存 3513 MB、根分区剩余 14 GB、8 GiB Swap 未使用；CANN `7.0.RC1` / `7.0.0.5.242` 与 `atc` 正常；NPU 健康且空载约 6.8–6.9 W、41℃、AI Core 0%、NPU 内存占用 44%。可直接进入 `.om` 最小加载验证。
- **Jetson 连接**：USB RNDIS/NCM、串口和 SSH 已上线；RNDIS 地址会短暂丢失后恢复，本次通过显式绑定源地址完成登录。密码仅为交互认证，未写入日志。
- **Jetson 硬件**：设备树型号 `Jetson-AGX-T609-GMSL2-SENYUN`，兼容 `nvidia,galen` / `jetson-xavier` / `tegra194`；`jetson_release` 报 AGX Xavier `[16GB]`、Module P2888-0001、GPU `sm_72`，启动配置 TNSPEC 为 `2888-400-0004`，而内核 `MemTotal` 为 32,695,256 kB（约 31.18 GiB）且 `free -h` 报 31 GiB。保留 16 GB 软件标识与 32 GB 实测内存的冲突，按实测写报告，不在软件层断言厂商型号字符串。
- **Jetson 环境**：JetPack 4.5 / L4T 32.5.0、Ubuntu 18.04.6、8 核 Carmel、CUDA 10.2.89、cuDNN 8.0.0.180、TensorRT 7.1.3.0、Python 3.6.9、GCC 7.5、CMake 3.10.2；477 GB NVMe 根分区可用约 324 GB，eMMC 可用约 7.5 GB；`trtexec` 与 Python TensorRT 可导入；未安装 ONNX/ONNX Runtime/PyTorch。
- **Jetson 模式与遥测**：当前 `MODE_30W_ALL`，共支持 `MAXN`、10W、15W、30W_ALL/6CORE/4CORE/2CORE、15W_DESKTOP 八档；GPU `sm_72`，硬件频率最高 1377 MHz，但 30W_ALL 上限约 905 MHz。`tegrastats` 可读温度与内存，当前无 `VDD_*` 电源轨；INA3221 节点存在但未暴露 hwmon 字段，因此现有权限下无法计算能耗。`PMIC@100C` 与其余 25.5–27.5℃ 不一致，按可疑哨兵值记录。
- **风险评估**：Jetson 的 CUDA 10.2 / TensorRT 7.1 / GCC 7.5 可能不兼容 Step 4 在 CUDA 13 上构建的 `llama.cpp` 及 opset-14 ONNX；需先做 `.om`/TensorRT/`llama.cpp` 三个最小烟雾验证，再进入缓存和正式测量。
- **产物**：`docs/19_step5_board_preflight.md`、`artifacts/logs/2026-12-25/step5-board-recheck-ascend.log`、`artifacts/logs/2026-12-25/step5-board-recheck-jetson.log`、`artifacts/logs/2026-12-25/step5-board-recheck-jetson-supplement.log`、`artifacts/logs/2026-12-25/step5-board-recheck-jetson-power.log`。
- **文档同步**：保留用户已加入的浓缩日志内容，仅更新其中过时的 Step 0、公开仓库与 Step 5 状态，并在 README 增加本报告入口；未创建新的 commit/push。

## 2026-12-25 18:13–18:39｜Step 5 最小烟雾：Ascend `.om` 通过，Jetson TensorRT 7.1 兼容性受阻

- **范围与安全**：只做板端最小烟雾。昇腾所有临时文件放在专用 `/tmp`，Jetson 仅在新建 `/tmp/edge_nlu_step5_smoke_jetson_20261225T1820` 目录写入，日志回传后删除；未安装软件、未改 CUDA/TensorRT/JetPack/nvpmodel、未覆盖原有模型或项目文件；Jetson 密码未写入项目日志。
- **昇腾实现**：新增 `deploy_ascend310b/ascendcl_smoke.cpp`，在板上以现有 CANN 头文件/库编译，按模型输入名构造 3×1536 B 输入，输出规范化保存 44 B intent logits 与 31,488 B slot logits；ATC 实际输出名带前缀，运行器已适配。编译使用 `-Wall -Wextra -Wpedantic` 无警告。
- **昇腾运行**：
  - `dev_asr_0001` 由 pyACL 运行，intent argmax `1/1`、槽位 `18/18`，一次直接 `execute` 约 9.17 ms；重复运行结果一致，`total≈1.38–1.39 s` 为进程全生命周期，不作为正式性能。
  - `dev_asr_0003` 由 C++ AscendCL 运行，模型加载成功，intent argmax `2/2`、有效槽位 `30/30`，输出全部有限；intent max/mean abs diff 为 `0.004711 / 0.000863`，有效槽位 max/mean abs diff 为 `0.037773 / 0.001309`。
  - 运行前后 Swap 均为 0 B，NPU 内存约 1923–1925 MB，NPU 6.7–6.9 W / 41℃，无 ACL 错误；两次运行结果与本地 ONNX Runtime 参考一致。
- **Jetson TensorRT 原始模型**：运行系统自带 `trtexec`（TensorRT 7.1.3 / CUDA 10.2 / `sm_72`）。原始静态 ONNX（SHA-256 `02d1411d...6f9ad`）解析失败，`GreaterOrEqual` 无 importer，同时报 `(Unnamed Layer* 27) [Constant]: constant weights has count 0 but 1 was expected`；未生成 engine。
- **Jetson 兼容尝试**：在主机临时生成 compat v1（折叠常量 `GreaterOrEqual`）和 compat v2（再把 56 个 zero-D float Constant 规范为 `[1]`）；v2 通过 ONNX checker，ONNX Runtime 对归档 5 个固定输入验证 intent 5/5、槽位 125/125 argmax 一致，最大差异约 `1e-5`。但 TensorRT 7.1 仍在 `/encoder/ConstantOfShape`→`/encoder/And` 的零维常量形状处理上失败，说明仅修一个算子不够。
- **连接/清理**：USB RNDIS DHCP 会周期性掉线，长连接被 reset；改用 `nohup setsid` 在板端后台运行并通过短连接收日志。已核验没有剩余 `trtexec` 进程，`/home/nvidia` 未出现 TensorRT cache 或 engine；所有远程临时目录已删除。没有创建 Jetson engine，也没有运行模型推理。
- **本地依赖审计**：临时 `onnx/onnxruntime` 验证使用了镜像源，曾使 `uv.lock` 的下载 URL 被重写；最终已从 Git HEAD 恢复，工作区 `uv.lock` 与提交版本无差异，项目依赖版本没有变化。
- **产物**：`docs/20_step5_smoke_results.md`、`deploy_ascend310b/ascendcl_smoke.cpp`、`artifacts/step5/smoke/ascend/dev_asr_0003/comparison.json`、`artifacts/step5/smoke/jetson/compat_v2_onnx_report.json`、`artifacts/logs/2026-12-25/step5-ascend-om-smoke.log`、`jetson-trtexec-build-original-remote.log`、`jetson-trtexec-build-compat-v2-verbose-remote.log`、`step5-jetson-tmp-cleanup.log`。
- **下一步**：在主机/云端生成面向 TensorRT 7.1 的静态兼容 ONNX（较旧 PyTorch exporter/opset 11–12，或显式重写 attention-mask 子图）并验证后再次在 Jetson 上构建；`llama.cpp` 的 CUDA 10.2 兼容验证单列进行。

## 2026-12-25 18:45–19:28｜昇腾 310B4 Step 5 实测：NPU 通过，ARM CPU 烟雾通过

- **输入准备**：从归档的 5 条固定 Dev I/O 生成含参考 logits 的验证集；下载 `hfl/minirbt-h256` commit `446e1b4012...` 的 `vocab.txt`（SHA-256 `45bbac6b...b291c`），使用 `tokenizers==0.23.3` 和归档样本逐条核对，5/5 token 序列完全一致。将 `edge_nlu_v1/stress.jsonl` 的 100 条独立压测请求分词并截断到 192；长度 min/mean/max=8/31.0/68，未触碰 Locked Test。
- **NPU 基准脚本**：新增 `deploy_ascend310b/benchmark_minirbt_acl.py`，同一 ACL 进程预分配 3 个输入/2 个输出缓冲区，逐请求计算 H2D、`acl.mdl.execute`、D2H 和 argmax；后台用 `npu-smi info` 与 `/proc` 采样。首次短跑发现 `datetime.UTC` 不兼容板端 Python 3.10 和遥测汇总字段串值，已修复；第二次短跑全门禁通过，随后正式运行。
- **NPU Dev 一致性**：5 条固定 Dev 样例 intent **5/5**、有效槽位 **125/125**；intent max abs diff 最大约 0.00482，有效槽位 max abs diff 最大约 0.03777；全部输出有限，无 ACL 错误。
- **NPU 正式三轮**（每轮至少 30 s / 1000 请求，实际 3215/3210/3210 次，30.003/30.007/30.008 s，5 s 遥测间隔）：
  - 端到端 P50 / P95：**9.138 ± 0.005 / 9.237 ± 0.014 ms**；纯 `execute` P50 / P95：**8.870 / 8.939 ms**；吞吐 **106.97 ± 0.11 req/s**。
  - NPU 设备轨功率：空载 **6.78 W**，负载 **7.99 ± 0.01 W**；NPU 温度峰值 **44.0℃**；AI Core 平均 19.71%；NPU 内存约 2183 MB。
  - 总 NPU 轨能耗 **0.07465 J/query**，减去空载后的净增量 **0.01127 J/query**；只代表 NPU 设备轨。
  - 进程峰值 RSS 约 **387.5 MiB**；相对 ACL 初始化前系统可用内存减少约 **268.0 MiB**；`VmSwap=0`，三轮 `ru_majflt` 增量 0，原始 SwapFree 不变。
  - 结果文件：`artifacts/step5/benchmark/ascend/results/report_full.json`、`latency_full.csv`；所有门禁通过。
- **ARM CPU 路线**：把锁定 commit `9c6a37dab2ee86d34a054ec69a984fc26c108d56` 的 `llama.cpp` 用本机只读 `git archive` 上传到昇腾 `/tmp`，只用 GCC 11.4 + CMake 3.22 Makefiles 编译 CPU 后端；初次因板端无 Ninja 失败，改用 Make 后成功，构建约 19.6 分钟。`llama-completion`/`llama-bench` 均以 commit `9c6a37da` 构建；没有安装 ccache 或改系统。
- **CPU 生成烟雾**：`05b_best_q4_k_m.gguf`（397.8 MB，SHA-256 `df1b02f8...9a99c`）加载成功，CPU 识别 `NEON=1 ARM_FMA=1 LLAMAFILE=1 OPENMP=1 REPACK=1`；4 线程、mmap、`-ngl 0` 生成 31 token。加载 1550.53 ms，prompt eval 14 token/873.03 ms = 16.04 tok/s，decode 31 run/3863.22 ms = 8.02 tok/s，内部总时 4.7849 s。`free/swapon` 前后可用内存约 2.6 GiB、历史 Swap 用量 2.3 MiB 均无变化。
- **CPU 微基准**：`llama-bench -p 14,64 -n 32 -r 3 -t 4 -ngl 0 -lm mmap`：pp14 15.94±0.41、pp64 17.09±0.03、tg32 8.41±0.05 tok/s；运行报告 494.03 M 参数、373.71 MiB。`llama-bench` 的 `qwen2 1B` 架构标签不改变对象是 Qwen2.5-0.5B Q4_K_M 文件。
- **清理**：NPU 基准临时目录（22 MB）已删除；CPU 源码/构建目录与模型（约 693 MB）暂留在 `/tmp/edge_nlu_step5_llama_cpu_20261225_1`，用于下一轮补做 CPU 正式缓存/尾延迟测量；没有修改系统安装项或项目原文件。
- **未完成项**：昇腾 CPU 的 `llama-server`/统一客户端、Prefix Cache 关/开、TTFT P50/P95 与三轮 ≥100 请求协议尚未执行；AMCT INT8 `.om` 仍未产出；Jetson 本轮未操作。
- **产物**：`docs/21_ascend_step5_validation.md`、`deploy_ascend310b/benchmark_minirbt_acl.py`、`artifacts/step5/benchmark/ascend/results/report_full.json`、`latency_full.csv`、`artifacts/step5/benchmark/ascend/cpu_smoke_summary.json`、对应 `artifacts/logs/2026-12-25/step5-ascend-*` 日志。

## 2026-12-25 19:30–20:05｜CANN 8.5 升级评估与暂停点

- **任务切换**：用户暂停 ARM CPU 三步正式测量并改为尝试把 Qwen 生成模型放到昇腾 NPU，比较 `llama.cpp` CANN 后端与 CANN `.om` 两条路线。
- **原 CPU 工作停止**：按用户要求终止尚未完成的 `llama-server` 编译进程组（确认无残留 `cmake/gmake/cc1plus`），没有继续 Prefix Cache 三轮测量。
- **CANN 现状**：板端为 Atlas 200I A2 / Ascend310B4，CANN `7.0.RC1`、driver `23.0.rc3`、firmware `7.0` 系列，Ubuntu 22.04.5；驱动、固件和 `/usr/local/Ascend` 均未改动。
- **CANN 路线探测**：
  - 当前锁定 `llama.cpp` commit `9c6a37da` 带 `ggml-cann`；CMake 自动识别 `Ascend310B4` 并成功生成构建文件。
  - 编译 `ggml-cann` 立即失败：CANN 7.0.RC1 缺少 `aclnnop/aclnn_gelu_v2.h`，同时缺 `ACL_INT4` 类型；因此现有 CANN 无法编译当前 CANN 后端。
  - `llama.cpp` 官方 CANN 文档只列 910B/310P 为已验证设备，310B4 属于未验证组合；模型类型表列 FP16/Q4_0/Q8_0，不列 Q4_K_M。后续若测试应优先 Q4_0。
- **CANN 8.5 可用包**：官方仓库存在 `Ascend-cann-toolkit_8.5.0_linux-aarch64.run`（1,104,309,667 B）和 `Ascend-cann-310b-ops_8.5.0_linux-aarch64.run`（867,560,168 B），均已下载到本机 `artifacts/step5/tools/` 并计算 SHA-256。
- **未执行修改**：没有安装 CANN 8.5、没有更新驱动、没有覆盖 `/usr/local/Ascend`；板端 `/tmp/edge_nlu_cann850` 仅留下一个因 SSH 连接重置而未完成的 ops 包上传片段（约 41 MB），toolkit 尚未上传。
- **暂停点**：用户要求下载完成后暂停。恢复时先重新上传并校验两个安装包，再只把 toolkit + 310b ops 隔离安装到新 `/tmp` 路径，验证可编译/可运行后才决定是否持久升级。
- **机器日志**：`artifacts/logs/2026-12-25/cann-update-pause-state.log`、`step5-ascend-llama-cann-configure.log`、`step5-ascend-llama-cann-build.log`。

## 2026-12-25 20:09–20:21｜CANN 8.5 隔离安装尝试与系统恢复

- **目标**：验证官方 CANN 8.5 toolkit + 310B ops 是否能补齐当前 CANN 7.0 的 ACLNN 头文件，使 `llama.cpp` CANN 后端可用。
- **下载与校验**：本地和板端均取得 toolkit 1,104,309,667 B 与 310b-ops 867,560,168 B，两个包 SHA-256 校验通过，`--info`/`--check` 执行成功且压缩包完整性通过。
- **普通隔离安装**：使用 `--install --quiet --install-path=/tmp/edge_nlu_cann850/isolated`，安装器因 driver `23.0.rc3` 不满足兼容性检查而拒绝；没有复制 toolkit 文件。
- **强制隔离安装**：加 `--force` 进入安装阶段，`cann-ge-executor` 启动后因板端没有 `pip3` 在 `cann-ge-compiler` 步骤失败并回滚；未绕过该错误继续修改系统。
- **系统恢复**：安装器两次移动的 `/etc/Ascend/ascend_cann_install.info` 已恢复为 `Install_Path=/usr/local/Ascend`；失败隔离目录已删除；当前 `/usr/local/Ascend` 仍为 CANN 7.0.RC1，driver 仍为23.0.rc3，`acl.get_soc_name()` 返回 `Ascend310B4`。
- **副作用**：安装器在 `/var/log/ascend_seclog` 创建/写入诊断日志；该目录已记录，未修改驱动或系统 CANN 文件。
- **结论**：当前板不能安全完成 CANN 8.5 更新；若继续路线 1，应先寻找兼容 CANN7/310B 的旧版 `llama.cpp` commit；若走原生 `.om`，需先生成带 KV Cache 的 Qwen ONNX 并验证 ATC。不要在当前唯一可用板上强行覆盖驱动/CANN。
- **文档**：`docs/22_cann85_upgrade_assessment.md`；机器日志 `artifacts/logs/2026-12-25/step5-ascend-cann850-*.log`、`cann850-final-state.log`。
- **下一步**：先写最小板端运行代码并验证 Ascend FP16 `.om`；同时在 Jetson 上测试 TensorRT 7.1 构建与 CUDA 10.2 兼容的 `llama.cpp`。
- **当前状态**：等待用户确认 GitHub 仓库 URL/名称、公开或私有、提交者姓名与邮箱，并完成 GitHub 登录授权；尚未创建 commit 或 remote。

## 2026-12-25 11:00–11:03｜公开仓库发布准备

- **仓库确认**：用户确认公开仓库 owner 为 `Jcc-plus`，目标为 `https://github.com/Jcc-plus/EdgeNLU-KD`；GitHub API 与 `git ls-remote` 均显示仓库尚不存在，因此首次推送前需创建公开仓库。
- **提交身份**：按用户提供的 GitHub 用户名配置仓库级作者 `Jcc-plus <Jcc-plus@users.noreply.github.com>`，未修改全局 Git 身份。
- **公开前脱敏**：移除执行日志中的云平台公网 SSH 端点、外部 IP、事件备份绝对路径、本机密钥路径、密码文件位置与 Jetson 公钥正文；保留可审计的事件经过和防护结论。脱敏后敏感模式扫描无命中。
- **文档修正**：更正 Step 4 报告中的 Locked Test SHA-256 笔误；更新 `docs/04_execution_log.md` 中的当前阶段；在 README 明确公开仓库仅包含代码、配置、冻结清单、统计摘要和脱敏文档，不包含数据、模型、逐样本预测及原始日志。
- **再次验证**：`pytest` **111 passed, 5 skipped**，`ruff check .`、`uv lock --check` 与 11,600 条数据集校验全部通过；Git 忽略状态确认 `.venv/`、缓存和 `artifacts/` 不会进入提交。
- **机器日志**：`artifacts/logs/2026-12-25/github-publish-preflight.log`。
- **下一步**：创建公开仓库，完成 GitHub 设备登录后建立 remote、首次 commit 和 push；推送结果将追加记录。

## 2026-12-25 11:04–11:05｜公开 GitHub 仓库发布

- **认证**：用户完成 GitHub 设备授权；Git Credential Manager 确认账户为 `Jcc-plus`，凭据未写入项目。
- **创建仓库**：通过 GitHub API 创建公开仓库 `Jcc-plus/EdgeNLU-KD`，默认分支 `main`。
- **首次提交**：`85f2185e7e6197c5b36a07bb0edf7599c32b319e`，提交信息 `feat: add EdgeNLU-KD distillation and quantization pipeline`，包含 122 个公开文件。
- **推送**：添加 `origin = https://github.com/Jcc-plus/EdgeNLU-KD.git`，`main -> origin/main` 推送成功并设置 upstream。
- **远端核验**：GitHub API 确认仓库 `visibility=public`、默认分支 `main`、远端 HEAD 与本地提交 SHA 一致；远端树 135 个条目，未截断，未发现 `artifacts/`、模型目录或 GGUF/ONNX/OM/Engine 等大型产物，README 与 `results/frozen_runs.json` 均存在。
- **仓库地址**：<https://github.com/Jcc-plus/EdgeNLU-KD>。
- **机器日志**：`artifacts/logs/2026-12-25/github-publish-preflight.log`。

## 2026-12-25 22:18–23:16｜Qwen2.5-0.5B 两层 KV 原型导出与首轮板端烟雾

- **阶段**：Step 5 后续，昇腾 310B4 上 Qwen2.5-0.5B 两层原型（原生 CANN `.om` 路线）；原 MiniRBT NPU / Qwen ARM CPU 的 P0 结论不变。
- **模型配置**：从 `artifacts/step4/deploy/05b_best_f16.gguf` 导出 2 层（hidden `896`、14 heads、2 KV heads、head_dim `64`、vocab `151936`、`max_kv_len=1024`、RMSNorm eps `1e-6`），输出 logits 与自定义 KV 输出 `new_k/new_v`。
- **导出与参考**：
  - `qwen25_05b_l2_static_s1.onnx`（331,940,174 B）、`qwen25_05b_l2_static_s64.onnx`（331,940,175 B，SHA-256 `fee8bfaddaf81077b7af47b1b1413c142fa31afd5dddd38d18c5035415265f72`）、`qwen25_05b_l2_dyn_s.onnx`（331,940,188 B），固定输入 `ref_s1.npz` / `ref_s64.npz`。
  - 原始静态 S64 ONNX 通过 ONNX Checker，ORT 1.32.0 对 NumPy FP32 参考 argmax `58292`，logits max abs `0.0241656`。
- **ATC 编译**：`Ascend310B4`、`--input_format=ND`、`--precision_mode=allow_fp32_to_fp16`，得到原始 `qwen25_05b_l2_static_s1.om`（604,836,902 B，SHA-256 `5e5f3a2e...b333a70b`）、原始 `qwen25_05b_l2_static_s64.om`（604,841,849 B，SHA-256 `7bf7b4f9...c97658410`）与 `qwen25_05b_l2_dyn_s.om`（605,552,104 B）。
- **板端烟雾结果**：
  - S1 正常：argmax `141943 / 141943` 一致，logits max abs `0.015625`、mean abs `0.0021177`，execute mean `23.266 ms`。
  - S64 异常：argmax `92163` vs 参考 `58292`，logits max abs `2.232421875`、mean abs `0.3825047`，`new_k` max `2.25`，`new_v` max `0.462890625`；动态档位 S64 同步复现 `92163`，S1 正常。
  - 7 个输入 H2D 回读全部 0 失配，输出有限，无 NaN/Inf。
- **处理**：保留原始 ONNX/OM 与参考，不修改模型和系统软件；进入误差特征、扰动、独立 Probe 与主图定向 Dump 定位。
- **产物**：`artifacts/step5/qwen_om_poc/{export_report_l2.json,poc_static_s1.json,poc_static_s64.json,poc_dyn_s.json,atc_*.log,ref_s1.npz,ref_s64.npz}`。

## 2026-12-25 23:16–2026-12-26 00:12｜静态 S64 跨行错位定位：扰动、独立 Probe 与主图 Dump

- **阶段**：原始 S64 精度故障定位；未修改原始 ONNX/OM、CANN、驱动、固件。
- **误差特征**：Layer 0 `new_v` 在 token `0–7` 等干净块后从 token `8` 首次突变；对每 token/head 去 V bias 拟合 `V_npu - bv = α_t(V_ref - bv)`，最大残差 ≤`8.8e-5`，α 范围 `0.7213–1.4380`；S1 无此误差。已排除输入传输、动态档位、head 交换、通道错位、token 置换、整体缩放与 QKV 投影自身异常。
- **13 组单 token 扰动（A–M，每组重复 3 次）**：异常块 `8–15`、`25–32`、`42–49`、`57–62` 内修改第 `t+1` 行会因果性改变第 `t` 行 Layer 0 V，实测 α 与 `RMS(token_t)/RMS(token_{t+1})` 相对误差 ≤`0.015%`；修改非相邻行无影响；边界行 `16/33/50/63` 对下一行扰动不响应但自身异常。
- **独立 RMSNorm Probe（真实 Layer0 embedding）**：A 完整 RMSNorm、B 分母、C 广播 Div 全部正常（A max abs `3.05e-5`，B `1.86e-9`，C `1.53e-5`，C marker 逐位精确）；独立图融合组合与主图不同，只能排除“独立算子必错”，未复现主图故障。
- **主图 ACL Dump**：Embedding、TransData、Cast FP32 与 ORT 逐位一致；最早异常节点为 `l0_anorm_mean`（fused `Square+ReduceMean`，kernel `te_fused_op_square_reduce_mean_d_82221dd9...`）：`30` 行正常、`30` 行精确等于下一行参考、`4` 行边界不匹配；后续 Add+Sqrt、RealDiv、Mul、Cast、V 投影均忠实执行自身输入。两层模型五处 RMSNorm 均值均使用 `82221dd9`；原始 S1 与 Probe A 使用不同 kernel/布局且正常。
- **结论边界**：故障锁定在主图编译后的 fused `Square+ReduceMean` 的 `FRACTAL_NZ` 输入归约路径；闭源 kernel 与 OM JSON 无法进一步区分是 Square、ReduceMean 还是融合内部 tiling/UB 寻址导致。
- **产物**：`artifacts/step5/qwen_om_poc/{raw_outputs,perturbation,rmsnorm_probe,rmsnorm_real_probe,main_graph_dump}/`。

## 2026-12-26 00:21–01:01｜Step 6 MatMul-mean 修复与 Step 7 真实连续 KV Decode 验证

- **阶段**：Step 6 模型级等价修复与 Step 7 连续 KV 推理回归；未修改 CANN/驱动/固件，未扩展层数。
- **Step 6 修复**：仅将 5 处 RMSNorm 的 `ReduceMean(axes=[-1], keepdims=1)` 替换为共享 FP32 `(896,1)` 常量 MatMul（值 `1/896`）。候选 `qwen25_05b_l2_static_s64_matmulmean.onnx`（331,943,737 B，SHA-256 `2aa4b9d7...bfb6eaf`）通过 ONNX Checker，156 节点仅 5 处变化；ORT 与原始 ONNX logits max abs `0.0078125`、argmax 均为 `58292`。同参数 ATC 编译约 6 分 40 秒成功，得到 `qwen25_05b_l2_static_s64_matmulmean.om`（604,907,842 B，SHA-256 `b739c608...bd6ff7a7`）。
- **编译图与精度**：候选编译图 193 节点；`82221dd9` 由 15 次降至 0，fused `Square+ReduceMean` 由 5 次降至 0，五处均值变为 `BatchMatMulV2`。编译器在均值路径插入 FP32→FP16 Cast 并使用 FP16 权重（约 `0.0011158`）与 epsilon bias（约 `1.01328e-6`），约 `0.42%` 平方值下溢、`17.67%` subnormal，均方相对误差约 `0.023%–0.039%`；因此仅称“模型级等价规避”，不称纯 FP32 修复。
- **板端修复验证**：argmax 由 `92163` 恢复 `58292`；相对原始 ORT logits max abs `0.06640625`、mean abs `0.01009166`、cosine `0.99999341`；Layer 0 V 逐行 α 最大偏差由 `0.438110` 降至 `2.968e-4`；25 节点定向 Dump 五处 RMSNorm 均 `64/64` 本行匹配、无下一行读取；13 组扰动当前行 L0 V/K 变化均为 `0.0` 且逐位相等；同轮重测 execute P50 `28.308 → 27.690 ms`（`-2.18%`），无性能退化证据。
- **Step 7 连续 Decode**：复用修复版 S64 OM 与原始 S1 OM，串行加载/释放；三条对照链路 A（S64 ONNX + S1 ONNX）、B（S64 NPU + S1 ONNX）、C（S64 NPU + S1 NPU），每条执行 Prefill + 3 步真实贪婪 Decode + 零 KV 负对照，重复 3 个周期。
  - A/B/C 以及板端三周期输出均为 `[58292, 144709, 119436, 87531]`；C vs A logits max abs ≤`0.1015625`、mean abs ≤`0.017112`、cosine ≥`0.9999702`。
  - 每周期 4 次 KV 写入共 12/12 审计通过：历史有效区逐位不变、写入区与新 K/V 逐位相等、末尾未用区保持 0；最终有效长度 `67`。
  - 零 KV 负对照：正常 `144709` → 清空 Prefill KV `127112`（A/B/C 一致）；板端 logits 最大差 `14.73828125`（ORT 对照 `14.8046875`）。
  - 15/15 步骤 H2D/D2H 回读 0 失配，0 NaN/Inf；峰值 RSS `1523.26 MB`，最低可用 DDR `1056.68 MB`，Swap 最高 `174.32 MB`（无 OOM），NPU 健康全程正常、温度 `38–39°C`。
  - 串行切换（S64 load/unload + S1 load/unload）均值约 `7.65 s/周期`，与纯推理 execute 约 `0.10–0.16 s/周期` 明确分开，本轮不作为正式性能测量。
- **产物**：`artifacts/step5/qwen_om_poc/matmulmean_fix/step6_matmulmean_fix_report.md`、`.../kv_decode_validation/step7_kv_decode_validation_report.md` 及对应 `analysis/`、`atc_logs/`、`board_runs/`、`scripts/`。

## 2026-12-26 01:05–01:26｜Step 8 输入清单准备与单 OM 动态档位验证

- **Step 8 输入准备（未执行）**：生成 `artifacts/step5/qwen_om_poc/step8_inputs_v1/`，从 `stress_prompts_ascend.json` 取 100 条零样本请求，token 长度 `566–767`、均值 `645.84`，计划 3 轮共 `41,580` 次模型调用（含 `98` 个不足 S64 的尾块）；本轮未启动长序列压测。
- **单 OM 动态档位目标**：将修复版 MatMul-mean 用于动态 S 模型，使一个 OM 同时覆盖 S64 Prefill 与 S1 Decode，避免双 OM 反复加载。
  - ONNX：`qwen25_05b_l2_dyn_s_matmulmean.onnx`（331,943,750 B，SHA-256 `b5345d85...`），`rmsnorm_mean_op=matmul`；ORT 参考与原始语义一致。
  - ATC：`--dynamic_dims="1,1,1,1,1025;64,64,64,64,1088"` 一次编译成功，生成 `qwen25_05b_l2_dyn_s_matmulmean.om`（605,657,617 B，SHA-256 `07deb58d7faf572f...`）。
  - 编译图：432 节点，含两个动态批次分支；`82221dd9` 与 fused `Square+ReduceMean` 均为 0；两个分支各保留 5 处 RMSNorm MatMul-mean（共 10 处 `BatchMatMulV2`）。
- **Test A 单步 smoke**：S1 argmax `141943` 一致、logits max abs `0.0161133`、mean abs `0.0023308`、execute mean `23.285 ms`；S64 argmax `58292` 一致、logits max abs `0.06640625`、mean abs `0.010124`、execute mean `26.879 ms`；输出有限、输入回读匹配。注：smoke JSON 中 S1 `new_k/new_v` 的 `size_matches=false` 是脚本将 ACL 最大档位容量 `32768 B` 与实际 `512 B` 直接比较所致，实际 shape/数据正确；板端 KV 脚本已改用 `capacity_fits`。
- **Test B 连续 KV Decode**：单 OM 仅加载 1 次（`3315.259 ms`）、卸载 1 次（`358.41 ms`），连续 3 个周期各执行 Prefill + 3 步贪婪 Decode + 零 KV 负对照：
  - 三轮输出均为 `[58292, 144709, 119436, 87531]`，负对照三轮均为 `127112`；三轮所有阶段输出与最终 KV Cache 逐位一致。
  - 相对 ORT 链路 A：各步 logits max abs `0.0547–0.0977`、mean abs `0.0077–0.0165`、cosine `0.999972–0.999995`；负对照板端 logits 最大差 `14.771484375`（ORT `14.8046875`）。
  - 全部 KV 审计通过（历史有效区逐位保持、写入区逐位匹配、未用区保持 0、Cache 无 NaN/Inf）；H2D/D2H 回读全部一致；本地 `verify_local.py` 全部检查通过。
  - 资源：加载后可用 DDR `1243.19 MB`，卸载后 `1815.77 MB`；峰值 RSS `1540.23 MB`，VmSwap 始终 `0`，NPU 健康 `OK`、温度 `40–41°C`。execute：Prefill `26.9–27.1 ms`，Decode/负对照 `23.4–23.7 ms`；`cycle_wall_ms` 约 `3.4–3.7 s` 含多次 `npu-smi` 采样与输入构造，不作纯推理耗时。
- **边界与待办**：当前动态档位仅注册 `S=1` 与 `S=64` 两档，不等价任意序列长度；`dyn_s_matmulmean/` 目前只有原始产物与 `verify_local.py`，尚无正式报告和汇总分析目录。
- **产物**：`artifacts/step5/qwen_om_poc/dyn_s_matmulmean/{compile_dyn_s_matmulmean.sh,run_tests_a_b.sh,verify_local.py,poc_dyn_s_matmulmean.json,qwen25_05b_l2_dyn_s_matmulmean.json,atc_dyn_s_matmulmean.log,kv_decode_run/}`、`deploy_ascend310b/{export_qwen25_static_kv_onnx.py,run_kv_decode_dyn_board.py}`。

## 2026-12-26 01:14–01:38｜昇腾社区技术工单材料整理

- **工单定位**：用户准备就 `CANN 7.0.RC1` / `Ascend 310B4` 上 ATC 编译静态 S64 ONNX 后的 RMSNorm 融合归约异常提交昇腾社区技术工单；结论限定为“疑似 fused `Square+ReduceMean` 的 `FRACTAL_NZ` 跨行归约/精度缺陷，模型级 MatMul-mean 规避已验证”，不声称 CANN 内部根因已修复。
- **表单草稿**：标题定为 `CANN 7.0.RC1 310B4 ATC RMSNorm融合节点疑似跨行精度异常`（42 字符，满足 ≤50 字符要求）；问题类型建议 `产品与技术问题 / CANN / 模型开发`；按页面模板整理操作、出现步骤、期望结果、实际结果与附件说明五段答复。
- **附件压缩包**：生成 `artifacts/step5/qwen_om_poc/ascend310b4_rmsnorm_ticket_attachment.zip`（385,111 B，34 个文件），分组包含 Step 6/7 报告、原始与修复版编译图 JSON/节点统计、RMSNorm Dump/扰动/精度分析表、ATC 编译/融合日志、KV Decode 三链路与负对照/审计/内存/耗时表、Dump 配置与 `README_ATTACHMENTS.md`。未打包约 332 MB ONNX、约 605 MB OM、`ref_s64.npz` 与原始 Dump 二进制，README 已列大小与 SHA-256。
- **脱敏与校验**：复制的 Step 7 报告移除板端默认 hostname；扫描确认压缩包内无本机绝对路径、用户名、内网 IP；解压文件数与内容校验通过。
- **状态**：工单材料已准备，尚未正式提交；等待用户确认问题分类并完成页面提交。该动态单 OM 验证可作为后续补充证据，当前压缩包未包含。

## 2026-12-26 01:40–09:05｜Step 5 突破：Qwen2.5-0.5B 24 层原生 NPU `.om` 全链路、L1-Scaled MatMulMean 修复、Phase C 压测与 Dev-500 全量对齐

- **阶段**：Step 5（昇腾 310B4 原生 NPU 大模型路线）；全程未接触 `locked_test.jsonl`，未修改板端 `/usr/local/Ascend` 或系统驱动。
- **架构与交叉编译**：
  - 为 `deploy_ascend310b/export_qwen25_static_kv_onnx.py` 新增 `--external-embed`（剥离图内 `Gather` 节省 `260 MiB` 重复权重拷贝）与 `--rmsnorm-mean-op scaled_matmul`；编写 `prepare_qwen_om_eval_inputs.py`、`qwen_om_engine.py`（分块 Prefill 因果尾部掩码 + 2 槽精确 LCP `PrefixCache`）、`run_qwen_om_24l_eval.py` 与 `score_qwen_om_dev.py`。
  - 在 x86 CANN `7.0.RC1` 无卡环境中完成 24 层 `.om` 交叉编译并校验回传本地后关闭云端实例。
- **Bug #2 诊断与修复（Position-0 Massive Activation → FP16 平方饱和）**：
  - 仅用 `matmul` 均值改写的 24 层 `.om` 在 `S=1` 正常（`264/264`, `cos=0.999699`），但 `S=64` 严重发散（`argmax 16499 vs 68`, `logits cos=-0.160`, `new_v cos=0.160`）。逐层排查定位到 `Qwen2.5-0.5B` Position-0 存在 Massive Activation（`L03 max|x|=767`、`L04..L21 max|x|=1,658`，平方 `2.75e6`），在 ATC 插入的 `FP32→FP16` Cast 后饱和至 `65,504`（低估约 42×）。
  - 提出代数等价 **L1-Scaled `MatMulMean`**：`μ₁ = MatMul(|x|, 1/896)`、`s = 16·μ₁ + 1e-4`、`u = x/s`、`ε_s = ε/s²`，重编产出 `qwen25_05b_l24_dyn_s_extemb_scaled_mm.om`（`1,000,123,914 B` / `954 MB`，SHA-256 `70e46932a71580bc97d12e0eeb9290209344ce1d295d3db21f0b8014d2fee315`）。
- **Gate 1–3 验证**：
  - Gate 1：`L24_8222=0`、`L24_FUSED=0`。
  - Gate 2：释放页缓存（`sync && echo 3 > /proc/sys/vm/drop_caches`）后冷加载 `9.20 s`、`VmSwap=0.0 MB`、`npu_health=OK`；`S=1` `264/264`（`cos=0.999984`, `exec P50=112.78 ms`）；`S=64` **`68/68`（`cos=0.999983`, `max_abs=0.0469`, `exec P50=154.30 ms`）**。
  - Gate 3（分层 Dev-32）：与 `dev_05b_best_f16` **`32/32` 逐字符完全一致**（EM `26/32=81.25%`）。
- **Phase C 100-req 压测**（`stress100_inputs.json`，NPU 空载 `6.86 W`）：
  - Cache OFF：`TTFT P50/P95 = 1744.02 / 1914.88 ms`、`E2E P50/P95 = 4010.84 / 5486.94 ms`、`Decode = 8.25 tok/s`、`8.55 W`、`36.39 J/q`（净 `7.21 J/q`）。
  - Cache ON（热命中均值 `550.7 tok`）：`TTFT P50/P95 = 329.53 / 491.73 ms`（**5.29× 加速**）、`E2E P50/P95 = 2648.29 / 4200.05 ms`、`Decode = 8.26 tok/s`、`8.49 W`、`24.64 J/q`（净 `4.73 J/q`）。
  - `off_vs_on_output_match = 100/100`；5 步 Schema 切换 `5/5` 比特一致；全程 `all_health_ok=true`（最高 `44.0°C`），加载期产生的 `VmSwap ≈ 180 MB` 在全部 205 req 中保持恒定无增长。
- **全量 Dev-500 端到端对齐评测**（双槽 `PrefixCache` 开启，支持 `--checkpoint-every 50 --resume` 与 `set +u ... set -u` 安全加载 `set_env.sh`）：
  - 墙钟耗时 `1285.12 s`（约 21m25s），加载 `26.18 s`（冷缓存读盘），`TTFT P50/P95 = 328.56 / 496.77 ms`、`E2E P50/P95 = 2380.77 / 4156.45 ms`、`Decode = 8.29 tok/s`、`8.48 W`、`44.0°C`、`VmSwap` 稳态 `183.11 → 179.91 MB`、`all_health_ok=true`。
  - 与归档 `dev_05b_best_f16` **逐字符完全一致 `497 / 500`（99.40%）**，仅 3 条文本差异（`dev_asr_0037`、`dev_history_0042`、`syn_dev_ood_translate_text_c6d1db9634`）、1 条 EM 翻转；NPU EM **`78.00% (390/500)`** vs 参考 `77.80% (389/500)`，Slot F1 `0.8722 vs 0.8708`，配对 exact McNemar `p=1.0`（95% CI `[0.00, +0.60]`）。
- **产物**：`artifacts/step5/qwen_om_24l/scaled_mm/`（`.om`、`parity_l24_scaled.json`、`bench_scaled/benchmark_full.json`、`dev500_comparison_summary.json` 等）。

## 2026-12-26 10:07–10:15｜Step 5 昇腾收口、工程目录整理与 Step 6 最终交付

- **范围决策**：用户确认不再补跑昇腾 ARM CPU 100-req/三轮长压测（实测探针 Prefill 约 `39 s/req`，关缓存三轮约 4.5 h），并暂缓 Jetson / TW-T609 分支；优先归档已有探针、整理工程目录并完成 Step 6 交付。
- **探针归档与公开摘要**：从板端拉回三组 ARM CPU 短探针（`out_probe_a_05b_off` n=3、`out_probe_b_05b_on` n=5 + 5 步 Schema 切换全一致、`out_probe_c_15b_on` n=3 `few_shot5`）至 `artifacts/step5/benchmark/ascend_cpu/probes/`；生成脱敏公开汇总 `results/step4_table1_table2_summary.json` 与 `results/step5_ascend_summary.json`。
- **目录整理**：保留 10 个核心生产脚本于 `deploy_ascend310b/` 顶层，将 29 个两层原型与 CANN `7.0.RC1` 排障脚本归档至 `deploy_ascend310b/poc_debug/`（同步修正 11 个脚本的仓库根路径 `parents[1]→parents[2]` 及 `tests/test_qwen_om_poc.py` 导入路径）；补齐 `deploy_ascend310b/README.md` 与 `deploy_tw_t600/README.md`。
- **文档与 Step 6**：新增 `docs/23_ascend_qwen25_05b_om_deployment.md` 与 `docs/24_step6_final_summary.md`；同步更新 `docs/04_execution_log.md`、`docs/18_condensed_execution_log.md`、`README.md` 与 `eval/plot_results.py`（产出三张结果图）；移除仓库内非技术性表述并完成终验。
