# teleop-lead

PICO → G1 遥操作链路里“重定向 + 预测前置”的代码，配合 MimicLite（训练）和 sim2real（部署）使用。

```
PICO 24 点 ──► 重定向（GMR 或 pico2g1 网络）──► 预测器 qlead：换成提前 L 的姿态 ──► ZMQ ──► 缓冲区（插值 + 容错）──► 策略
                                                                                        时钟对齐改为取最小偏移
```

| 目录 | 内容 | 在这里验证到什么程度 |
|---|---|---|
| `pico2g1/` | 重定向网络：PICO 24 点 → G1 `qpos`，代替在线 IK。用法见 `pico2g1/README.md` | 合成数据上训练和评估过；没有用过真实 PICO 数据和真实 GMR |
| `qlead/` | 关节空间短时预测器：`qpos` 历史 → 提前 20–80 ms 的 `qpos`；生成“预测版”动作库 | 合成动作上训练和评估过；没有用过 MimicLite 的真实动作库 |
| `integration/sim2real/` | 90 Hz 发布链路（新样本触发、时间戳、主循环、容错实测）及 sim2real 补丁；`LeadRetarget`；时钟对齐 | 用假的 GMR、假的 PICO 数据流和模拟时间测过；补丁只确认能打上、语法正确，**没有在 sim2real 里运行过** |
| `integration/mimiclite/` | 训练端：学生读预测版参考、奖励读真值的指令类和配置补丁 | 用假的框架模块测过取数、索引和坐标变换；**没有在 MimicLite 里运行过** |
| `tests/` | 86 个测试（另有 2 个要装了 mink 才跑），用自带的玩具机器人模型，不需要 G1 资产和 GPU；另有 11 个要用到 MimicLite 源码，没有时自动跳过 | `pytest` 约 35 秒 |
| `fastik/` | 直接求解 GMR 那个优化问题的快速求解器，以及包在 GMR 外面的 `FastRetarget` | 和 GMR 自己的求解器在相同目标上逐帧对比过，结果见 `docs/fastik_verification.md`：能解出同样的结果，但 GMR 完整一次只要约 3 ms，所以不需要换，默认链路不用它 |
| `integration/sim2real/robust_retarget.py`、`g1_motor_limits.py` | 套在 GMR 外面的一层：输入闸门（挡住不可能的跳变）、和原版相同的求解（可选更省的求解）、按关节的输出限速（宇树公布的电机上限，见 `docs/g1_motor_limits.md`） | 合成坏数据上和 GMR 原样逐帧对比过（`tools/eval_robust_retarget.py`）；真实 PICO 实录上的结果见 `docs/real_pico_check.md` |
| `tools/` | 发布链路的时序仿真；录制数据的检查脚本；数据集下载脚本（下载逻辑用假的 Hugging Face 模块测过，没有真正联网下载过） | 见第 1、3 节 |

## 安装

```bash
pip install -e ".[test]"
pytest -q            # 先确认测试在服务器上都通过（没装 MimicLite 的环境里是 86 个通过、3 组跳过）
```

依赖：numpy、scipy、torch、mujoco。

## 1. 训练预测器

数据直接用 MimicLite 的动作库（any4hdmi 格式：`manifest.json` + `motions/**/*.npz`，每个 npz 里是 `qpos`）。可以给多个数据集，帧率不同会统一重采样。

MimicLite 的 G1 混合数据集（`g1/mixture`）里能直接下载的 8 个数据集，用这个脚本取到本机（走 Hugging Face 缓存，和 MimicLite 训练时自动下载的是同一份；断线自动重试）：

```bash
pip install huggingface_hub
python tools/download_any4hdmi.py --out ~/data/any4hdmi
```

脚本最后会打印配套的 G1 模型文件位置和一条可以直接用的训练命令。`g1/mixture` 里另外两项 SONIC 数据（占 40% 权重）不能下载，要用 any4hdmi 从原始 CSV 转换，转换好之后把目录加到 `--data` 里即可。

```bash
python -m qlead.train \
  --data /data/any4hdmi/lafan /data/any4hdmi/amass /data/any4hdmi/extreme \
  --val  /data/any4hdmi/real_pico \
  --mjcf /path/to/g1_29dof.xml \
  --out runs/qlead --steps 30000 --batch 512
```

- `--mjcf`：关节顺序和 `qpos` 一致的 G1 模型。给了才有连杆位置损失和“落后比超前罚得重”的损失，建议一定给。
- 高动态子集要放进 `--data`；验证集建议用 PICO 实录重定向出来的那部分。
- 数据很大时用 `--max_motions N`（每个数据集随机取 N 条）。100 小时、50 帧每秒的数据约占 2.6 GB 内存。
- `--init runs/qlead/best.pt`：从已有检查点继续训练，例如换成发布端录到的真实 `qpos` 流微调。

可调的三个量：

| 参数 | 默认 | 作用 |
|---|---|---|
| `--lead_q` | 0.8 | 落后的惩罚权重是 q，超前是 1 − q。调大幅度更足，抖动更大 |
| `--w_cons` | 2.0 | 相邻两次预测要一致。调大更平滑，幅度会降一些 |
| `--no_base` | 关 | 默认网络输出的是“线性外推”之上的修正量。加这个开关后直接输出变化量：更平滑，但幅度明显不足（见下面的数字） |

输入固定为最近 12 帧（间隔 20 ms，覆盖 220 ms），同时监督 +20、+40、+60、+80 ms 四个时刻，部署时取需要的那个。

## 2. 评估预测器

```bash
python -m qlead.evaluate --ckpt runs/qlead/best.pt --data /data/any4hdmi/real_pico --mjcf /path/to/g1_29dof.xml --leads 0.02 0.04
```

对每个提前量 L 比较三种输出和真值的差距：`hold`（不预测，等于延迟 L）、`linear`（最近 40 ms 线性外推）、`model`。

| 列 | 含义 | 希望看到 |
|---|---|---|
| joint deg / link mm | 关节角误差、连杆位置误差；`fast` 两列只统计每条动作里最快的 25% 帧 | 低于 hold 和 linear |
| gain | 预测位移对真实位移的回归斜率（只统计快动作帧） | L = 20 ms 时不低于 0.9 |
| lag ms | 输出与真值在时间上最匹配的偏移。hold 等于 L，完全补偿等于 0 | 接近 0 |
| jitter | 输出的二阶差分 / 真值的二阶差分。hold 那一行就是输入噪声本身的水平 | 不明显高于 hold |

`--noise_joint` 是加在输入上的关节角噪声（默认 0.005 rad），应改成你们重定向输出的实际噪声水平。

### 这里跑出来的数字（只说明流程能跑通）

数据是用 G1 运动学随机生成的动作（正弦摆动 + 带停顿的点到点快速移动，3.3 小时），训练 4000 步、批量 256、CPU。
动作的起动时刻是随机的，本身不可预测，所以这些数字不代表真实动作上的水平。

| 提前量 | 输出 | 关节误差 | 连杆误差 | gain | 剩余延迟 | jitter |
|---|---|---|---|---|---|---|
| 20 ms | hold | 1.23° | 16.7 mm | 0.00 | 20 ms | 2.55 |
| 20 ms | linear | 0.66° | 8.0 mm | 0.86 | 0 ms | 3.62 |
| 20 ms | model（默认） | 0.61° | 5.0 mm | 0.85 | 5 ms | 3.24 |
| 20 ms | model（`--no_base`） | 0.83° | 5.2 mm | 0.66 | 5 ms | 2.79 |
| 40 ms | hold | 2.31° | 32.3 mm | 0.00 | 40 ms | 2.55 |
| 40 ms | linear | 1.40° | 16.1 mm | 0.77 | 10 ms | 4.90 |
| 40 ms | model（默认） | 1.12° | 9.6 mm | 0.81 | 5 ms | 4.23 |
| 40 ms | model（`--no_base`） | 1.29° | 9.8 mm | 0.74 | 10 ms | 3.43 |

- 默认设置下幅度 0.85 / 0.81，没有达到 0.9 的验收线；抖动比输入高约 27%（20 ms）和 66%（40 ms）。
- `--no_base` 时把 `--lead_q` 提到 0.9、`--w_lead` 提到 10，幅度只从 0.66 升到 0.69（20 ms），作用很小；幅度主要靠线性外推基线拿到。
- 剩余延迟的分辨率是 5 ms。
- 推理耗时：平均 1.0 ms，p99 1.6 ms（2 核 CPU，批量 1）。

## 3. 发布端 90 Hz 链路（sim2real）

目标：PICO 每来一个新样本就重定向并发布一次（约 90 Hz），时间戳准确，策略端的容错按实测值设置。

### 3.1 设计

读 XRoboToolkit 的 Python 绑定和 sim2real 的发布脚本后确认的三个事实：

- SDK 只保留最新一帧人体数据，发布端只能轮询，取不到中间漏掉的帧。
- 头显随每帧发来一个时间戳（`get_body_timestamp_ns()`，头显的时钟）；sim2real 现在发布的是“读到数据的时刻”。
- 位姿和时间戳是两次独立读取，中间来了新帧时两者不属于同一帧。

对应的五处改动：

| 改动 | 原来 | 现在 | 代码 |
|---|---|---|---|
| 触发 | 定时器 30 Hz，每拍取一次最新帧，不管是不是新的 | 500 Hz 轮询，时间戳变了才重定向、发布 | `pico_gate.SampleGate`、`publish_loop.run_fast_publish` |
| 时间戳 | 读取时刻 | 头显时间戳 + 固定偏移；先用 30 个样本检查它是否递增、走得是否和本机一样快，不通过就退回读取时刻 | `SampleGate` |
| 同帧 | 位姿和时间戳可能错开一帧 | 连续读两次，时间戳相同才采用 | `pico_gate.read_body_consistent` |
| 重定向 | GMR 在线求解 | `--retarget-ckpt` 给了检查点就用网络 | `pico2g1.runtime.NetRetarget` |
| 套接字和可视化 | `CONFLATE` 只留最后一包；每帧都渲染 | 不丢包，队列长度 16；可视化最多 15 Hz | 补丁 |

策略端两处：时钟对齐换成取最小偏移（`clock.MinOffsetClockAligner`）；每 10 秒打印一次“最新样本有多旧”和建议的容错（`age_monitor.AgeMonitor`）。

### 3.2 打补丁

补丁针对 sim2real 的 `bb9ceee` 提交，改两个文件（`sim2real/teleop/pico_retarget_pub.py`、`sim2real/rl_policy/utils/motion_buffer.py`）：

```bash
pip install -e /path/to/teleop-lead          # 在 sim2real 的环境里
cd /path/to/sim2real && git apply /path/to/teleop-lead/integration/sim2real/sim2real_90hz.patch
```

你们的 sim2real 如果不是这个提交，`git apply` 可能失败，那就对照补丁手工改，改动都很短。
sim2real 自带的 `tests/test_motion_buffer.py` 共 35 个测试，打补丁后有 3 个失败，都是假定“时钟偏移由第一包决定”的那几个，这是设计上的改变；其余 32 个通过（在这边实际跑过）。

发布脚本新增的参数：`--retarget-ckpt`、`--stamp-source pico|recv`、`--poll-hz`、`--viewer-hz`、`--record-inputs-dir`、`--robust-retarget off|monitor|enforce`、`--robust-solver`、`--robust-g1-mode`、`--robust-wrist-vel-limit`、`--robust-arm-vel-limit`、`--robust-vel-limit`（见 3c）。`--publish-hz` 不再起作用。

### 3.3 录数据 → 训练网络 → 上线

详细的录制方案（准备、动作安排、每段的检查、验收线）见 `docs/pico_recording.md`。下面是命令的梗概。

```bash
# 1. 按 PICO 的原始频率只录输入（不连机器人、不跑策略；每拍只做坐标变换，所以跟得上 90 Hz）
python sim2real/teleop/pico_retarget_pub.py --skip-retarget --record-inputs-dir rec/s01 --no-viewer
# 2. 离线逐帧送进 GMR 求标签（不受实时限制，每帧从 11 ms 前的解出发）
python -m pico2g1.label --inputs rec/s01 --out pairs/s01 --tgt_robot unitree_g1 --human_height 1.6
# 3. 训练、评估（见 pico2g1/README.md）
python -m pico2g1.train --data pairs/train --val pairs/val --mjcf /path/to/g1_29dof.xml --out runs/p2g --steps 30000
# 4. 上线：发布端用网络
python sim2real/teleop/pico_retarget_pub.py --retarget-ckpt runs/p2g/best.pt --no-viewer
```

第 1 步的 `--human_height` 等参数要和平时遥操作用的一致。录的时候动作要覆盖目标场景，留一两段作验证集。

### 3.4 上线后看两行日志

下面两行里的数字只是格式示意，不是实测值。

发布端每 5 秒一行：

```
[publish] 88.3 Hz, per-sample work p50 1.9 ms max 4.1 ms [gate] stamp=pico new=441 rate=88.3 Hz restarts=0 | pico gap: p50 11.1 p99 14.8 max 22.3 ms | read gap: ...
```

- 频率应在 90 Hz 附近；`per-sample work` 应明显小于 11 ms。
- `stamp=pico` 表示头显时间戳通过了检查；`stamp=recv (fell back)` 表示没通过，已退回读取时刻。
- `pico gap` 是头显自己的采样间隔，`read gap` 是电脑读到新样本的间隔。后者比前者散得多，说明无线链路有抖动。

策略端每 10 秒一行：

```
[age] newest sample age: p50 9.8 p99 21.5 p99.9 27.4 max 31.0 ms | tolerance 40 ms, late 0.00% of ticks | suggested tolerance 31 ms
```

- `late` 是取不到帧、只能重复上一帧的节拍占比，应接近 0。
- `suggested tolerance` = 年龄的 99.9 分位 + 3 ms，就是 `motion_tolerance_s` 可以设到的值。先用 40 ms 跑，按这个建议往下调。

### 3.5 时序仿真给出的预期

`tools/sim_publish_chain.py` 只仿真时序。参考信号是 2 Hz、幅度 0.5 rad 的正弦摆动（峰值角速度 6.3 rad/s）。
假设：采样间隔 11.1 ± 1.5 ms，头显到电脑的耗时 4 ms + 均值 3 ms 的抖动。这些是假设值，不是你们链路的实测值。

| 方案 | 容错 | 参考误差 RMS | 卡住的节拍 | 落后 |
|---|---|---|---|---|
| 30 Hz 定时，读取时刻，GMR（现状） | 40 ms | 1.04° | 0% | 78 ms |
| 90 Hz 定时，读取时刻，不判重 | 20 ms | 1.00° | 0% | 34 ms |
| 新样本触发，读取时刻 | 20 ms | 0.59° | 0.75% | 29 ms |
| 新样本触发，头显时间戳 | 20 ms | 0.14° | 1.69% | 26 ms |

“落后”不含 PICO 内部的延迟和策略的跟踪误差。用头显时间戳时，不同容错的结果：

| 容错 | 卡住的节拍 | 参考误差 RMS | 落后 |
|---|---|---|---|
| 15 ms | 7.96% | 0.32° | 21 ms |
| 20 ms | 1.69% | 0.14° | 26 ms |
| 25 ms | 0.21% | 0.08° | 31 ms |
| 30 ms | 0.03% | 0.06° | 36 ms |
| 40 ms | 0.00% | 0.05° | 46 ms |

- 头显时间戳把时间误差带来的参考误差从 0.59° 降到 0.14°，但链路抖动会如实表现为“数据旧”，所以同样的容错下卡住的节拍更多。容错要盖住的是发布周期加链路抖动。
- 在这组假设下，20 ms 每秒会卡住将近一拍，25–30 ms 才稳妥。抖动加倍时（间隔 ± 2.5 ms、链路抖动均值 6 ms），30 ms 仍有 2.1% 的节拍卡住，40 ms 是 0.37%。所以容错必须按 `[age]` 那行的实测值定。
- 把实测的间隔和抖动填进去可以重跑：`python tools/sim_publish_chain.py --period_jit_ms 2 --link_jit_ms 5`。

## 3b. 部署端的其他改动

三处改动，互相独立，可以逐个上。（时钟对齐已包含在上面的补丁里。）

**(a) 发布端加预测。** `sim2real/teleop/pico_retarget_pub.py` 的 `LiveRetargetPublisher.__init__` 里，创建 `self.retarget` 之后：

```python
from integration.sim2real.lead_retarget import LeadRetarget
self.retarget = LeadRetarget(self.retarget, "runs/qlead/best.pt", lead_s=0.02)
```

- 发布脚本其余部分不用改，它照常读 `self.retarget.configuration.data.qpos`，读到的是提前 `lead_s` 的姿态；时间戳还是样本时刻。
- 每次求解前会先把 GMR 的内部状态恢复成它自己上一帧的解，预测值不会反过来影响求解。
- 输出相对当前观测的变化量有上限（关节 30 rad/s × `lead_s`，根 6 m/s × `lead_s`）；传 `joint_range` 会夹到关节限位内。
- `lead_s=0` 时完全不改动输出，可以用来做开关对比。`w.last_observed` 是未预测的原始 `qpos`，方便同时录两路做对比。
- 可以和 `pico2g1.runtime.NetRetarget` 叠用：先包 `NetRetarget`，再包 `LeadRetarget`。
- 输入不要求等间隔：内部把最近的样本重采样到 20 ms 网格。中断超过 0.25 s 会清空历史，之后约 0.2 s 内预测量偏小。

**(b) 时钟对齐。** 把 `sim2real/rl_policy/utils/motion_buffer.py` 里的 `_PublisherClockAligner` 换成 `integration/sim2real/clock.py` 文件头注释里的那几行。
原实现用第一包定偏移量，第一包偶然慢几毫秒，整段都带着；新实现取最近 5 秒的最小偏移，并跟随时钟漂移。
sim2real 自带的 `tests/test_motion_buffer.py` 里有针对原实现的测试，换完后可能需要相应调整。

**(c) 窗口和容错。** 策略配置里的 `future_steps` 与训练一致（下面两组都是 `[-8, -4, -2, 0, 1]`）。
参考延迟 = 1 × 20 ms + 容错 − 预测补偿的部分；容错按实测的“发布周期 + 链路抖动”设置。

**(d) 当前定下的部署配置：前瞻 60 ms，容错 15 ms，迟到时短外推。**
策略用 `stages=v1_1_f3` 训练出来的那一版（`future_steps` 为 `[-8, -4, -2, 0, 1, 2, 3]`），策略端启动时加：

```bash
... --motion-tolerance-s 0.015 --motion-late-extrap-s 0.012
```

- 参考延迟 = 3 × 20 ms + 15 ms = 75 ms（原版 v1.1 是 80 + 40 = 120 ms）。
- `--motion-late-extrap-s`：要取的时刻比缓冲区最新一帧还新时，按最近两帧的变化往前推，最多推这么久；原来的做法是停在最新一帧、速度置零。
  默认 0（关闭，行为和原版一样）。实现在 `integration/sim2real/late_extrap.py`，补丁里只是在 `_fill_sample_frames_locked` 末尾调用它。
- 前提是发布端按新样本触发（约 90 Hz）并带头显时间戳；原版 30 Hz 定时发布时相邻两帧隔 33 ms，容错不能降到 15 ms。
- 日志里 `[age]` 那一行会多出一段：有多少拍迟到、其中多少拍超过了外推上限（这些拍参考仍会停顿）。后者明显大于 0 时把容错调大。
- 核对补丁是否生效：`python tools/check_late_extrap.py --sim2real_dir <打过补丁的 sim2real>`，期望“patch on”一行的差接近 0。

## 3c. 进策略之前的整条链路：定版配置和核对

“进策略之前”指：PICO 样本 → 重定向 → 打包发布 → 网络 → 策略端缓冲区 → 重采样成窗口。定版配置只有三个开关，其余都是默认值：

```bash
# 发布端（pico_retarget_pub.py）：输入闸门 + 上下半身分开的求解 + 按关节限速。按样本发布和头显时间戳打了补丁就生效，不用开关
... --robust-retarget enforce
# 策略端：容错 15 ms，迟到时最多外推 12 ms
... --motion-tolerance-s 0.015 --motion-late-extrap-s 0.012
```

`--robust-retarget enforce` 的默认设置（2026-12-18 根据真实 PICO 实录改过，见 `docs/real_pico_check.md` 第 5 节）：

- **求解改成上下半身分开**（`--robust-solver split`，2026-12-18 起为默认；依据见 `docs/real_pico_check.md` 第 5c 节）。
  原版 GMR 把全身放在一起求解，手臂够不到目标时（例如向后的大绕环之后）会把躯干和腿拖歪：两份真实数据里各有约 1 秒躯干的参考错了 30–40°。
  现在先解骨盆、腿、躯干，再固定住它们单独解手臂；每个阶段迭代一次；下半身的起点用缓存的前两帧外推；手臂卡住时从自然姿态重解。
  每帧约 1.1 ms（原版 GMR 2.4 ms）。动态动作里腿和原版的差均方根 0.7°，腿的最高速度不变。
  - `--robust-solver stock`：换回和原版 GMR 完全一样的求解。
  - `--no-robust-split-table1`：再省约 0.25 ms，但腿最快的动作会被削弱（最高速度从 20 降到 14 rad/s），不建议。
  - 之前的快速求解（`--robust-solver fast`）在真实数据上偏离原版较多，不建议。
- **输出限速按关节设**，数值取宇树 URDF 的电机上限（髋 yaw 和腰 yaw 32、髋 roll 和膝 20、髋 pitch 看机型是 32 或 20、踝和腰 roll/pitch 30、肩肘 37、腕 pitch/yaw 看机型是 22 或 27 rad/s；出处见 `docs/g1_motor_limits.md`），
  手腕三个关节再压到 10 rad/s。真实实录上腿没有一帧被限速，手腕最快从 74 降到 10 rad/s。
  - `--robust-g1-mode <mode_machine>`：填了就按机型取髋 pitch 和腕的电机；不填（0）按较低的取。
  - `--robust-wrist-vel-limit`（默认 10）、`--robust-arm-vel-limit`（默认 0 = 不额外限制）：手腕 / 肩肘再压到多少。
  - `--robust-vel-limit <x>`：大于 0 时所有关节统一用 x，覆盖上面几项。
- **限速只作用在输出上**，求解器自己的状态不受影响，所以没被限速的关节和不限速时完全一样。
- 输入闸门不变。想只统计不干预用 `monitor`。

日志里 `[robust-retarget]` 那一行末尾会列出被限速最多的几个关节。**如果里面出现髋、膝、踝，说明限速削到了腿，请告诉我。**
真实数据的评估工具是 `tools/eval_real_pico.py`。

整条链路连起来的核对工具（两侧都是真实代码，只有 PICO 和网络是模拟的；结果和结论见 `docs/prepolicy_check.md`）：

```bash
python tools/check_prepolicy_chain.py --config new   --sim2real_dir <打过补丁的 sim2real> --gmr_dir <GMR>/general_motion_retargeting --motion <G1 动作>
python tools/check_prepolicy_chain.py --config stock --sim2real_dir <没打补丁的 sim2real> --gmr_dir ... --motion ...
python tools/check_prepolicy_chain.py --config new --oracle ...     # 对照：发布端直接发真值，误差应接近 0
```

## 3d. 录 PICO 原始数据（用来在真实数据上核对上面这条链路）

`tools/record_pico_raw.py` 是单文件，只依赖 numpy 和 PICO 的 `xrobotoolkit_sdk`，不需要 GMR、sim2real、机器人。拷到接 PICO 的电脑上，
在装了 XRoboToolkit Python 绑定的环境里运行（和 sim2real 发布程序同一个环境）：

```bash
python record_pico_raw.py --out rec/ --note "操作者身高 1.75，场地 3x3 米"   # 按提示做 9 段动作，共 135 秒，自动结束
python record_pico_raw.py --check rec/pico_raw_xxx.npz                      # 重新看检查结果
```

- 每个原始样本录一次（约 90 Hz），位置和朝向按 SDK 原样保存，同时存头显时间戳和电脑发现这一帧的时刻。
- 录完打印检查结果：频率、间隔、时间戳是否可用、静止时的抖动、骨长是否稳定。带 `[!!]` 的行说明这一项有问题。
- 第一段和最后一段的静止不要省，抖动是用它们量的。Ctrl-C 可以提前结束，已录的数据照样保存。
- 读取和换成 GMR 输入：`tools/pico_raw_recording.py`（`load_raw`、`gmr_input_from_raw`，变换和 GMR 的 `coordinate_transform_unity_data` 逐点对照过）。

## 4. 训练端（MimicLite）

学生策略的三个参考观测（根位置、根朝向、关节角）改成来自预测版参考流；奖励、终止条件、教师和评价网络用的特权观测不变，仍然读真值。
预测是在训练环境里在线算的：每步从真值动作库取历史 → 加观测噪声 → 预测器 → 写进 `lead_*` 缓冲区。不需要另外准备一份动作库。

接入步骤：

1. 本仓库装进 MimicLite 的环境：`pip install -e /path/to/teleop-lead`。
2. `integration/mimiclite/lead_tracking.py` 拷到 `mimic_lite/tasks/lead_tracking.py`，并在 `mimic_lite/tasks/__init__.py` 末尾加一行 `from . import lead_tracking`。
3. `integration/mimiclite/lead_ref.yaml`、`student_f1.yaml`、`student_f0.yaml`、`student_f3.yaml` 拷到 `cfg/task/patches/`；把 `lead_ref.yaml` 里的 `lead_ckpt`、`lead_mjcf` 填成实际路径。
4. `integration/mimiclite/stages/*.yaml` 拷到 `cfg/stages/`。

训练两组（其余参数照你们现在的命令）：

```bash
# A 组：窗口缩短到 1 帧未来，观测是真值（落地顺序里的第 3 步，不依赖预测器）
... train_sequential.py task=tracking-base task/robot=g1 backend=mjlab stages=v1_1_f1 ...
# 前瞻 60 ms：窗口缩短到 3 帧未来（原版是 4 帧、80 ms），部署端延迟 = 60 ms + 容错（student_f3.yaml）
... train_sequential.py task=tracking-base task/robot=g1 backend=mjlab stages=v1_1_f3 ...
# 窗口到 0：当前帧 = 最新帧，跟踪它的下一帧，学生自己外推 20 ms，不用预测器（student_f0.yaml）
... train_sequential.py task=tracking-base task/robot=g1 backend=mjlab stages=v1_1_f0 ...
# B 组：和 A 组同样的窗口，观测来自预测版
... train_sequential.py task=tracking-base task/robot=g1 backend=mjlab stages=v1_1_lead ...
```

方案文档里的 C 组（“真值提前 20 ms”）在训练里和 A 组是同一个策略：训练环境里没有延迟的概念，两者的观测都是真值。
三组的区别在部署或带延迟的评估里才出现：A 不加预测；“A 的策略 + 部署时加预测”是不重训就能试的中间方案；B 是联合训练过的。

### 自检（第一次运行时看日志）

- 启动后应打印一行 `[lead] 自检：预测版与真值的关节角平均差 … rad`。合成数据上这个数约 0.01 rad，真实动作库上会不同；
  为 0 说明学生读到的还是真值（会报错），超过 0.2 也会报错（多半是关节顺序、MJCF 或检查点对不上）。
- 把 `lead_frames` 设成 0、三个 `lead_noise_*` 设成 0 跑一小段：这时 B 组读到的参考与 A 组相同（只差观测噪声的随机数），训练曲线应与 A 组基本重合。这是检查接入有没有错的最直接办法。
- 看 `command_step` 的耗时：每步多取 21 帧历史并跑一次预测器，会比原来慢一些，具体多少要在服务器上量。

### 这部分还没做的

- 方案里“学生的辅助目标”（从预测版窗口还原真实的当前参考、预判 +2 到 +16 帧）没有实现。v1.1 的学生本来就在学教师对未来的内部编码，先看 B 相对 A 是否退步，再决定要不要加。
- “观测先用真值、再逐步换成预测版”的课程没有实现；可以用 `lead_frames=0` 训练前两个阶段、最后一个阶段换成 1 来近似。
- 一个环境里所有窗口帧的噪声每步重新采样；真实链路里一帧发出去之后就不再变。

## 4b. 前瞻 60 ms，外推用真值监督（当前定下的训练方案）

部署端定的是“前瞻 60 ms、容错 15 ms、迟到时短外推”（见 3b 的 (d)）。训练端对应两处改动，都只改训练，部署的模型接口不变：

| 改动 | 学生得到什么 | 真值用在哪里 | 文件 |
|---|---|---|---|
| 模拟迟到 | 窗口最远一帧（+3）有 30% 的拍是“迟到后外推”出来的，公式和部署端相同 | 教师、奖励、评价网络照常读真值 | `integration/mimiclite/late_tracking.py`、`student_f3_late.yaml` |
| 未来预测头 | 无（只在训练时存在，部署时不导出） | 从学生的潜变量预测教师的长指令：窗口内各帧的真值，以及窗口外的 +4、+8、+12、+16 步 | `integration/mimiclite/future_head.patch` |

接入步骤（在装好 MimicLite 的训练环境里）：

```bash
pip install -e /path/to/teleop-lead                       # 本仓库装进训练环境
cd /path/to/mimic-lite
git apply /path/to/teleop-lead/integration/mimiclite/future_head.patch      # 对 3253810 生成；失败时加 --3way
echo 'from integration.mimiclite import late_tracking  # noqa: E402,F401' >> mimic_lite/tasks/__init__.py
cp /path/to/teleop-lead/integration/mimiclite/student_f3.yaml /path/to/teleop-lead/integration/mimiclite/student_f3_late.yaml cfg/task/patches/
cp /path/to/teleop-lead/integration/mimiclite/stages/v1_1_f3.yaml /path/to/teleop-lead/integration/mimiclite/stages/v1_1_f3_future.yaml cfg/stages/

cd /path/to/teleop-lead
python tools/check_future_head.py        # 约 1 分钟，不需要 GPU；最后一行应是 all checks passed
pytest -q tests/test_mimiclite_future_head.py tests/test_mimiclite_late_tracking.py
```

训练两组做对比（其余参数照你们现在的命令）：

```bash
... train_sequential.py task=tracking-base task/robot=g1 backend=mjlab stages=v1_1_f3 ...          # 对照：同样的窗口，没有这两处改动
... train_sequential.py task=tracking-base task/robot=g1 backend=mjlab stages=v1_1_f3_future ...   # 两处改动都开
```

第一次运行看这几处日志：

- 启动后一行 `[late] 自检：最远一步（+3）外推帧与真值的关节角平均差 … rad`。这个数应当很小（外推只有几毫秒）；超过 0.2 会直接报错。
- `adapt/future_loss`（train、adapt 阶段）和 `actor/future_loss`（finetune 阶段）：预测头的损失。目标是归一化过的，所以 1 表示“和猜平均值一样”，越接近 0 越好。
- `adapt/future_loss_step/+4`、`…/+8`、`…/+12`、`…/+16`：窗口之外各步的损失。这几个数直接回答“从过去能推出多远的未来”，预期是越远越大。
- `adapt/priv_loss`：学生潜变量和教师潜变量的差，原来就有。和对照组比，看预测头有没有让它变差。

**导出部署配置后必须做的一步。** MimicLite 的 `play.py` 导出时把 `motion.future_steps` 写成教师的窗口（最远 +16 步），
而 sim2real 的缓冲区延迟 = 这里面最大的一步 × 20 ms + 容错。不处理的话，学生只看到 +3，部署时却要等 320 ms。
另外带 `late_` 前缀的观测项名 sim2real 不认识。导出后跑一次：

```bash
python tools/fix_deploy_yaml.py policy-xxxx.yaml      # 写出 policy-xxxx-deploy.yaml，原文件不动；部署时用新文件
```

它只改两处：`motion.future_steps` 缩到学生实际用到的 `[-8,-4,-2,0,1,2,3]`，`late_` 观测项名改回原名。策略网络不动。

可调的量：`algo.future_coef`（预测损失的权重，现在是 0.5，没有调过）、`late_prob`（迟到概率，现在 0.3）。只想开其中一处时，按 `v1_1_f3_future.yaml` 开头的注释改。

验证到哪一步：

- 预测头：用 MimicLite 自己的训练类在合成数据上跑过三个阶段。损失下降（40 次迭代从 0.99 到 0.42）；梯度只进学生编码器和预测头；部署用的策略里没有它的参数；
  开关关闭时，三个阶段训练 3 步后的参数和没打补丁的代码逐位相同。
- 模拟迟到：数学部分对照了 scipy 和部署端的代码；取数、坐标变换、三个观测项的替换用 MimicLite 自己的类在假数据上核对过；新配置在 MimicLite 的配置树里合成过，
  和 `v1_1_f3` 相比只多出预期的那几项，教师的长指令仍是原版读真值的观测项。
- 没有验证的：没有在仿真环境里真正训练过（这里没有 GPU）。所以这两处改动对跟踪效果有没有帮助、`future_coef` 取多大合适、每步多出来的耗时，都要在服务器上看。
  多卡训练时预测头走的是和其他网络相同的同步方式，但没有实际跑过多卡。
  MimicLite 在 mjlab 后端会把观测项编译后再运行，新加的三个观测项在编译模式下也没有跑过。

## 4c. 误差反馈 + 脚的关键点奖励（保住手的精度，主要提升脚的落点和下半身动态）

在 4b 的基础上再加两处，只改训练端；对照组就是 4b 的 `stages=v1_1_f3_future`。

| 改动 | 内容 | 文件 |
|---|---|---|
| 误差反馈 | 脚、膝、手腕在各自躯干朝向系里的位姿误差（当前步和下一步，108 维，带噪声）作为一组观测 `feedback`，**只进教师和学生的动作网络**，不进编码器 | `integration/mimiclite/ee_feedback.patch`（打在 future_head.patch 之后）、`ee_feedback.yaml` |
| 脚的关键点奖励 | 给脚单独加一组位姿跟踪奖励，写法和已有的手臂关键点奖励相同；手臂那组不动 | `integration/mimiclite/foot_keypoint_reward.yaml` |

```bash
cd /path/to/mimic-lite
git apply /path/to/teleop-lead/integration/mimiclite/future_head.patch
git apply /path/to/teleop-lead/integration/mimiclite/ee_feedback.patch
cp /path/to/teleop-lead/integration/mimiclite/ee_feedback.yaml /path/to/teleop-lead/integration/mimiclite/foot_keypoint_reward.yaml cfg/task/patches/
cp /path/to/teleop-lead/integration/mimiclite/stages/v1_1_f3_future_fb.yaml cfg/stages/
python /path/to/teleop-lead/tools/check_ee_feedback.py        # 最后一行应是 all checks passed
... train_sequential.py task=tracking-base task/robot=g1 backend=mjlab stages=v1_1_f3_future_fb ...
```

已核对（合成观测，MimicLite 自己的训练类）：开关关闭时和不打这个补丁逐位相同；打开后动作网络的输入多 108 维、编码器的输入不变；
学生的潜变量对 `feedback` 的梯度为零；`feedback` 被归一化；部署策略多一个 `feedback` 输入。
**没有核对**：两个 yaml 在真实任务里能否被框架正确装配（新观测组、奖励项的名字），以及对跟踪效果的影响，都要在训练环境里跑才知道。
部署端每个控制周期要自己算这 108 维（正运动学 + 参考），定义、顺序必须和训练一致。输入维度变了，三个阶段都要从头训。

## 重定向网络：坐标系朝向、手腕、地面高度（2026-12-21）

- **坐标系的朝向**（`--heading stable`）：网络的输入、前帧、输出都放在跟着人转的坐标系里，原来它的朝向每帧由左右髋连线的水平投影算。
  髋连线接近竖直时（侧躺、侧手翻和侧空翻的中途）朝向会在一两拍里转几十上百度，网络的输出跟着跳（`tools/heading_stability.py` 统计各数据集里有多常见）。
  新的朝向随时间连续（`rotonet.stable_heading`）：髋连线水平时和原来逐帧相同，竖起来时保持住，之后每秒最多追回 240°；
  训练时在朝向不可信的姿势上给坐标系加随机转角。网络文件里记了用的是哪一种（`heading`），各评估工具会自动按它来。运行层要对到来的样本逐个跑同一个滤波。
  第二种做法 `--heading hold`（`rotonet.held_heading`）：髋连线的水平程度低于 0.35 就保持，回到 0.6 以上一步接回逐帧朝向。姿势可信时坐标系永远是标准朝向，
  这些样本的训练输入和 `raw` 逐位相同；只有保持状态的样本加随机转角。代价是每次接回的那一拍坐标系会转一个角度。
  `full_v2`（stable + mirror）突变从 13 拍降到 2 拍，但关节角精度掉了约 13%（手臂更多），所以两种做法各单独训一版再比。
- **左右镜像**（`--mirror`）：训练时随机把一半的样本左右镜像（人体点和机器人姿态一起；开头会用正运动学核对模型能不能这样镜像）。
  BONES-SEED 本来带镜像片段，100STYLE、LAFAN1 和小数据集没有；`full_v1` 对同一段动作和它的镜像给出的脚踝位置相差约 7–8 mm（和它的总误差同一量级）。
  后来查明这个前提不成立：BONES-SEED 里原片段的标签镜像后和镜像片段的标签本来就差脚踝 5.8 mm、腿 1° 左右（`tools/mirror_label_check.py`），
  也就是 roto 的两个解之间自身的差别；网络的“不对称”主要是如实学到了它。镜像扩充没有带来好处，不再使用。
- **手腕**（`pico2g1/wrist.py`）：解析求解参照上一拍取最近的解。原来目标转过 ±180° 时会从一侧限位直接跳到另一侧（一拍 226°）。换一段动作时调用 `reset()`。
- **脚部的站立标定**（`rotonet.calibrate_feet` / `apply_foot_calibration`）：真实 PICO 录制里，PICO 的人体模型右小腿比左小腿短 7.8 mm（两脚踩实时右踝一直比左踝高约 10 mm），
  而且“踝→脚尖”这条线比训练骨架的平放姿态多朝下 2.8°（左）、4.6°（右）。`full_v1` 把它看成“脚跟略微抬起”，站立时脚和骨盆偏高约 12 mm
  （它在脚贴近地面时不看“站立时脚踝高度”这个输入，所以调那个输入修不了）。修法在输入端：操作者平脚站直几秒，量出左右小腿长和每只脚多朝下的角度，
  之后每一帧把小腿调成一样长、把脚尖点绕脚的横轴转回去。修完后站立脚高 38–40 mm、脚是平的；整段录制里踩实时的脚高是 38（37..40）mm。不需要重训。

## 5. 预测版动作库（可选）

```bash
python -m qlead.make_library --ckpt runs/qlead/best.pt --data /data/any4hdmi/lafan --out /data/any4hdmi/lafan-lead20 --lead 0.02
```

输出的数据集和原数据集帧数、帧率、文件相对路径都相同，第 n 帧 = 只用 t_n − lead 及以前的数据对 t_n 的预测。
MimicLite 训练用不到它（训练端是在线算的，两者在同一帧上的结果一致，测试里对照过）；它的用途是把预测版和真值并排回放，直接看预测的质量。
注意 manifest 里的 `mjcf` 字段原样照抄，如果它是相对路径，换目录后要改。

## 已知的限制

- 所有精度数字都来自合成数据。真实动作库上的幅度、抖动，以及预测版参考对策略的影响，都要在服务器上测。
- 预测器的输入噪声模型是逐帧独立的高斯噪声，和 PICO、重定向的真实误差（慢漂移、偶发跳变）不一样。有了发布端录到的真实 `qpos` 流之后，建议用 `--init` 在上面微调。
- 根朝向没有用线性外推基线，快速转身时朝向的幅度可能不足。
- `LeadRetarget` 用进入 `retarget()` 的时刻作为样本时间，和 sim2real 用的 `pico_recv_time_ns` 是同一时刻附近，但不是 PICO 的采样时刻。
