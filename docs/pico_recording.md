# 用 PICO 录制重定向网络的训练数据

目的：录下“PICO 输出的 24 点人体位姿”，离线交给 GMR 算出对应的 G1 `qpos`，得到 (输入, 标签) 配对，用来训练 `pico2g1`。
录的时候不需要机器人，不需要跑策略，也不需要人工标注。

本文的流程没有在真实设备上跑过。其中的工具都有测试，但和 PICO、sim2real 的对接要在实际机器上确认，第 2 节就是做这件事的。
遇到文中没有写到的报错，不要硬往下做，把完整输出反馈给方案负责人。

分工：第 1–5 节（录制和求标签）在遥操作电脑上做，录制的人照着做即可；第 6–7 节（训练、评估、上线）在训练服务器上做，可以由另一个人负责。

## 0. 获取代码

工具都在这个仓库里：

```bash
git clone https://github.com/mo704507064/g1-pico-teleop.git teleop-lead
```

录制和求标签只用到仓库里的纯 Python 代码，依赖 numpy，不需要安装，也不需要 torch。下文用 `$TL` 表示这个目录的路径。

## 1. 需要什么

| 项目 | 说明 |
|---|---|
| 设备 | 平时遥操作用的那套：PICO 4 Ultra、追踪器、电脑上的 XRoboToolkit 服务 |
| 软件 | 能正常运行 `sim2real/teleop/pico_retarget_pub.py` 的环境（里面有 GMR） |
| 本仓库 | 克隆到遥操作电脑上；录制和标注只用到 numpy，不需要 torch |
| 场地 | 约 3 m × 3 m 的空地，地面平整，四周没有会绊到的东西 |
| 人 | 实际要遥操作的那个人来录。第一版只录一个人，用一个固定的身高参数 |

身高参数很重要：GMR 按 `--actual-human-height` 缩放人体，同样的输入在不同身高参数下得到的 `qpos` 不同。
录制、标注、以后上线，这三处必须用同一个值。下面用 `H` 表示（例如 1.70）。

## 2. 准备和试录（约 30 分钟，只做一次）

### 2.1 打补丁

```bash
cd /path/to/sim2real
git apply /path/to/teleop-lead/integration/sim2real/sim2real_90hz.patch
```

补丁针对 sim2real 的 `bb9ceee` 提交。打不上时对照补丁手工改 `sim2real/teleop/pico_retarget_pub.py` 一个文件就够录数据用
（另一个文件 `motion_buffer.py` 是策略端的，录数据用不到）。

### 2.2 让发布脚本能找到本仓库

sim2real 用 uv 的环境启动发布脚本，在命令前加 `PYTHONPATH`：

```bash
export TL=/path/to/teleop-lead
PYTHONPATH=$TL uv run --project venv/pico sim2real/teleop/pico_retarget_pub.py --help
```

能打印出帮助，并且里面有 `--record-inputs-dir`、`--stamp-source`，说明补丁和路径都对了。
`venv/pico` 是 sim2real 文档里的环境名，以你们实际的为准。

### 2.3 试录 1 分钟

```bash
PYTHONPATH=$TL uv run --project venv/pico sim2real/teleop/pico_retarget_pub.py \
  --robot g1 --actual-human-height H --skip-retarget --no-viewer --record-inputs-dir rec/test
```

- 发布脚本启动后处于暂停状态。戴好设备站定，按手柄的 **X 键**开始，终端会打印 `paused toggled to False`。
- 随便活动 1 分钟，再按 X 暂停，然后 Ctrl+C 退出（退出时会把数据写盘）。
- `--skip-retarget` 让每拍只做坐标变换、不解 IK，所以跟得上 PICO 的 90 Hz。

### 2.4 看两处输出

发布脚本每 5 秒打印一行 `[publish] … [gate] …`：

- 频率应在 90 Hz 附近。只有 30–40 Hz 说明每拍太慢，先确认 `--skip-retarget` 和 `--no-viewer` 都加了。
- `stamp=pico` 表示头显时间戳通过了检查；`stamp=recv (fell back)` 表示没通过，退回了读取时刻。后者也能录，只是时间戳的抖动大一些，请把这一行记到交付记录里（见第 9 节）。
- `pico gap` 的 p50 应在 11 ms 左右。

然后检查录到的数据：

```bash
python $TL/tools/check_recording.py rec/test
```

各项前面是 `[ok]` 就可以正式录了。出现 `[!!]` 时对照第 4 节。

## 3. 正式录制

### 3.1 规则

- **每段 3–5 分钟，一段一个目录**：`rec/s01`、`rec/s02` …。每段重新启动一次发布脚本（改 `--record-inputs-dir`），段间休息。
- **每个动作做三种速度**：慢（像打太极）、正常、尽量快。快动作是重点，网络在快动作上最容易跟不上。
- **朝各个方向做**：同一组动作，身体转 90° 再做一遍，不要一直面朝一个方向。
- **留出静止**：每段开头和中间各站定不动 5–10 秒。网络要学会人不动时输出也不动。
- **动作连起来做**：不要每个动作之间都回到立正，实际遥操作时动作是连续过渡的。
- **不要出追踪范围**：追踪丢失时的数据是坏的。感觉追踪不稳（画面里的身体乱跳）就停下来重新校准，那一段重录。
- **安全**：戴着头显看不到周围，快动作和转身时旁边留一个人看着。

### 3.2 内容安排

训练集约 50 分钟，验证集约 10 分钟。

| 段 | 内容 | 时长 |
|---|---|---|
| s01 | 站立、慢速全身活动：耸肩、转头、转腰、原地踏步、重心左右移 | 4 min |
| s02 | 手臂伸展：前、侧、上、下、背后各方向伸直和收回；双臂同时和交替 | 5 min |
| s03 | 手臂画圈和交叉：大圈、小圈、胸前交叉、过头、摸对侧肩膀和膝盖 | 5 min |
| s04 | 腿：抬膝、前踢、侧踢、后踢、单腿站立、弓步 | 5 min |
| s05 | 蹲和起：半蹲、深蹲、蹲着移动、蹲下够地面、起身 | 5 min |
| s06 | 躯干：前弯、后仰、侧弯、扭转、俯身同时伸手 | 4 min |
| s07 | 行走：前进、后退、横移、斜走、小碎步、快走、急停 | 5 min |
| s08 | 转身：原地转、边走边转、快速转身 90° 和 180° | 4 min |
| s09 | 高动态：出拳、快速挥臂、跳、跑两步急停、快速蹲起 | 5 min |
| s10 | 任务动作：你们实际要遥操作的动作（搬、推、够高处、够低处等） | 8 min |
| v01 | 验证：自由发挥，把上面的动作随意组合，不照顺序 | 5 min |
| v02 | 验证：以高动态和任务动作为主 | 5 min |

验证段不要照着训练段的顺序做，否则测不出网络对没见过的组合的表现。

### 3.3 每段录完马上检查

```bash
python $TL/tools/check_recording.py rec/s07
```

不合格的段当场重录，比事后发现再补省事得多。

## 4. 检查结果怎么看

| 输出项 | 正常 | 不正常时 |
|---|---|---|
| rate | 85–92 Hz | 明显偏低：确认 `--skip-retarget --no-viewer`；电脑负载是否过高 |
| dropped samples | 小于 3% | 偏高：无线链路不稳，让头显离路由器近一些，换干扰少的信道 |
| frozen frames | 接近 0 | 偏高：追踪卡住过，那一段重录 |
| jumps | 0 | 不为 0：追踪跳变（丢失后重新锁定）。看打印的时刻，少量可以接受，多了重录 |
| hand speed p99 | 快动作段应到 3 m/s 以上 | 太低：动作不够快，补录 |
| time share: still | 每段 2% 以上 | 没有静止片段：补一些站定不动 |
| height | 蹲的段落里最低值应明显低于中位数 | 没变化：蹲得不够深 |

高度和转向两项假设数据是 z 轴朝上的。如果 height 的数值明显不像骨盆高度（比如接近 0 或是负数），把输出记到交付记录里，其余各项不受影响，可以继续录。

所有段录完后，整体看一遍覆盖情况：

```bash
python $TL/tools/check_recording.py rec/s01 rec/s02 rec/s03 rec/s04 rec/s05 rec/s06 rec/s07 rec/s08 rec/s09 rec/s10
```

希望看到：总时长 45 分钟以上；fast hands 和 fast feet 各占 5% 以上；walking 占 10% 以上。这几个数是经验值，不是硬指标。

## 5. 离线求标签

在有 GMR 的那个环境里（和发布脚本同一个）：

```bash
cd /path/to/sim2real
for s in s01 s02 s03 s04 s05 s06 s07 s08 s09 s10; do
  PYTHONPATH=$TL uv run --project venv/pico python -m pico2g1.label \
    --inputs rec/$s --out pairs/train --tgt_robot unitree_g1 --human_height H
done
for s in v01 v02; do
  PYTHONPATH=$TL uv run --project venv/pico python -m pico2g1.label \
    --inputs rec/$s --out pairs/val --tgt_robot unitree_g1 --human_height H
done
```

- `--tgt_robot` 要和发布脚本里 GMR 用的机器人名字一致（G1 是 `unitree_g1`）。
- 每帧解一次 IK。按 GMR 论文里每秒 35–45 帧的速度估算，60 分钟数据（约 32 万帧）要 2–3 小时；多开几个终端分段并行可以缩短。实际速度以你们机器为准。
- 结果是 `pairs/train/pairs_*.npz` 和 `pairs/val/pairs_*.npz`。

## 6. 训练和评估

把 `pairs/` 目录拷到训练服务器（`scp -r pairs user@服务器:~/`），在 `teleop-lead` 的 conda 环境里：

```bash
python -m pico2g1.train --data ~/pairs/train --val ~/pairs/val \
  --mjcf ~/data/any4hdmi/g1-mode_13_15.xml --out runs/p2g --steps 30000 --batch 512

python -m pico2g1.evaluate --ckpt runs/p2g/best.pt --data ~/pairs/val --mjcf ~/data/any4hdmi/g1-mode_13_15.xml
python -m pico2g1.evaluate --ckpt runs/p2g/best.pt --data ~/pairs/val --mjcf ~/data/any4hdmi/g1-mode_13_15.xml --stride 2
```

`--mjcf` 用和 GMR 输出的 `qpos` 关节顺序一致的 G1 模型；`tools/download_any4hdmi.py` 下载到的那个可以用，前提是 GMR 的 G1 是 29 自由度、关节顺序相同。
训练一开始如果报“MJCF 关节数与数据不一致”，说明两边的模型不同，把完整报错反馈给方案负责人。

评估输出的几项和建议的验收线（是起点，不是定论）：

| 项 | 建议 | 说明 |
|---|---|---|
| 关节误差 | 1° 以内 | 和 GMR 结果的平均差 |
| 手腕、脚踝位置误差 | 1 cm 以内 | 末端最重要 |
| 抖动比 | 1.3 以内 | 输出的抖动相对 GMR 输出的倍数；合成数据上带噪声时是 2.15，这一项要重点看 |
| 推理耗时 | 3 ms 以内 | 90 Hz 的周期是 11 ms |

不达标时的处理：

- 误差集中在某类动作：补录那类动作，重新标注和训练。
- 抖动比偏高：训练时加大 `--w_vel`（默认 5，可以试 10、20），或加大 `--K`（默认 8）。
- 快动作误差大：补录快动作；检查 `check_recording` 里 fast hands 的占比。

## 7. 上线前

达标后先在仿真里接上策略试，不要直接上真机：

```bash
PYTHONPATH=$TL uv run --project venv/pico sim2real/teleop/pico_retarget_pub.py \
  --robot g1 --actual-human-height H --no-viewer --retarget-ckpt runs/p2g/best.pt
```

网络历史不足的头几帧会自动用 GMR 的结果。和只用 GMR 时对比机器人的动作是否一致、是否更抖。

## 8. 时间估计

| 步骤 | 时间 |
|---|---|
| 准备和试录 | 约 30 分钟 |
| 正式录制（含休息和重录） | 约 2 小时 |
| 离线求标签 | 2–3 小时，可并行，不用人守着 |
| 训练和评估 | GPU 上的耗时没有实测过 |

## 9. 交付记录

录制的人做完第 1–5 节后，把下面这些交给负责训练的人：

| 内容 | 说明 |
|---|---|
| `rec/` 目录 | 所有段的原始录制（`s01`–`s10`、`v01`、`v02`） |
| `pairs/train`、`pairs/val` | 求好标签的配对数据（如果第 5 节也由录制的人做） |
| 身高参数 `H` | 录制和求标签时用的 `--actual-human-height` |
| 操作者 | 谁录的，实际身高 |
| 试录时的 `[gate]` 那一行 | 原样复制，尤其是 `stamp=` 后面是 `pico` 还是 `recv` |
| 每段的 `check_recording` 输出 | 原样复制；有 `[!!]` 的段注明是否重录过 |
| sim2real 的版本 | `git rev-parse --short HEAD` 的输出；补丁是直接打上的还是手工改的 |
| 异常情况 | 追踪丢失、重新校准、中途报错等，记下发生在哪一段 |
