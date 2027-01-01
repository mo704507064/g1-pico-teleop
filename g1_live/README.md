# G1 实时遥操作

都跑在 G1 自带的电脑上，进程之间用本机 ZMQ：

| 进程 | 做什么 | 挂了会怎样 |
|---|---|---|
| `run_pico` | 不停地读 PICO，每个样本发一次 | 当作断流：参考减速停住，久了回站立 |
| `run_motion` | 样本 → 踩着的脚不让滑（`pico2g1/foot_hold.py`）→ v7 → 腿部保护、最小步宽、手腕、断流处理、手部保护 → 每 20 ms 一帧参考 | 控制进程自己把参考减速停住，0.5 秒后慢慢回站立 |
| `run_control` | 机器人状态 → 策略 → 电机目标角；状态机和保护 | 不再发指令（见“没验证的”） |
| `run_sim` | 仿真的 G1，代替真机 | — |

- 时间：所有进程按 CLOCK_MONOTONIC 的整 20 ms 走。第 k 拍的参考是“整拍 − 15 ms”那一刻的真人（15 ms 容错）；控制进程晚 `--lead-ms` 开始，等动作进程算完。75 ms 缓冲 = 60 ms 前瞻 + 15 ms 容错，另加 lead 和计算时间。
- 每次运行都会在 logs/ 里存两份：机器人和参考（.npz）、PICO 原始数据（_pico.npz）。小结最后一行是 PICO 数据的频率和卡顿次数：走路之前 100 ms 以上的卡顿要是 0 次。换人测试后把两份都发回来。
- 头显摘下、睡着、切到后台过，或者换了人：先按 Y 重新标定再跟随（2026-12-27 实测：睡 32 分钟后地面高度变了 12 cm，时钟差了 143 ms）。脚的高度差超过 5 cm 时程序会拒绝开始；跟随中断流超过 5 秒会自动停止跟随、回到站立。
- 操作：X 标定（站直不动）→ A 站立（吊着）→ A + B 跟随 → X 开始跟真人，再按 X 回到站立，B 阻尼。
- 保护（进阻尼）：状态超过 40 ms 没更新、身体倾斜和参考差超过 50° 且连续 3 拍、策略给坏值、关节速度读数离谱、连续 5 拍超时。阻尼时 kp = 0，kd 至少 3（宇树控制器 Passive 状态的值）。
- 最小步宽（`pico2g1/step_guard.py`）：两脚中心左右不到 10 cm（慢动作）～14 cm（快动作）时，两条腿一起稍微外张，免得摆动的脚绊到另一条腿。所以真人两脚交叉、一字步时，机器人的脚不会交叉。只用当前拍，不增加延时；每拍约 0.015 ms。默认开着；`CROSS=1 bash start.sh …` 关掉它，脚可以交叉——只配策略 T10 及以后（训练时学过躲开另一条腿），不要配 T9。
- 不截断目标角：策略靠目标越过限位来出力矩，截断会站不稳。

| 脚本 | 用途 |
|---|---|
| `test_speed.sh` | 在 G1 上测速度，不连机器人 |
| `start.sh sim / pico / real` | 一键启动：全仿真 / 真 PICO + 仿真机器人 / 真机 |
| `check.sh sensors` | 只读传感器，不发指令（`check_robot.py`） |
| `check.sh delay` | 吊着实测延时（`measure_delay.py`）；`delay-sim` 用仿真检查方法本身：0 / 10 / 20 / 30 ms 量出来差 2 ms 以内 |
| `check.sh motor` | 吊着量电机模型（`measure_motor.py`）：阶跃响应、刚度、阻尼、干摩擦；`motor-sim` 用仿真走一遍 |
| `python -m g1_live.view 日志.npz` | 回放记录（`record.py` 存的） |
| `python -m g1_live.score 日志.npz` | 用评分表 `robot/card.json` 的指标给真机记录打分，和仿真成绩 `robot/sim.json` 逐项比；差 25% 以上会标出来 |
| `python tools/robot_from_logs.py --models models --walk 日志.npz --hung …_motor_fit.npz --weight 公斤` | 从真机记录更新参数表 `robot/g1.json`（训练、考试、仿真都用它） |
| `HOLD=0 bash start.sh …` | 关掉“踩着的脚不让滑”，只用来对比；`python -m g1_live.check_feet --models models --rec 录制.npz` 量滑多少 |
| `python -m g1_live.check_legs --rec 录制.npz --models v7=models` | 映射出来的腿：脚抬到人的几成、落地弹起和滑、腿抖，逐步量；不接机器人 |
| `LIKE=1 bash start.sh sim` | 仿真的电机按 `robot/g1.json` 来，默认是理想电机 |

`models/` 要有 policy.onnx、policy.json、retarget.onnx、retarget.json，由 `export_models.py` 导出（要 torch 和 PartyMimic）。完整步骤见《G1遥操作测试验证部署方案.docx》。

## 没验证的
- 真机：这套程序的实际延时、宇树接口的行为（包括控制进程退出后电机怎么办）。2026-12-29 另一套程序（GMR + f3）的真机记录显示：从读状态到出力约 10–15 ms，膝和髋俯仰实际出力约为电机报告值的 84%。
- 换人、换动作：目前只用过一份 134 秒的录制。
