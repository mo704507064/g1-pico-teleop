# PICO → 宇树 G1 全身遥操作

戴 PICO 头显和追踪器的人怎么动，G1 就实时跟着怎么动。目标按重要程度：走路、跑、跳像人一样稳；跟得快；腿不抖。

研究用的代码，还在改。**没有通过考试的策略会让机器人摔倒，真机上请吊着测试。** 这是公开仓库：不要把密钥、密码、动作数据、录制放进来。

## 整条链路

```
PICO 24 点（约 89 Hz）→ 踩着的脚不让滑 → 动作转换网络 v7 → 手和身体的保护、手腕解析 → 缓冲 75 ms → 策略 → 29 个电机
```

- 全部跑在 G1 自带的 Orin 上，只用 CPU。
- 75 ms 缓冲 = 60 ms 前瞻 + 15 ms 容错，不再减少。
- PICO 里踩着地的脚会被身体拖着往前滑（身体速度的 20–40%），网络前面先还原（`pico2g1/foot_hold.py`），不加延时。两次真实录制上，参考里踩地的脚滑：走动 33–35% → 5%，小跑 42% → 10–14%。
- 电机的 PD 增益不改；手是橡胶手，按硬的算。

## 目录

| 目录 | 内容 |
|---|---|
| `g1_live/` | 真机程序：读 PICO、转换、控制、仿真、检查、记录。用法见 `g1_live/README.md` |
| `pico2g1/` | 动作转换网络：真人 24 点 → G1 关节角；保护、手腕、断流处理。用法见 `pico2g1/README.md` |
| `integration/partymimic/` | 策略训练：在 PartyMimic（提交 b883605）上的改动、数据集挑选、考试 |
| `tools/` | 数据和训练脚本，见下面 |
| `robot/` | G1 的电机参数、评分表、考试标准 |
| `assets/` | 机器人文件；`g1_final` 是现在用的（橡胶手、左右对称） |
| `pack/` | 打成单个文件，给连不上 GitHub 的机器用 |
| `docs/` | 训练方案和每一版的结果（`policy_training_plan.md`），以及各项核对 |
| `qlead/`、`fastik/`、`integration/mimiclite/`、`integration/sim2real/` | 早期做法，留着参考；真机程序还用到其中一部分 |

## 三台机器各跑什么

**下载服务器：把所有动作重新解一遍，做成统一数据**（不用显卡）
```bash
nohup bash tools/retarget_all.sh > ~/retarget_all.log 2>&1 &
tail -5 ~/retarget_all.log
```
先自动试走几分钟，没问题才开始全量。需要 roto（`~/roto_T800pro`）、BONES-SEED、换好骨架的 LAFAN1 和 100STYLE。结果是 `~/motion_set_v1.tar`（传到 A）和 `~/roto_pairs_v8`（训练下一版转换网络）。

**下载服务器：训练转换网络 v8**（要一张空闲的显卡，自动挑；上面那步没跑完的话会等它做完）
```bash
nohup bash tools/train_v8.sh > ~/v8.log 2>&1 &
tail -3 ~/v8.log
```
走、跑时标签里的脚比真人低的那一截会先补回来（`pico2g1/lift.py`）。从 v7 接着训，要有 `~/rotonet_runs/v7_hand/rotonet_chain.pt` 和带 torch 的 Python。在小数据上走通过，还没有在显卡上跑过。

**训练机 A：收数据、训练策略**
```bash
python tools/unpack_motion_set.py motion_set_v1.tar --sha256 日志里的校验值 --out ~/policy_runs/motion_set
bash pack/make.sh t22 && bash policy_t22.sh
```

**G1 的 Orin：测试和运行**
```bash
bash g1_live/test_speed.sh        # 只测速度，不连机器人
bash g1_live/start.sh sim         # 全仿真
python -m g1_live.check_feet --models models --rec 录制.npz      # 一段录制里踩着的脚滑多少，还原前后各量一遍
python -m g1_live.check_legs --rec 录制.npz --models v7=models      # 映射出来的腿：抬脚、落地、腿抖
bash g1_live/check.sh sensors     # 只读传感器，不发指令
```
真机现在只做测速、吊着测试和站立。**考试没通过的版本不要在真机上走路。**

## 策略的版本（2027-01-01）

| 版本 | 内容 | 结果 |
|---|---|---|
| T11 | 考虑电机特性的基线 | 现在的对照 |
| T14、T16 | 参数和评分的改进 | 有进步，没通过考试 |
| T18 | 按真人动作的尺度打分 | 抖动小了，但抬脚变低：打分有漏洞，少动反而占便宜 |
| T20、T20b | 修正打分，整个脚掌落地 | 走路腿抖过关，抬脚仍然低，各有 12 项没通过考试 |
| T22b、T22、T22c | 加重动态；T22 起打分多一组“走了多远、朝哪转”；T22c 训练加长 | 已写好，还没有结果 |
| T21 | 最好的方法 + 统一数据 + 训练加长 | 等统一数据 |

## 没有放进来的

- 动作数据集：各有各的许可，要自己去下载。
- 模型文件（`.pt`、`.onnx`）。
- 考试片段 `integration/partymimic/exam_{real,new,cross}/`：来自真人录制。没有它们，`exam.py`、`stress.py` 和 `pack/make.sh t22` 不能用；放回这三个目录就行。
- 对 sim2real、MimicLite 的补丁：里面有别人的代码，没有看到明确的许可。`docs/` 里提到的 `.patch` 指的就是它们，现在的真机程序 `g1_live/` 不需要。

## 测试

```bash
pip install -e ".[test]" && python -m pytest -q tests
```
304 个通过，18 个因为缺外部代码、考试片段自动跳过。

用到的别人的代码和许可见 `third_party/README.md`。
