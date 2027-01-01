"""上真机前的压力测试：同一份真实录制（exam_real/ 9 段，134 秒），看策略在电机更慢、缓冲更短、PICO 断流、被推的时候会不会摔。

    cd <PartyMimic 仓库> && PYTHONPATH=src python <本仓库>/integration/partymimic/stress.py --ckpt T7=…/T7.pt [--repeats 8] [--device cuda:0]

每种情况里惯量、摩擦、关节零位、观测噪声都随机（训练时的范围）。所有情况放在同一个仿真里一次跑完，每个策略一次。
    电机晚    指令固定晚若干毫秒（训练时是 5–20 ms，30、40 ms 是超出训练范围的）
    缓冲      75 = 60 ms 前瞻 + 15 ms 容错；55、35、15 只缩短前瞻
    断流      每 3 秒断一次：前 50 ms 顺着原来的速度走，之后减速停住，恢复后 5 拍接回（和实时程序的 gap_hold.py 相同）
    推        每 3 秒给骨盆一个水平方向随机的速度，米/秒
指标：摔的次数 / 总次数、每分钟摔几次（按没摔的时间算）；脚踝、手腕离“此刻的人”多少毫米（骨盆坐标系，断流时也和真实的人比）；腿部加速度；腿抖；两腿相碰的时间占百分之几（碰撞胶囊的距离不到 2 mm）；身体倾斜和此刻的人差多少度（均方根，走路晃不晃看它）；抬脚 = 走路时每一步鞋底的最高点，实际/参考（只算参考抬 1–8 厘米的步子，中位数）；太低 = 不到 1.5 厘米的步子占多少；落地晃 = 脚落地后 0.26 秒内脚掌来回晃多少度；弹起 = 落地后又离地 8 毫米以上的占多少；高抬 = 参考抬脚 10 厘米以上时（踢腿、高抬腿）实际够到参考的百分之几；脚距 = 走路时两脚左右间距和参考差多少；力满 = 腿上有关节的力矩到了上限 95% 以上的时间。
腿晚、手晚 = 比此刻的人晚多少毫秒（两边角速度对得最齐时差多少）。
缓冲更长的策略（T17：参考多看 40 ms）：各种情况的缓冲都跟着加长，手臂提前 40 ms；名字写成 T17@75 就按 75 ms 缓冲、手臂不提前考同一个策略。
多踩/分 = 走路时每分钟多踩几步（参考里这只脚没抬）；落地晃速 = 落地后 0.4 秒里身体横滚、俯仰最快比参考多转多少度每秒。
--set robot 是主要的一场：按真机参数表考，配 pico2g1/score_card.py 出一张过没过的表。
"""
import argparse
import glob
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

LEAD = 2                                                                              # 练过手臂提前的策略：考试和部署都让手臂提前这么多帧
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(HERE, "..", "..")]
from pico2g1.gait_marks import bearings, extra_steps, flights, foot_marks, fullness, kicks, lateness, running, steps_of, swings, touches, wobbles                            # noqa: E402,F401

# 名字、电机晚 ms、缓冲用到的已知帧数、断流 ms、推 m/s
CASES = [("电机晚 0 ms", 0, 4, 0, 0), ("电机晚 10 ms", 10, 4, 0, 0), ("电机晚 20 ms", 20, 4, 0, 0), ("电机晚 30 ms", 30, 4, 0, 0), ("电机晚 40 ms", 40, 4, 0, 0),
         ("缓冲 55 ms", 20, 3, 0, 0), ("缓冲 35 ms", 20, 2, 0, 0), ("缓冲 15 ms", 20, 1, 0, 0), ("缓冲 35，电机晚 30", 30, 2, 0, 0),
         ("断流 100 ms", 20, 4, 100, 0), ("断流 200 ms", 20, 4, 200, 0), ("断流 500 ms", 20, 4, 500, 0), ("缓冲 35，断流 200", 20, 2, 200, 0),
         ("推 0.5 m/s", 20, 4, 0, .5), ("推 1.0 m/s", 20, 4, 0, 1.), ("缓冲 35，推 0.5", 20, 2, 0, .5)]

# 传感器不准（--set sensors）：都在电机晚 20 ms、75 ms 缓冲下测。noise 是训练时随机噪声的几倍；tilt 陀螺仪装歪、固定偏几度（方向随机）；late 传感器数据整体晚几拍（20 ms 一拍）；offset 关节零位固定偏最多多少弧度
SENSORS = [("训练时的噪声", 20, 4, 0, 0, {}), ("噪声 2 倍", 20, 4, 0, 0, dict(noise=2)), ("噪声 3 倍", 20, 4, 0, 0, dict(noise=3)), ("噪声 5 倍", 20, 4, 0, 0, dict(noise=5)),
           ("陀螺仪固定歪 1°", 20, 4, 0, 0, dict(tilt=1)), ("陀螺仪固定歪 2°", 20, 4, 0, 0, dict(tilt=2)), ("陀螺仪固定歪 4°", 20, 4, 0, 0, dict(tilt=4)),
           ("关节零位偏 ≤1.7°", 20, 4, 0, 0, dict(offset=.03)), ("关节零位偏 ≤2.9°", 20, 4, 0, 0, dict(offset=.05)), ("传感器晚 20 ms", 20, 4, 0, 0, dict(late=1)), ("噪声 2 倍 + 歪 2° + 零位 1.7°", 20, 4, 0, 0, dict(noise=2, tilt=2, offset=.03))]
# 换人（--set new）：exam_new/ 里的动作来自 2026-12-27 的测试（另一个人，没戴脚踝追踪器，GMR 解算，身体高度修正过），不在训练库里。only = 只考文件名这样开头的
NEW = [(f"举手快走，电机晚 {x}", x, 4, 0, 0, dict(only="arms")) for x in (10, 15, 20, 25, 30)] + [(f"同一个人的其他动作，电机晚 {x}", x, 4, 0, 0, dict(only="day")) for x in (10, 20, 25, 30)]
# 两脚很近（--set cross）：exam_cross/。real = 2026-12-27 真人的交叉步、一字步，jog = 同一天的小跑（都没加步宽保护），made = 用 cross_mix.py 从同一天的走路改出来的。都不在训练库里
CROSS = [(f"{n}，电机晚 {x}", x, 4, 0, 0, dict(only=k)) for k, n in (("real", "真人交叉步"), ("made", "合成一字步和交叉步"), ("jog", "小跑")) for x in (10, 20, 25, 30)]
# 电机和机器人不理想（--set motor）：电机都晚 20 ms；每台仿真机器人抽一套，一直不变。kp、kd、mass 是每个关节 / 每段的倍数范围，strength 最大力矩倍数，dry 干摩擦占最大力矩的比例，tau 阶跃响应的时间常数（毫秒），mu 地面摩擦
MOTOR = [(n, 20, 4, 0, 0, o) for n, o in (("理想电机", {}), ("刚度阻尼 ±20%", dict(kp=(.8, 1.2), kd=(.8, 1.2))), ("刚度阻尼 ±30%", dict(kp=(.7, 1.3), kd=(.7, 1.3))), ("阻尼只有一半", dict(kd=(.5, .5))), ("最大力矩 80%", dict(strength=.8)), ("干摩擦 2%", dict(dry=.02)), ("干摩擦 4%", dict(dry=.04)),
         ("响应慢 5 ms", dict(tau=5)), ("响应慢 10 ms", dict(tau=10)), ("响应慢 15 ms", dict(tau=15)), ("各段重量 ±15%", dict(mass=(.85, 1.15))), ("摩擦 0.25", dict(mu=.25)),
         ("一起来（中等）", dict(kp=(.85, 1.15), kd=(.8, 1.2), strength=.9, dry=.01, tau=4, mass=(.9, 1.1), mu=.5)), ("一起来（重）", dict(kp=(.8, 1.2), kd=(.7, 1.3), strength=.8, dry=.02, tau=8, mass=(.85, 1.15), mu=.35)))]
# 真机版（--set real）：2026-12-29 从真机记录反推的电机（real_motor.py：阻尼的倍数、干摩擦），leg 是髋、膝实际出力的倍数（真机约 0.84），rest 是其余关节。真机从读状态到出力约 10–15 ms
REAL = [("理想电机，晚 10", 10, 4, 0, 0, {})] + [(f"{n}，晚 {x}", x, 4, 0, 0, dict(leg=l, rest=r, **o)) for n, l, r, o, xs in (("真机版", .84, 1., {}, (5, 10, 15, 20)), ("真机版再弱 8%", .77, .92, {}, (10, 20)), ("真机版再弱 15%", .71, .86, {}, (10, 20)),
         ("真机版 + 地面滑 0.35", .84, 1., dict(mu=.35), (10,)), ("真机版 + 重量刚度阻尼 ±10%", .84, 1., dict(mass=(.9, 1.1), kp=(.9, 1.1), kd=(.9, 1.1)), (10,))) for x in xs]
# 这台真机（--set robot）：数都来自真机参数表 robot/g1.json（pico2g1/robot_file.py），s = 0 理想电机，1 = 量出来的样子，更大 = 比量出来的还差；断流 -1 = 按参数表里记录到的频率和长短
ROBOT = [("理想电机，晚 10", 10, 4, 0, 0, dict(s=0.))] + [(f"这台真机，晚 {x}", x, 4, 0, 0, dict(s=1.)) for x in (5, 10, 15, 20)] + [(f"比这台差 {d}%，晚 {x}", x, 4, 0, 0, dict(s=1 + d / 100)) for d in (30, 60) for x in (10, 20)]
ROBOT += [("这台 + 断流", 12, 4, -1, 0, dict(s=1.)), ("这台 + 推 0.5 m/s", 12, 4, 0, .5, dict(s=1.)), ("这台 + 地面滑 0.35", 12, 4, 0, 0, dict(s=1., mu=.35)), ("这台 + 重量刚度阻尼 ±10%", 12, 4, 0, 0, dict(s=1., mass=(.9, 1.1), kp=(.9, 1.1), kd=(.9, 1.1))), ("差 30% + 断流 + 推 0.5", 15, 4, -1, .5, dict(s=1.3))]
# 走、跑、跳、踢（--set move）：按这台真机的参数表考，分开看快动作跟得多快、做得足不足、稳不稳。都是真人；跑 = 12-27 的两段小跑（最快 2.1 m/s），跳 = 12-18 的原地跳（人的脚离地最高 11 cm）
KINDS = dict(走=("walk29", "walk0912", "day_10", "real06"), 跑=("jog", "day_14"), 跳=("real05",), 踢=("real04", "kick0912"))
MOVE = [(f"{k}，{n}", x, 4, g, 0, dict(s=1., only=v)) for k, v in KINDS.items() for n, x, g in (("电机晚 10", 10, 0), ("电机晚 20", 20, 0), ("断流", 12, -1))]
# 真走真跑（--set run --clips 目录）：roto 解出来、踩地的脚不滑的片段。move 里那两段“跑”是没戴脚踝追踪器的 GMR 结果，踩地的脚以身体速度的四成在滑，机器人不可能跟上，跑得好不好要看这一场
RUN_KINDS = ("直跑", "快跑", "弯道跑", "跑着急转", "起停", "倒跑侧跑", "走着急转", "走__")                       # run_exam_clips.py 的分类；“走__”只要“走”这一类
RUN = [(f"真走真跑：{k.strip('_')}，电机晚 {x}", x, 4, 0, 0, dict(s=1., only=k)) for k in RUN_KINDS for x in (10, 20)] + [("真走真跑：全部，断流", 12, 4, -1, 0, dict(s=1.)), ("真走真跑：全部，比这台差 30%", 20, 4, 0, 0, dict(s=1.3))]
SETS = dict(run=RUN, move=MOVE, main=CASES, sensors=SENSORS, new=NEW, cross=CROSS, motor=MOTOR, real=REAL, robot=ROBOT)
MIX = ("exam_real/real00", "exam_real/real03", "exam_new/arms_0", "exam_new/arms_1", "exam_new/arms_2", "exam_cross/real_0", "exam_cross/real_1", "exam_cross/jog_0")     # motor 用的动作：普通、举手走路、交叉步、小跑
WALK = MIX + ("exam_new/walk29_0", "exam_new/walk29_1")                                 # real 用的动作：再加 2026-12-29 真机走得不稳的那两段（GMR 解算，里面有几次断流）
FULL = WALK + ("exam_new/walk0912_0", "exam_new/kick0912_0")                            # robot 用的动作：再加 2026-09-12 录制里的走路转身、下蹲和三次踢腿（骨盆水平移动没录到，按支撑脚补回）
LISTS = dict(move=("exam_new/walk29_0", "exam_new/walk29_1", "exam_new/walk0912_0", "exam_new/day_10", "exam_real/real06", "exam_cross/jog_0", "exam_new/day_14", "exam_real/real05", "exam_real/real04", "exam_new/kick0912_0"), motor=MIX, real=WALK, robot=FULL)
PAPER = dict(new="exam_new", cross="exam_cross"); ROBOT_FILE = os.path.join(HERE, "..", "..", "robot", "g1.json"); ROBOT_STALL = json.load(open(ROBOT_FILE, encoding="utf-8"))["stall"]


def with_gaps(q, ms, every=3.0, seed=0):
    """q (T, 36)：每 every 秒断 ms 毫秒，返回策略实际看到的参考"""
    from pico2g1.gap_hold import GapHold, add, diff
    g, out, rng, T, good, vel, age = GapHold(), [], np.random.default_rng(seed), len(q), None, None, 0.0
    lost = np.zeros(T, bool); n = int(round(ms / 20)); s = int(1.5 * 50)
    if ms < 0:                                                                          # 按真机参数表里记录到的断流
        from stall_mix import pattern
        n, lost = 0, pattern(ROBOT_STALL, T, rng)
    while n and s + n < T:
        lost[s: s + n] = True; s += int(every * 50 + rng.integers(-25, 26))
    for t in range(T):
        if lost[t]:
            age += .02; x = add(x, vel)                                                 # 网络只有旧样本：近似成顺着原来的速度走
        else:
            age = 0.0; vel = diff(q[t], good) if good is not None and t and not lost[t - 1] else np.zeros(35); x = good = q[t]
        out.append(g.step(x, .01 + age))
    return np.stack(out), lost


def loose(robot):
    """每个关节留一点点干摩擦，让 MuJoCo-Warp 给这些约束留出位置"""
    from dataclasses import replace
    make = robot.robot_cfg

    def cfg():
        c = make(); return replace(c, articulation=replace(c.articulation, actuators=tuple(replace(x, frictionloss=1e-4) for x in c.articulation.actuators)))
    return replace(robot, robot_cfg=cfg, njmax=robot.njmax + 40)


def imperfect(env, O, seed):
    """按每个环境的 O 改电机和机器人的参数；env.slow 是目标角的一阶滤波"""
    import torch
    from mjlab.managers.event_manager import RecomputeLevel
    s, N, dev = env.sim, len(O), env.device; s.expand_model_fields(("actuator_gainprm", "actuator_biasprm", "actuator_forcerange", "dof_frictionloss", "body_mass", "body_inertia", "geom_friction")); D = s.get_default_field; m = s.model; g = torch.Generator(device=dev).manual_seed(seed + 5); T = lambda k, d: torch.tensor([o.get(k, d) for o in O], dtype=torch.float32, device=dev)
    draw = lambda k, n: (lambda r: r[:, :1] + (r[:, 1:] - r[:, :1]) * torch.rand(N, n, generator=g, device=dev))(T(k, (1.0, 1.0))); u = torch.cat([x.global_ctrl_ids for x in env.robot.actuators]); j = torch.cat([torch.as_tensor(x.target_ids, device=dev) for x in env.robot.actuators]); dof = env.robot.indexing.joint_v_adr[j]; kp, kd = draw("kp", len(u)), draw("kd", len(u))
    m.actuator_gainprm[:, u, 0] = D("actuator_gainprm")[u, 0] * kp; m.actuator_biasprm[:, u, 1] = D("actuator_biasprm")[u, 1] * kp; m.actuator_biasprm[:, u, 2] = D("actuator_biasprm")[u, 2] * kd; lim = D("actuator_forcerange"); m.actuator_forcerange[:] = lim[None] * T("strength", 1.0)[:, None, None]; m.dof_frictionloss[:, dof] = T("dry", 0.0)[:, None] * lim[u, 1] + 1e-6
    if any("leg" in o for o in O):
        import re

        import real_motor as RM
        names = [n for x in env.robot.actuators for n in [env.robot.joint_names[int(i)] for i in torch.as_tensor(x.target_ids).tolist()]]; hip = torch.tensor([float(bool(re.fullmatch(RM.LEG, n))) for n in names], device=dev); on = torch.tensor([float("leg" in o) for o in O], device=dev)[:, None]
        e = T("leg", 1.0)[:, None] * hip + T("rest", 1.0)[:, None] * (1 - hip); c = 1 + on * (torch.tensor(RM.per_joint(RM.KD_REAL, names), device=dev) - 1); m.actuator_gainprm[:, u, 0] *= e; m.actuator_biasprm[:, u, 1] *= e; m.actuator_biasprm[:, u, 2] *= e * c; m.actuator_forcerange[:, u] *= e[..., None]
        m.dof_frictionloss[:, dof] += on * torch.tensor(RM.per_joint(RM.DRY_REAL, names), device=dev)
    if any("s" in o for o in O):
        from pico2g1 import robot_file as RF
        names = [env.robot.joint_names[int(i)] for x in env.robot.actuators for i in torch.as_tensor(x.target_ids).tolist()]; e, p, d, y = (torch.tensor(np.asarray(v), dtype=torch.float32, device=dev) for v in RF.at(RF.load(ROBOT_FILE, names), np.array([[o.get("s", 0.0)] for o in O])))
        m.actuator_gainprm[:, u, 0] *= p; m.actuator_biasprm[:, u, 1] *= p; m.actuator_biasprm[:, u, 2] *= d; m.actuator_forcerange[:, u] *= e[..., None]; m.dof_frictionloss[:, dof] += y
    b = env.robot.indexing.body_ids; f = draw("mass", len(b)); m.body_mass[:, b] = D("body_mass")[b] * f; m.body_inertia[:, b] = D("body_inertia")[b] * f[..., None]; mu = T("mu", 0.0); i = (mu > 0).nonzero().flatten()
    if len(i):
        m.geom_friction[i, :, 0] = mu[i][:, None].expand(-1, m.geom_friction.shape[1])
    s.recompute_constants(RecomputeLevel.set_const); tau = T("tau", 0.0)[:, None] / 1000; k = 1 - torch.exp(-0.005 / tau.clamp(min=1e-6)); env.soft = None

    def slow(x):
        env.soft = x.clone() if env.soft is None else env.soft + k * (x - env.soft); return env.soft
    env.slow = slow


def worker(a):
    CASES = [c for c in SETS[a.set] if not a.clips or any(x.startswith((c[5] if len(c) > 5 else {}).get("only", "")) for x in os.listdir(a.clips) if x.endswith(".npz"))]; opt = lambda ci, k, d=0.0: float((CASES[ci][5] if len(CASES[ci]) > 5 else {}).get(k, d))
    import inspect
    import textwrap

    import mujoco
    import torch
    import partymimic.env as E
    import short_lookahead as SL
    from partymimic.dr import XiLayout
    from partymimic.env import TrackingSim, make_sim
    from partymimic.kinematics import Kinematics
    from partymimic.mdp import MDP
    from partymimic.motion import MotionLib
    from partymimic.networks import Policy, policy_kwargs
    from partymimic.robot import get_robot
    from partymimic.rotations import mat_to_6d, mat_to_quat, mm3, mv3, quat_to_mat, quat_to_rotvec, yaw_mat

    src = textwrap.dedent(inspect.getsource(TrackingSim.step_core))
    for old, new in (("lagged = self.randomize and self.lag_hi > 0", "lagged = True"), ("lag = torch.randint(self.lag_lo, self.lag_hi + 1, (self.N,), device=self.device)", "lag = self.lag_env.clone()")):
        assert src.count(old) == 1, "PartyMimic 的 step_core 和预期不同"
        src = src.replace(old, new)
    if a.set in LISTS or a.clips:
        old = "self.robot.set_joint_position_target(torch.where(k < lag, self.prev_target, target))"; assert src.count(old) == 1, "PartyMimic 的 step_core 和预期不同"
        src = src.replace(old, "self.robot.set_joint_position_target(self.slow(torch.where(k < lag, self.prev_target, target)))")
    d = {}; exec(compile(src, "lagged", "exec"), E.__dict__, d); TrackingSim.step_core = d["step_core"]
    dev = a.device; torch.manual_seed(a.seed); robot = get_robot("g1mj"); robot = loose(robot) if a.set in LISTS or a.clips else robot; ck = torch.load(a.ckpt[0].split("=", 1)[1], map_location=dev, weights_only=True); g = ck["args"]; K, H = g["goal_frames"], g["hist"]; own = bool(g.get("known_future")); assert K >= 3; slack = K - 3 if own and K > 3 and not a.tight else 0; lead = LEAD if g.get("arm_lead") and not a.tight else 0
    files = sorted(glob.glob(os.path.join(a.clips, "*.npz"))) if a.clips else [os.path.join(HERE, f + ".npz") for f in LISTS[a.set]] if a.set in LISTS else sorted(glob.glob(os.path.join(HERE, PAPER.get(a.set, "exam_real"), "*.npz"))); assert files, "没有考试用的动作"; only = lambda ci: (CASES[ci][5] if len(CASES[ci]) > 5 else {}).get("only", ""); gaps = sorted({c[3] for c in CASES}); live, lost, up = {}, {}, {}
    with tempfile.TemporaryDirectory() as tmp:
        for f in files:
            z = dict(np.load(f)); n0 = os.path.basename(f)[:-4]; q = np.concatenate((z["body_pos_w"][:, 0], z["body_quat_w"][:, 0], z["joint_pos"]), 1).astype(float); live[n0] = z["joint_pos"].astype(np.float32); w4, x4, y4, z4 = q[:, 3:7].T; up[n0] = np.stack((2 * (x4 * z4 - w4 * y4), 2 * (y4 * z4 + w4 * x4), 1 - 2 * (x4 ** 2 + y4 ** 2)), 1)
            for ms in gaps:
                x, lost[n0, ms] = with_gaps(q, ms) if ms else (q, np.zeros(len(q), bool)); np.savez(os.path.join(tmp, f"{n0}@{ms}.npz"), **dict(z, joint_pos=x[:, 7:].astype(np.float32), body_pos_w=x[:, None, :3].astype(np.float32), body_quat_w=x[:, None, 3:7].astype(np.float32)))
        kin = Kinematics(robot, dev); lib = MotionLib.from_dir(tmp, robot, kin, dev); lib.set_interface(g.get("interface", "joint"), robot.tracked_bodies, g.get("obs_err") or "none")
    if g.get("arm_lead"):
        lib.set_arm_lead(f"{lead}:1", [i for i, n in enumerate(robot.joint_names) if any(k in n for k in ("shoulder", "elbow", "wrist"))])
    if own:
        lib.set_known(K, "4:1")
    at = {n: i for i, n in enumerate(map(str, lib.names))}; plan = [(ci, os.path.basename(f)[:-4], r) for ci in range(len(CASES)) for f in files if os.path.basename(f).startswith(only(ci)) for r in range(a.repeats)]; N = len(plan); T = lambda x, t=torch.long: torch.tensor(x, dtype=t, device=dev)
    cid = T([at[f"{n}@{CASES[ci][3]}"] for ci, n, _ in plan]); L = T([CASES[ci][1] // 5 for ci, _, _ in plan]); W = T([CASES[ci][2] + slack for ci, _, _ in plan]); push = T([CASES[ci][4] for ci, _, _ in plan], torch.float32)
    mdp = MDP(kin, lib, torch.tensor(robot.default_joint_pos_list(), device=dev), XiLayout(robot, dev).dim, robot.sensing); w = lambda k, x: tuple(int(v) for v in g.get(k, x).split(","))
    pi = Policy(mdp.obs_dim, lib.goal_dim(K), robot.num_joints, hist=H, enc_hidden=w("enc_hidden", "2048,1024,512,256"), dec_hidden=w("dec_hidden", "2048,1024,512,256"), **policy_kwargs(g, robot)).to(dev); pi.load_state_dict(ck["pi"]); pi.eval()
    m = mujoco.MjModel.from_xml_path(str(robot.mjcf_path)); rng = torch.tensor(np.array([m.joint(n).range for n in robot.joint_names]), dtype=torch.float32, device=dev)

    def extended(f, w_):                                                               # 没练过已知帧数可变的策略：不知道的帧匀速外推（和 short_lookahead 导出的图相同）
        end = lib.clip_end[lib.clip_id[f]]; i = torch.minimum(f[:, None] + torch.arange(w_ + 1, device=dev), end[:, None]); jp, rr = SL.extend(lib.q[i], torch.cat((lib.root_p[i], mat_to_quat(lib.root_R[i])), -1), K + 1 - w_)
        jp = torch.cat((jp[:, : w_ + 1], torch.minimum(torch.maximum(jp[:, w_ + 1:], rng[:, 0]), rng[:, 1])), 1); p, q = rr[..., :3], rr[..., 3:]; R = quat_to_mat(q); Rf = R[:, 1: K + 1]; Rt = Rf.transpose(-1, -2); v = (p[:, 2:] - p[:, :-2]) / .04
        o = quat_to_rotvec(SL.qmul(q[:, 2:], q[:, :-2] * q.new_tensor([1., -1., -1., -1.]))) / .04; Y = yaw_mat(R[:, 0]).transpose(-1, -2).unsqueeze(1)
        return torch.cat((mv3(Y, p[:, 1: K + 1] - p[:, :1]), mat_to_6d(mm3(Y, Rf)), mv3(Rt, v), mv3(Rt, o), jp[:, 1: K + 1], (jp[:, 2:] - jp[:, :-2]) / .04 * .1), -1).reshape(len(f), -1)

    class PerEnv:                                                                      # 每个环境各自的已知帧数，顶替按帧存的那张表
        def __getitem__(self, f):
            return W

        def to(self, *_):
            return self

    if own:
        lib.known = PerEnv(); goal = lambda f: lib.goal(f, K)
    else:
        def goal(f):
            x = lib.goal(f, K)
            for w_ in sorted(set(W.tolist())):
                if w_ < K + 1:
                    x = torch.where((W == w_)[:, None], extended(f, w_), x)
            return x

    env = TrackingSim(make_sim(robot), N, robot, lib, mdp, dev, eval_mode=True, randomize=True); env.push_enabled = False; (a.set in LISTS or a.clips) and imperfect(env, [dict(CASES[ci][5]) for ci, _, _ in plan], a.seed); back = torch.where(L > 0, (L - 1) // 4, 0); env.lag_env = L - 4 * back; env.set_act_lag(0, 4); B = int(back.max()) + 1
    col = lambda k, d=0.0: T([opt(ci, k, d) for ci, _, _ in plan], torch.float32); late = col("late").long(); offset = col("offset"); th = 2 * np.pi * torch.rand(N, device=dev); ax = torch.stack((th.cos(), th.sin(), 0 * th), -1); half = torch.deg2rad(col("tilt")) / 2
    tilt = quat_to_mat(torch.cat((half.cos()[:, None], ax * half.sin()[:, None]), -1)); mdp.obs_noise = mdp.obs_noise[None] * col("noise", 1.0)[:, None]; obs0 = mdp.obs; J = robot.num_joints; assert int(late.max()) <= 1
    mdp.obs = lambda S, *k: obs0((S[0], mm3(S[1], tilt), *S[2:]), *k)                    # 陀螺仪装歪：量到的身体朝向整体多转一点
    with torch.no_grad():
        env.done_eval[:] = False; env.failed_eval[:] = False; env.reset(torch.arange(N, device=dev), lib.clip_start[cid].clone()); env.xi[:, 1: 1 + J] = torch.where((offset > 0)[:, None], (2 * torch.rand(N, J, device=dev) - 1) * offset[:, None], env.xi[:, 1: 1 + J]); prev = None; end = lib.clip_end[cid]; hist = None; Q, F, A, U, past = [], [], [], [], []; Z = []; Y = []; deg = lambda R: torch.rad2deg(torch.atan2(R[..., 1, 0], R[..., 0, 0])); import types; lat = lambda x, R: ((x[:, feet[0]] - x[:, feet[1]]) * yaw_mat(R)[:, :, 1]).sum(-1); act = env.robot.actuators; leg_u = torch.cat([torch.as_tensor(x.global_ctrl_ids, device=dev) for x in act]); leg_u = leg_u[[k for k, i in enumerate([int(i) for x in act for i in torch.as_tensor(x.target_ids).tolist()]) if any(n in robot.joint_names[i] for n in ("hip", "knee", "ankle"))]]; full = lambda: (env.sim.data.actuator_force[:, leg_u].abs() / env.sim.model.actuator_forcerange[:, leg_u, 1]).max(-1).values; from foot_work import NEW as FSRC; FW = types.ModuleType("partymimic.footwork"); FW.__package__ = "partymimic"; exec(compile(FSRC, "footwork", "exec"), FW.__dict__); feet = [robot.tracked_bodies.index(b) for b in FW.NAMES]; sole = FW.sole_points(robot, dev); FW.set_floor(lib, feet, *sole); t = 0
        while not bool(env.done_eval.all()):
            S = env.state(); o = env.observe(); now = o.clone(); o = o if prev is None else torch.cat((torch.where((late > 0)[:, None], prev[:, : 2 * J + 6], o[:, : 2 * J + 6]), o[:, 2 * J + 6: 3 * J + 6], torch.where((late > 0)[:, None], prev[:, 3 * J + 6:], o[:, 3 * J + 6:])), -1); prev = now; hist = o.unsqueeze(1).repeat(1, H, 1) if hist is None else torch.cat((hist[:, 1:], o.unsqueeze(1)), 1); alive = ~env.done_eval.clone(); act = pi(hist, goal(env.f)); past = (past or [act] * B)[1 - B:] + [act] if B > 1 else [act]
            Q.append(S[4].cpu()); U.append(S[1][:, 2].cpu()); fb = kin.forward(*S); Z.append(torch.cat((FW.height(fb[0][:, feet], fb[1][:, feet], *sole), fb[1][:, feet][:, :, 2, :2].flatten(1), (lat(fb[0], S[1]) - lat(lib.bodies(env.f)[0], lib.root_R[env.f]))[:, None], full()[:, None], torch.rad2deg((S[3] - lib.root_w[env.f])[:, :2].norm(dim=-1))[:, None]), -1).cpu()); Y.append(torch.cat((S[0][:, :2], deg(S[1])[:, None], deg(fb[1][:, feet])), -1).cpu()); F.append(env.f.cpu()); A.append(alive.cpu()); env.step(torch.stack(past)[B - 1 - back, torch.arange(N, device=dev)]); env.a_prev.copy_(act); env.f = torch.minimum(env.f, end - 1); t += 1
            if t % 150 == 100 and float(push.max()) > 0:
                i = (push > 0).nonzero().flatten(); th = 2 * np.pi * torch.rand(len(i), device=dev); _, _, v, wv, _, _ = env.state(); v = v[i].clone(); v[:, 0] += push[i] * th.cos(); v[:, 1] += push[i] * th.sin(); env.robot.write_root_link_velocity_to_sim(torch.cat((v, wv[i]), -1), env_ids=i)
        failed = env.failed_eval.cpu().numpy()
    Q, F, A, U, Z, Y = (torch.stack(x).numpy() for x in (Q, F, A, U, Z, Y)); refy = lambda i0, i1: (lambda R: torch.cat((lib.root_p[i0:i1, :2], deg(lib.root_R[i0:i1])[:, None], deg(R[:, feet])), -1).cpu().numpy())(lib.bodies(torch.arange(i0, i1, device=dev))[1]); soles, rootp = lib.sole_h.cpu().numpy(), lib.root_p.cpu().numpy(); ref = lib.q.cpu().numpy(); st, ln = lib.clip_start.cpu().numpy(), lib.clip_len.cpu().numpy(); cid, W = cid.cpu().numpy(), W.cpu().numpy(); joint = list(robot.joint_names); leg = [i for i, n in enumerate(joint) if any(x in n for x in ("hip", "knee", "ankle"))]
    data = mujoco.MjData(m); adr = [m.jnt_qposadr[m.joint(n).id] for n in joint]; ids = [m.body(s + b).id for b in ("_ankle_roll_link", "_wrist_yaw_link") for s in ("left", "right")]; pel = m.body("pelvis").id; cache = {}

    def fk(q):
        o = np.zeros((len(q), 4, 3))
        for t in range(len(q)):
            data.qpos[:] = 0; data.qpos[3] = 1; data.qpos[adr] = q[t]; mujoco.mj_kinematics(m, data); o[t] = data.xpos[ids] - data.xpos[pel]
        return o
    import types

    from leg_clear import NEW as SRC
    lc = types.ModuleType("partymimic.legclear"); lc.__package__ = "partymimic"; exec(compile(SRC, "legclear", "exec"), lc.__dict__); G = lc.LegGap(robot, "cpu")
    with torch.no_grad():
        close = np.concatenate([G.gap(torch.from_numpy(x).float()).numpy() for x in np.array_split(Q, max(1, Q.shape[0] * Q.shape[1] // 8192))]) < .002
    out = [dict(name=c[0], n=0, fall=0, sec=0.0, hit=0.0, e=[], where=[], lift=[], land=[], kick=[], width=[], full=0.0, rlift=[], rland=[], rkick=[], extra=[], touch=[], wob=[], go={k: dict(lift=[], yaw=[], turn=[], toe=[], way=[]) for k in ("walk", "run")}, late=[], fly=[], slack=slack) for c in CASES]; walks = {}; moves = {}; own_fk = {}; rootz = lib.root_R[:, 2].cpu().numpy(); arm = [i for i, n in enumerate(joint) if any(x in n for x in ("shoulder", "elbow"))]
    for i, (ci, n0, r) in enumerate(plan):
        c, n = out[ci], int(A[:, i].sum()); q = Q[:n, i]; f = F[:n, i] - st[cid[i]]; k = f + W[i]; y = live[n0]; ok = (k < len(y)) & (np.arange(n) > 25); x = ref[st[cid[i]]: st[cid[i]] + ln[cid[i]]]
        c["n"] += 1; c["fall"] += int(failed[i]); c["sec"] += n / 50; c["hit"] += float(close[:n, i].sum()) / 50; c["where"] += [f"{n0}@{n / 50:.1f}"] if failed[i] else []
        if ok.sum() < 10:
            continue
        i0, i1 = st[cid[i]], st[cid[i]] + ln[cid[i]]
        if cid[i] not in walks:
            v = np.linalg.norm(rootp[np.minimum(np.arange(i0, i1) + 25, i1 - 1), :2] - rootp[np.maximum(np.arange(i0, i1) - 25, i0), :2], axis=1); walks[cid[i]] = (v > 0.15) & (rootp[i0: i1, 2] > 0.68)
        a1, a2 = foot_marks(soles[i0: i1], Z[:n, i, :2], np.degrees(np.arcsin(np.clip(Z[:n, i, 2:6], -1, 1))).reshape(n, 2, 2), walks[cid[i]], f); c["lift"] += a1; c["land"] += a2; c["full"] += float((Z[:n, i, 7] > .95).sum()) / 50; w = np.flatnonzero(walks[cid[i]][np.minimum(f, i1 - i0 - 1)] & (np.arange(n) > 25)); c["width"] += [(100 * np.abs(Z[w, i, 6]).sum(), len(w))]; c["kick"] += kicks(soles[i0: i1], Z[:n, i, :2], f)
        if cid[i] not in moves:
            rr = running(soles[i0: i1], rootp[i0: i1]); moves[cid[i]] = (refy(int(i0), int(i1)), dict(walk=walks[cid[i]] & ~rr, run=rr))
        ry, part = moves[cid[i]]
        for kind, on in part.items():
            g_ = c["go"][kind]; g_["lift"] += swings(soles[i0: i1], Z[:n, i, :2], on, f); b_ = bearings(ry, Y[:n, i], f, on); g_["yaw"].append(b_[0]); g_["turn"].append(b_[1]); g_["toe"].append(b_[2]); g_["way"].append(b_[3])
        c["touch"] += touches(soles[i0: i1], Z[:n, i, :2], np.degrees(np.arcsin(np.clip(Z[:n, i, 2:6], -1, 1))).reshape(n, 2, 2), walks[cid[i]], f); c["extra"] += [extra_steps(soles[i0: i1], Z[:n, i, :2], walks[cid[i]], f)]; c["wob"] += wobbles(Z[:n, i, :2], Z[:n, i, 8], walks[cid[i]], f)
        hr, hz = soles[i0: i1] - soles[i0: i1].min(1, keepdims=True), Z[:n, i, :2] - Z[:n, i, :2].min(1, keepdims=True); b1, b2 = foot_marks(hr, hz, np.degrees(np.arcsin(np.clip(Z[:n, i, 2:6], -1, 1))).reshape(n, 2, 2), walks[cid[i]], f); c["rlift"] += b1; c["rland"] += b2; c["rkick"] += kicks(hr, hz, f)      # 真机记录没有身体高度，只能以低的那只脚为准：也这样算一份，留着和真机比
        if n0 not in cache:
            cache[n0] = fk(y)
        if cid[i] not in own_fk:
            own_fk[cid[i]] = fk(x)
        s = np.flatnonzero(ok)[:: a.stride]; p = fk(q[s]); z = 1000 * np.linalg.norm(p - cache[n0][k[s]], axis=-1); zo = 1000 * np.linalg.norm(p - own_fk[cid[i]][f[s]], axis=-1); c["late"] += [(lateness(q[:, leg], y[:, leg], f, W[i]), lateness(q[:, arm], y[:, arm], f, W[i]), fullness(q[:, leg], y[:, leg], f, W[i]))]; c["fly"] += flights(soles[i0: i1], Z[:n, i, :2], Z[:n, i, 8], f); err = (q - x[np.minimum(f, len(x) - 1)])[:, leg]; sm = np.stack([np.convolve(err[:, j], np.ones(9) / 9, "same") for j in range(len(leg))], 1)
        c["e"].append((len(s), (z[:, :2] ** 2).mean(), (z[:, 2:] ** 2).mean(), (np.diff(q[:, leg], 2, axis=0) ** 2).mean() * 2500 ** 2, np.degrees(np.sqrt(((err - sm)[8:-8] ** 2).mean())) ** 2, (np.degrees(np.arccos(np.clip((U[:n, i][ok] * up[n0][k[ok]]).sum(1), -1, 1))) ** 2).mean(), (zo[:, :2] ** 2).mean(), (zo[:, 2:] ** 2).mean(), (np.degrees(np.arccos(np.clip((U[:n, i][ok] * rootz[i0 + f[ok]]).sum(1), -1, 1))) ** 2).mean()))
    for c in out:
        g_ = c.pop("go")
        for kind, d_ in g_.items():
            l_, y_, t_, w_ = np.array(d_["lift"], float).reshape(-1, 2), np.concatenate(d_["yaw"] or [np.zeros(0)]), np.concatenate(d_["toe"] or [np.zeros(0)]), np.array(d_["way"], float).reshape(-1, 2).sum(0); nan = float("nan"); u_ = np.concatenate(d_["turn"] or [np.zeros(0)])
            c.update({f"{kind}_swings": len(l_), f"{kind}_high_ref": float(np.median(l_[:, 0])) if len(l_) else nan, f"{kind}_high": float(np.median(l_[:, 1])) if len(l_) else nan, f"{kind}_share": 100 * float(np.median(l_[:, 1] / l_[:, 0])) if len(l_) else nan, f"{kind}_drag": 100 * float((l_[:, 1] < 0.3 * l_[:, 0]).mean()) if len(l_) else nan,
                      f"{kind}_yaw": float(np.median(y_)) if len(y_) else nan, f"{kind}_yaw95": float(np.percentile(y_, 95)) if len(y_) else nan, f"{kind}_turn": float(np.median(u_)) if len(u_) > 25 else nan, f"{kind}_toe": float(np.median(t_)) if len(t_) else nan, f"{kind}_way": 100 * float(w_[0] / w_[1]) if w_[1] > 0.5 else nan})
        a1, a2, k = np.array(c.pop("rlift"), float).reshape(-1, 2), np.array(c.pop("rland"), float).reshape(-1, 2), c.pop("rkick"); c["rel"] = dict(lift_ref=float(np.median(a1[:, 0])), lift=float(np.median(a1[:, 1])), low=100 * float((a1[:, 1] < 1.5).mean()), rock=float(np.median(a2[:, 0])), bounce=100 * float(a2[:, 1].mean()), kick=float(np.median(k)) if k else None) if len(a1) and len(a2) else {}
        a1, a2 = np.array(c.pop("lift"), float).reshape(-1, 2), np.array(c.pop("land"), float).reshape(-1, 2); x = np.array(c.pop("extra"), float).reshape(-1, 2).sum(0); c["extra"] = float(x[0] / max(x[1] / 3000, 1e-6)) if x[1] else float("nan"); c["wsec"] = float(x[1] / 50); c["wob"] = float(np.median(c["wob"])) if c["wob"] else float("nan"); k, w = c.pop("kick"), np.array(c.pop("width"), float).reshape(-1, 2).sum(0); c.update(kicks=len(k), kick=float(np.median(k)) if k else float("nan"), width=float(w[0] / max(w[1], 1)), full=100 * c["full"] / max(c["sec"], 1e-6)); some = lambda x, g: float(g(x)) if len(x) else float("nan")
        c.update(steps=len(a1), lift_ref=some(a1[:, 0], np.median), lift=some(a1[:, 1], np.median), low=some(a1[:, 1] < 1.5, lambda x: 100 * x.mean()), lands=len(a2), rock=some(a2[:, 0], np.median), bounce=some(a2[:, 1], lambda x: 100 * x.mean())); a3 = np.array(c.pop("touch"), float).reshape(-1, 2); c.update(flat=some(a3[:, 0], lambda x: 100 * x.mean()), hop=some(a3[:, 1], lambda x: 100 * x.mean()))
        t = np.array(c.pop("late"), float).reshape(-1, 3); c["late_leg"], c["late_arm"], c["fullness"] = (float(np.nanmedian(t[:, j])) if np.isfinite(t[:, j]).any() else float("nan") for j in (0, 1, 2)); y = np.array(c.pop("fly"), float).reshape(-1, 3); c.update(flights=len(y), fly_ref=float(np.median(y[:, 0])) if len(y) else float("nan"), fly=float(np.median(y[:, 1])) if len(y) else float("nan"), flown=100 * float((y[:, 1] > 1).mean()) if len(y) else float("nan"), fly_wob=float(np.nanmedian(y[:, 2])) if len(y) else float("nan"))
        e = np.array(c.pop("e")); v = np.sqrt(np.average(e[:, 1:], axis=0, weights=e[:, 0])) if len(e) else [float("nan")] * 8; c.update(ankle=float(v[0]), wrist=float(v[1]), acc=float(v[2]), shake=float(v[3]), tilt=float(v[4]), ankle_own=float(v[5]), wrist_own=float(v[6]), tilt_own=float(v[7]), per_min=60 * c["fall"] / c["sec"], hit=100 * c["hit"] / c["sec"])
    json.dump(out, open(a.out, "w"), ensure_ascii=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("--ckpt", nargs="+", required=True, help="名字=检查点"); ap.add_argument("--out", default="stress.json"); ap.add_argument("--repeats", type=int, default=8); ap.add_argument("--device", default="cuda:0"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--stride", type=int, default=2, help="算手脚误差时每几拍取一拍"); ap.add_argument("--set", choices=list(SETS), default="main"); ap.add_argument("--one", action="store_true"); ap.add_argument("--clips", default=None, help="--set run 用的动作目录"); ap.add_argument("--tight", action="store_true", help="缓冲更长的策略也按 75 ms 考（名字里写 @75 时自动加）"); a = ap.parse_args()
    if a.set == "run" and not a.clips:
        raise SystemExit("--set run 要给 --clips 目录")
    if a.one:
        return worker(a)
    res = {}
    for spec in a.ckpt:
        name, path = spec.split("=", 1); part = os.path.abspath(a.out) + f".{name}"; r = subprocess.run([sys.executable, os.path.abspath(__file__), "--one", "--ckpt", f"{name}={os.path.abspath(path)}", "--out", part, "--repeats", str(a.repeats), "--device", a.device, "--seed", str(a.seed), "--stride", str(a.stride), "--set", a.set] + (["--clips", os.path.abspath(a.clips)] if a.clips else []) + (["--tight"] if name.endswith("@75") else []), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if r.returncode:
            print(r.stdout[-3000:]); raise SystemExit(f"{name} 没测成")
        res[name] = json.load(open(part)); print(f"\n{name}（每行是“摔的次数 / 总次数”）" + ("" if a.set in ("move", "run") else f"\n{'摔':>9}{'每分钟摔':>7}{'脚踝mm':>7}{'手腕mm':>7}{'腿加速度':>6}{'腿抖°':>7}{'腿碰%':>7}{'倾斜°':>7}{'抬脚cm':>8}{'太低%':>6}{'落地晃°':>6}{'弹起%':>6}{'平着落%':>6}{'自己弹%':>6}{'高抬%':>6}{'脚距cm':>6}{'力满%':>6}{'多踩/分':>6}{'落地晃速':>5}{'腿晚ms':>6}{'手晚ms':>6}   情况"), flush=True); res[name][0].get("slack") and print(f"  （{name} 的缓冲比下面写的都长 {20 * res[name][0]['slack']} ms；脚踝、倾斜是和此刻的人比，等得久自然大，对齐以后脚踝 {np.mean([c['ankle_own'] for c in res[name]]):.1f} mm）", flush=True)
        if a.set in ("move", "run"):
            print(f"{'摔':>8}{'腿晚ms':>7}{'手晚ms':>7}{'做足%':>7}{'腿抖°':>7}{'抬脚cm':>9}{'高抬%':>7}{'落地晃°':>7}{'弹起%':>7}{'平着落%':>6}{'自己弹%':>6}{'落地晃速':>6}{'腾空 参考/实际cm':>13}{'腾起来%':>7}{'腾空落地晃速':>7}{'手腕mm':>7}   情况")
        for c in res[name] if a.set in ("move", "run") else []:
            print(f"{c['fall']:>4}/{c['n']:<4}{c['late_leg']:>8.0f}{c['late_arm']:>8.0f}{c['fullness']:>9.0f}{c['shake']:>9.2f}{c['lift']:>7.1f}/{c['lift_ref']:.1f}{c['kick']:>9.0f}{c['rock']:>10.2f}{c['bounce']:>9.0f}{c['flat']:>9.0f}{c['hop']:>9.0f}{c['wob']:>10.0f}{c['fly_ref']:>14.1f}/{c['fly']:.1f}{c['flown']:>10.0f}{c['fly_wob']:>11.0f}{c['wrist']:>10.1f}   {c['name']}" + ("   " + "，".join(sorted(c["where"])[:4]) if c["where"] else ""), flush=True)
        if a.set in ("move", "run"):
            print("  走和跑分开（按参考里那一刻在走还是在跑；抬脚 = 每次摆腿的最高点，拖着 = 抬不到人的三成）\n" + f"{'次数':>8}{'抬脚 人/机器人cm':>12}{'够到%':>6}{'拖着%':>6}{'朝向差° 平时/转身':>13}{'脚尖朝向差°':>7}{'走出的路%':>7}   情况")
        for c in res[name] if a.set in ("move", "run") else []:
            for k_, n_ in (("walk", "走"), ("run", "跑")):
                if c[k_ + "_swings"] >= 10:
                    print(f"{c[k_ + '_swings']:>9}{c[k_ + '_high_ref']:>12.1f}/{c[k_ + '_high']:.1f}{c[k_ + '_share']:>12.0f}{c[k_ + '_drag']:>9.0f}{c[k_ + '_yaw']:>12.1f}/{c[k_ + '_turn']:.1f}{c[k_ + '_toe']:>13.1f}{c[k_ + '_way']:>12.0f}   {n_}的时候｜{c['name']}", flush=True)
        for c in res[name] if a.set not in ("move", "run") else []:
            print(f"{c['fall']:>5}/{c['n']:<4}{c['per_min']:>10.2f}{c['ankle']:>9.1f}{c['wrist']:>9.1f}{c['acc']:>10.1f}{c['shake']:>8.2f}{c['hit']:>9.1f}{c['tilt']:>9.2f}{c['lift']:>5.1f}/{c['lift_ref']:.1f}{c['low']:>8.0f}{c['rock']:>9.2f}{c['bounce']:>8.0f}{c['flat']:>9.0f}{c['hop']:>9.0f}{c['kick']:>8.0f}{c['width']:>8.1f}{c['full']:>8.1f}{c['extra']:>8.1f}{c['wob']:>8.0f}{c['late_leg']:>9.0f}{c['late_arm']:>8.0f}   {c['name']}" + ("   " + "，".join(sorted(c["where"])[:4]) if c["where"] else ""), flush=True)
    json.dump(res, open(a.out, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
