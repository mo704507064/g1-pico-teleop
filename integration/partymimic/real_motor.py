#!/usr/bin/env python3
"""T12：按真机测出来的电机练。打在已经打过 improve.py v2、lag_aware.py v1、leg_clear.py v1、motor_model.py v1 的 PartyMimic 拷贝上；不给 --real_* 时行为和 T11 的代码逐位相同。

    python3 integration/partymimic/real_motor.py <打过前四个改动的拷贝>

为什么：2026-12-29 真机走路晃、抬脚低（f3 策略，210 秒）。用体重反推：膝和髋俯仰实际输出的力只有电机报告值的 82～86%，踝基本正常但有约 2 N·m 干摩擦；阻尼踝俯仰是设定的 1.5 倍、踝侧摆 0.57 倍、
腰侧摆 0.55 倍、腰俯仰 1.7 倍。把这些放进仿真，f3 的抬脚高度、步宽、腿误差、倾斜都和真机对上。T11 没练到：它的“力气”只降最大力矩的上限（平时走路用不到），刚度是每个关节各抽各的，两边膝和髋俯仰同时弱到真机这个程度只有约 0.1%。
    --real_weak  0.7,1          两条腿的髋、膝一起出力不足：整机抽一个倍数，乘在刚度、阻尼、最大力矩上（一起变小才是“出力少”）
    --real_other 0.85,1         其余关节（踝、腰、手臂）共用的另一个倍数
    --real_kd    1              阻尼的中心改成真机测的倍数（KD_REAL），--dr_kd 在它周围抽。0 = 不改
    --real_dry   1              干摩擦按真机测的量级（DRY_MAX，N·m）每个关节在 0 到上限之间抽，代替 --motor_dry。这个数是上限的倍数，0 = 不改
发给真机的 kp、kd 不变，这里模拟的是电机执行得不准。世界模型和价值网络看得到（xi 里的 kp、kd、motor_dry），策略看不到。
考试（stress.py --set real）和 g1_live 的分析也用这里的数。髋侧摆、髋旋、踝侧摆的出力从站立数据里算不准：髋侧摆、髋旋按和膝一样处理。
"""
import os
import re
import sys

KD_REAL = {r".*_ankle_pitch_joint": 1.53, r".*_ankle_roll_joint": 0.57, r"waist_roll_joint": 0.55, r"waist_pitch_joint": 1.71, r".*_(hip_.*|knee)_joint|waist_yaw_joint": 0.92, r".*_(shoulder_.*|elbow|wrist_roll)_joint": 0.84, r".*_wrist_(pitch|yaw)_joint": 0.98}
DRY_REAL = {r".*_hip_.*_joint": 1.0, r".*_knee_joint": 0.5, r".*_ankle_.*_joint": 2.2, r"waist_.*_joint": 0.3, r".*_(shoulder_.*|elbow|wrist_.*)_joint": 0.15}            # 真机（考试用），N·m
DRY_MAX = {r".*_hip_.*_joint": 2.5, r".*_knee_joint": 2.5, r".*_ankle_.*_joint": 4.0, r"waist_.*_joint": 1.0, r".*_(shoulder_.*|elbow|wrist_roll)_joint": 0.5, r".*_wrist_(pitch|yaw)_joint": 0.25}  # 训练的上限
LEG = r".*_(hip_(pitch|roll|yaw)|knee)_joint"


def per_joint(table, names):
    """表 → 每个关节一个数；有关节对不上就报错"""
    out = []
    for n in names:
        v = [x for p, x in table.items() if re.fullmatch(p, n)]
        assert len(v) == 1, (n, v)
        out.append(v[0])
    return out


NEW = f'''

# --real_*: the G1 as measured on 2026-12-29 (T12). WEAK / OTHER: share of the motors' torque that reaches the hips and knees / the
# other joints, one draw each per env, on kp, kd and the torque limit alike; KDC: per-joint centre of the kd scale; DRYNM: per-joint
# upper bound of the Coulomb friction (N m), instead of DRY. xi: kp and kd hold the product, motor_dry holds N m.
REAL = False
WEAK, OTHER = (1.0, 1.0), (1.0, 1.0)
KP, KD = (1.0, 1.0), (1.0, 1.0)  # --dr_kp, --dr_kd
KDC = None
DRYNM = None
LEG = {LEG!r}
KD_REAL = {KD_REAL!r}
DRY_MAX = {DRY_MAX!r}


def per_joint(table, names):
    import re

    out = []
    for n in names:
        v = [x for p, x in table.items() if re.fullmatch(p, n)]
        assert len(v) == 1, (n, v)
        out.append(v[0])
    return out


def real_from(args, rng, names):
    global REAL, WEAK, OTHER, KP, KD, KDC, DRYNM
    if not (args.real_weak or args.real_other or args.real_kd or args.real_dry):
        return
    assert args.dr_kp and args.dr_kd, "--real_* needs --dr_kp and --dr_kd"
    REAL = True
    WEAK, OTHER = rng(args.real_weak or "1,1"), rng(args.real_other or "1,1")
    KP, KD = rng(args.dr_kp), rng(args.dr_kd)
    KDC = per_joint(KD_REAL, names) if args.real_kd else [1.0] * len(names)
    if args.real_dry:
        assert not args.motor_dry, "--real_dry replaces --motor_dry"
        DRYNM = [args.real_dry * x for x in per_joint(DRY_MAX, names)]
    print(f"--real: hips and knees give {{WEAK[0]:g}}-{{WEAK[1]:g}} of the torque together, the rest {{OTHER[0]:g}}-{{OTHER[1]:g}}; kd centre "
          f"{{min(KDC):g}}-{{max(KDC):g}}; dry friction up to {{max(DRYNM) if DRYNM else 0:g}} N m", flush=True)


def _mult(names, a, b):
    import re

    return [a if re.fullmatch(LEG, n) else b for n in names]


def gain_norm(kind, names, old):
    """Centre and half-range of xi's kp / kd slices."""
    if not REAL:
        return old
    r, c = (KP, [1.0] * len(names)) if kind == "kp" else (KD, KDC)
    lo = [x * k * r[0] for x, k in zip(_mult(names, WEAK[0], OTHER[0]), c)]
    hi = [x * k * r[1] for x, k in zip(_mult(names, WEAK[1], OTHER[1]), c)]
    return [(x + y) / 2 for x, y in zip(lo, hi)], [max((y - x) / 2, 1e-6) for x, y in zip(lo, hi)]


def weaken(sim, env, env_ids):
    """After mjlab's dr.pd_gains (scaled from the defaults) and startup's torque limits: called once, all envs."""
    n, dev = len(env_ids), env.device
    assert n == env.num_envs, "--real_* is drawn once per env"
    names = list(env.robot.joint_names)
    u = lambda r: torch.empty(n, 1, device=dev).uniform_(*r)  # noqa: E731
    leg = torch.tensor(_mult(names, 1.0, 0.0), device=dev)
    k = u(WEAK) * leg + u(OTHER) * (1 - leg)
    c = torch.tensor(KDC, device=dev)
    for act in env.robot.actuators:
        i, j = act.global_ctrl_ids, act.target_ids
        sim.model.actuator_gainprm[:, i, 0] *= k[:, j]
        sim.model.actuator_biasprm[:, i, 1] *= k[:, j]
        sim.model.actuator_biasprm[:, i, 2] *= k[:, j] * c[j]
        sim.model.actuator_forcerange[:, i] *= k[:, j].unsqueeze(-1)
'''

SIM = [("def add_xi(add, J: int):\n", "def add_xi(add, J: int):  # noqa: D103\n"),
       ('    add("motor_dry", [mid(DRY)] * J, [half(DRY)] * J)\n', '''    if DRYNM is not None:
        add("motor_dry", [x / 2 for x in DRYNM], [max(x / 2, 1e-6) for x in DRYNM])
    else:
        add("motor_dry", [mid(DRY)] * J, [half(DRY)] * J)
'''),
       ("    tau, k, dry = u(1, TAU), u(1, STRENGTH), u(J, DRY)\n", '''    tau, k, dry = u(1, TAU), u(1, STRENGTH), u(J, DRY)
    if DRYNM is not None:
        dry = torch.rand_like(dry) * torch.tensor(DRYNM, device=dev)
'''),
       ("    sim.model.dof_frictionloss[:, dof_ids] = dry * effort\n", "    sim.model.dof_frictionloss[:, dof_ids] = dry * effort if DRYNM is None else dry\n")]
DR = [('            add("kp", [1.0] * J, [0.2] * J)\n            add("kd", [1.0] * J, [0.5] * J)\n', '''            add("kp", *motorsim.gain_norm("kp", robot.joint_names, ([1.0] * J, [0.2] * J)))
            add("kd", *motorsim.gain_norm("kd", robot.joint_names, ([1.0] * J, [0.5] * J)))
'''),
      ('''            func(env, env_ids, asset_cfg=cfg, **params)
        if self.recompute > RecomputeLevel.none:
''', '''            func(env, env_ids, asset_cfg=cfg, **params)
        if motorsim.REAL:
            motorsim.weaken(sim, env, env_ids)
        if self.recompute > RecomputeLevel.none:
''')]
TRAIN = [('''parser.add_argument("--dr_links", type=str,''', '''parser.add_argument("--real_weak", type=str, default="", help="lo,hi: share of the torque that hips and knees give, one per env")
parser.add_argument("--real_other", type=str, default="", help="lo,hi: the same for the other joints, one per env")
parser.add_argument("--real_kd", type=int, default=0, help="1: --dr_kd is drawn around the G1's measured per-joint damping")
parser.add_argument("--real_dry", type=float, default=0.0, help="Coulomb friction, per joint uniform up to this times the G1's bound (N m)")
parser.add_argument("--dr_links", type=str,'''),
         ('''    robot = motorsim.with_friction(robot)
''', '''    motorsim.real_from(args, _rng, robot.joint_names)
    robot = motorsim.with_friction(robot)
''')]
MARK = "real_motor.py v1"


def apply(root):
    src = os.path.join(root, "src", "partymimic"); mark = os.path.join(root, ".real_motor"); base = os.path.join(root, ".motor_model")
    if os.path.exists(mark):
        if open(mark).read().strip() == MARK:
            return False
        raise SystemExit(f"!! {root} 打过另一版改动：换一份干净的拷贝")
    if not os.path.exists(base) or "v1" not in open(base).read():
        raise SystemExit(f"!! {root} 还没有打 motor_model.py v1")
    done = {}
    for f, R in (("motorsim.py", SIM), ("dr.py", DR), ("train.py", TRAIN)):
        s = open(os.path.join(src, f), encoding="utf-8").read()
        for a, b in R:
            if s.count(a) != 1:
                raise SystemExit(f"!! {f} 和预期的版本不同（{a.strip()[:60]} 出现 {s.count(a)} 次）")
            s = s.replace(a, b)
        done[f] = s + (NEW if f == "motorsim.py" else "")
    for name, x in done.items():
        compile(x, name, "exec")
    for name, x in done.items():
        open(os.path.join(src, name), "w", encoding="utf-8").write(x)
    open(mark, "w").write(MARK + "\n"); return True


if __name__ == "__main__":
    print("改好了" if apply(sys.argv[1]) else "已经改过")
