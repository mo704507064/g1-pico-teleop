#!/usr/bin/env python3
"""训练时把电机当成真的电机：打在已经打过 improve.py v2、lag_aware.py v1、leg_clear.py v1 的 PartyMimic 拷贝上；不给 --motor_* 时行为和原来逐位相同。

    python3 integration/partymimic/motor_model.py <打过前三个改动的拷贝>

为什么：T10 训练时电机是“照指令立刻出力、刚度阻尼分毫不差、没有干摩擦”的理想电机，只有整段的指令延时。2026-12-29 在仿真里试：单独一项不准基本扛得住，几项叠在一起（摩擦 0.4、力矩弱 10%、
刚度阻尼 ±20%、干摩擦、重量、延时乱跳）17 次摔 5 次。电机的力矩 = 力气 × 裁剪(刚度 × (滤过的目标 − 角度) − 阻尼 × 速度) − 干摩擦，每台仿真机器人抽一套，一直不变：
    --dr_kp / --dr_kd           刚度、阻尼的倍数，每个关节一个（PartyMimic 原来就有，T3–T10 没开）。部署时发的 kp、kd 不变，这里模拟的是电机执行得不准
    --motor_dry  0,0.02         干摩擦，每个关节一个，占该关节最大力矩的比例（髋、膝最多 2.8 N·m，踝 1 N·m，肩肘 0.5 N·m）
    --motor_strength 0.8,1      最大力矩的倍数，整机一个（电压低、发热时力气变小）
    --motor_tau  0,8            阶跃响应的时间常数（毫秒），整机一个：目标角先过一阶滤波才起作用，电机不会一步到位
    --act_lag_jit 1             延时每拍再抖 ±1 小步（±5 ms）；要和 --act_lag_env 一起用
    --dr_links   0.85,1.15      各段的重量和惯量，每段一个（躯干和手腕除外：已经有重心偏移和手上负重）
世界模型和价值网络看得到这些数（xi），策略看不到，要靠前 10 拍的反馈自己适应。真机的数用 g1_live/check.sh motor 吊着量，再回来改范围。
原来就有的 --dr_damping（自带阻尼 ±20%）对 G1 不起作用：模型里自带阻尼是 0。这里不改它，免得和 T10 不好比。
"""
import os
import sys

NEW = '''"""--motor_*: a motor that is not ideal, one draw per env, part of the sim context xi (seen by the world model and the critic,
not by the policy): Coulomb friction of each joint, the torque limit's scale, and a first-order response to the joint target."""

from __future__ import annotations

import torch

enabled = False
TAU = (0.0, 0.0)  # s
DRY = (0.0, 0.0)  # share of the joint's torque limit
STRENGTH = (1.0, 1.0)
FIELDS = ("actuator_forcerange", "dof_frictionloss")
SEED_FRICTION = 1e-4  # N m, in the compiled model, so that MuJoCo-Warp reserves the friction constraints' rows and entries


def add_xi(add, J: int):
    half = lambda r: max((r[1] - r[0]) / 2, 1e-6)  # noqa: E731
    mid = lambda r: (r[0] + r[1]) / 2  # noqa: E731
    add("motor_tau", [mid(TAU)], [half(TAU)])
    add("motor_strength", [mid(STRENGTH)], [half(STRENGTH)])
    add("motor_dry", [mid(DRY)] * J, [half(DRY)] * J)


def with_friction(robot):
    """The robot with a tiny friction loss on every joint and room for the 29 extra constraint rows."""
    from dataclasses import replace

    make = robot.robot_cfg

    def cfg():
        c = make()
        art = c.articulation
        return replace(c, articulation=replace(art, actuators=tuple(replace(a, frictionloss=SEED_FRICTION) for a in art.actuators)))

    return replace(robot, robot_cfg=cfg, njmax=robot.njmax + 40)


def startup(sim, env, layout, xi, dof_ids):
    N, dev = xi.shape[0], xi.device
    u = lambda n, r: torch.empty(N, n, device=dev).uniform_(*r)  # noqa: E731
    J = len(dof_ids)
    tau, k, dry = u(1, TAU), u(1, STRENGTH), u(J, DRY)
    xi[:, layout.slices["motor_tau"]], xi[:, layout.slices["motor_strength"]], xi[:, layout.slices["motor_dry"]] = tau, k, dry
    lim = sim.get_default_field("actuator_forcerange")
    effort = torch.zeros(J, device=dev)
    for act in env.robot.actuators:
        effort[act.target_ids] = lim[act.global_ctrl_ids, 1]
    assert bool((effort > 0).all()), "a joint without a torque limit"
    sim.model.actuator_forcerange[:] = lim.unsqueeze(0) * k.unsqueeze(-1)
    sim.model.dof_frictionloss[:, dof_ids] = dry * effort


def link_partners(robot):
    """For the left-right mirror of xi's link_mass: the index of each link's partner (the links in XiLayout's order)."""
    import re

    import mujoco

    m = mujoco.MjModel.from_xml_path(robot.mjcf_path)
    skip = (robot.com_body, *robot.dr.link_mass_exclude)
    names = [m.body(b).name for b in range(1, m.nbody) if not any(re.fullmatch(p, m.body(b).name) for p in skip)]
    return [names.index(n.replace("left_", "@").replace("right_", "left_").replace("@", "right_")) for n in names]


def gain(xi, layout, dt: float):
    """(N, 1) share of the way to the target covered in one physics substep."""
    return 1 - torch.exp(-dt / xi[:, layout.slices["motor_tau"]].clamp(min=1e-5))
'''

DR = [("from . import actlag, grip, terrain\n", "from . import actlag, grip, motorsim, terrain\n"),
      ('''        if terrain.enabled:  # raw boxes, last (terrain.with_scan replaces them by the height scan)
''', '''        if motorsim.enabled:
            motorsim.add_xi(add, J)
        if terrain.enabled:  # raw boxes, last (terrain.with_scan replaces them by the height scan)
'''),
      ('''        for func, cfg, _ in self._terms:
            cfg.resolve(env.scene)
''', '''        if motorsim.enabled and not eval_mode:
            fields.update(motorsim.FIELDS)
        for func, cfg, _ in self._terms:
            cfg.resolve(env.scene)
'''),
      ('''        if c.static and not self.eval_mode:
            self._params(xi, torch.arange(N, device=dev))
''', '''        if motorsim.enabled and not self.eval_mode:
            motorsim.startup(sim, self.env, self.layout, xi, self.dof_ids)
        if c.static and not self.eval_mode:
            self._params(xi, torch.arange(N, device=dev))
''')]
MIRROR = [("from . import terrain\n", "from . import motorsim, terrain\n"),
          ('_PER_JOINT = ("kp", "kd", "armature", "damping")', '_PER_JOINT = ("kp", "kd", "armature", "damping", "motor_dry")'),
          ('"solref", "torsion", *_PER_JOINT}\n', '''"solref", "torsion", "motor_tau", "motor_strength", "link_mass", *_PER_JOINT}
        self.links = torch.tensor(motorsim.link_partners(robot), device=device) if "link_mass" in xi_slices else None
'''),
          ('        if "a_prev2" in self.xi_slices:\n', '''        if self.links is not None:
            out[..., self.xi_slices["link_mass"]] = xi[..., self.xi_slices["link_mass"]][..., self.links]
        if "a_prev2" in self.xi_slices:
''')]
LAG = [("PREV2: slice | None = None\n", "PREV2: slice | None = None\nJIT = 0.0  # --act_lag_jit: extra uniform +-JIT substeps, drawn per control step\n"),
       ("    n = torch.floor(x + torch.rand_like(x))\n", '''    if JIT > 0:
        x = (x + JIT * (2 * torch.rand_like(x) - 1)).clamp(min=0.0)
    n = torch.floor(x + torch.rand_like(x))
''')]
ENV = [("        self.prev2_target = torch.zeros(self.N, self.J, device=dev)  # --act_lag_env\n", '''        self.prev2_target = torch.zeros(self.N, self.J, device=dev)  # --act_lag_env
        self.motor = motorsim.enabled and self.randomize
        self.soft_target = torch.zeros(self.N, self.J, device=dev)  # --motor_tau: the target the motors have reached
'''),
       ('''        for k in range(DECIMATION):
            if lagged:
                tgt = torch.where(k < lag, self.prev_target, target)
                self.robot.set_joint_position_target(torch.where(k < lag - DECIMATION, self.prev2_target, tgt) if own else tgt)
''', '''        if self.motor:
            assert own
            soft = torch.where(ep_step.unsqueeze(-1) == 0, target, self.soft_target)
            m_gain = motorsim.gain(xi, self.layout, PHYSICS_DT)
        for k in range(DECIMATION):
            if lagged:
                tgt = torch.where(k < lag, self.prev_target, target)
                if self.motor:
                    soft = soft + m_gain * (torch.where(k < lag - DECIMATION, self.prev2_target, tgt) - soft)
                    self.robot.set_joint_position_target(soft)
                else:
                    self.robot.set_joint_position_target(torch.where(k < lag - DECIMATION, self.prev2_target, tgt) if own else tgt)
'''),
       ('''        if lagged:
            self.prev_target.copy_(target)
        S1 = self.state()
''', '''        if self.motor:
            self.soft_target.copy_(soft)
        if lagged:
            self.prev_target.copy_(target)
        S1 = self.state()
''')]
TRAIN = [('''parser.add_argument("--leg_clear", type=float, default=0.0,
''', '''parser.add_argument("--act_lag_jit", type=float, default=0.0, help="--act_lag_env: extra uniform +-this many substeps, drawn per control step")
parser.add_argument("--motor_tau", type=str, default="", help="lo,hi (ms): time constant of the motors' first-order response to the joint target, per env")
parser.add_argument("--motor_dry", type=str, default="", help="lo,hi: Coulomb friction of each joint, as a share of its torque limit, per env and joint")
parser.add_argument("--motor_strength", type=str, default="", help="lo,hi: scale of all torque limits, per env")
parser.add_argument("--dr_links", type=str, default="", help="lo,hi: mass (and inertia) scale of each link but the torso and the wrists, per env")
parser.add_argument("--leg_clear", type=float, default=0.0,
'''),
         ('''if _dr:
    robot = dataclasses.replace(robot, dr=dataclasses.replace(robot.dr, static=True, **_dr))
''', '''if args.dr_links:
    _dr.update(link_mass_range=_rng(args.dr_links), link_mass_exclude=(".*_wrist_yaw_link",))
if _dr:
    robot = dataclasses.replace(robot, dr=dataclasses.replace(robot.dr, static=True, **_dr))
if args.motor_tau or args.motor_dry or args.motor_strength:
    from partymimic import motorsim

    assert args.act_lag_env and not GRIP, "--motor_* needs --act_lag_env"
    motorsim.enabled = True
    motorsim.TAU = tuple(x / 1000 for x in _rng(args.motor_tau or "0,0"))
    motorsim.DRY, motorsim.STRENGTH = _rng(args.motor_dry or "0,0"), _rng(args.motor_strength or "1,1")
    robot = motorsim.with_friction(robot)
    print(f"--motor: response {args.motor_tau or 0} ms, dry friction {args.motor_dry or 0} of the torque limit, strength "
          f"{args.motor_strength or 1}, kp {args.dr_kp or 1}, kd {args.dr_kd or args.dr_kp or 1}, links {args.dr_links or 1}, "
          f"lag jitter {args.act_lag_jit:g} substeps", flush=True)
'''),
         ('''    actlag.enabled = True
''', '''    actlag.enabled = True
    actlag.JIT = args.act_lag_jit
''')]
MARK = "motor_model.py v1"


def apply(root):
    src = os.path.join(root, "src", "partymimic"); mark = os.path.join(root, ".motor_model"); base = os.path.join(root, ".leg_clear")
    if os.path.exists(mark):
        if open(mark).read().strip() == MARK:
            return False
        raise SystemExit(f"!! {root} 打过另一版改动：换一份干净的拷贝")
    if not os.path.exists(base) or "v1" not in open(base).read():
        raise SystemExit(f"!! {root} 还没有打 leg_clear.py v1")
    done = {"motorsim.py": NEW}; e = open(os.path.join(src, "env.py"), encoding="utf-8").read(); i = [x for x in e.split("\n") if x.startswith("from . import ") and "actlag" in x]
    if len(i) != 1:
        raise SystemExit("!! env.py 和预期的版本不同（导入）")
    for f, R in (("dr.py", DR), ("actlag.py", LAG), ("mirror.py", MIRROR), ("env.py", [(i[0] + "\n", i[0].replace("grip", "grip, motorsim", 1) + "\n")] + ENV), ("train.py", TRAIN)):
        s = open(os.path.join(src, f), encoding="utf-8").read()
        for a, b in R:
            if s.count(a) != 1:
                raise SystemExit(f"!! {f} 和预期的版本不同（{a.strip()[:60]} 出现 {s.count(a)} 次）")
            s = s.replace(a, b)
        done[f] = s
    for name, x in done.items():
        compile(x, name, "exec")
    for name, x in done.items():
        open(os.path.join(src, name), "w", encoding="utf-8").write(x)
    open(mark, "w").write(MARK + "\n"); return True


if __name__ == "__main__":
    print("改好了" if apply(sys.argv[1]) else "已经改过")
