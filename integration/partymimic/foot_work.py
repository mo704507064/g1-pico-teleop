#!/usr/bin/env python3
"""T13：脚抬到位、落地不抖。打在已经打过 improve.py v2、lag_aware.py v1、leg_clear.py v1、motor_model.py v1 的 PartyMimic 拷贝上；不给新开关时行为和 T11 的代码逐位相同。

    python3 integration/partymimic/foot_work.py <打过前四个改动的拷贝>

    --foot_lift 0.5 --lift_extra 0.01    参考里这只脚抬着（鞋底离地 8 mm 以上）而机器人的鞋底没到，就按比例扣掉跟踪得分：权重 × min(差多少 / 2 cm, 2)，两只脚平均
                                         目标 = 参考的鞋底高度 + 最多 1 cm（1 cm 以下不加，3 cm 以上加满），最高算到 8 cm；抬得比目标高不扣。只在参考的身体直立时算
    --foot_steady 0.4 --steady_w_std 1 --steady_v_std 0.2   参考里踩着地的脚，转动、平移和参考不一样就按比例扣掉跟踪得分：权重 × (1 − exp(−(Δω/1)² − (Δv/0.2)²))，两只脚平均
                                         公式和 PartyMimic 自带的 --foot_stance 一样，但写成扣分：自带的是加分，会把每步的满分抬高约两成，而价值网络限在 ±10（γ 0.99），T11 正常走路已经接近上限
两项合计最多扣掉八成跟踪得分，不会变负：直接减的话，训练初期每步得分会是负的，策略会学成早点摔倒。

为什么（2026-12-30，12-18 录制里的走路 + 12-29 真机记录）：
  - 参考的鞋底抬 3 cm，T7～T11 和 f3 都只抬 1.6～2.0 cm；参考 1～3 cm 的步子只剩 0.6～1.1 cm，6 cm 以上的步子基本跟得上。因为脚踝的奖励宽 5 cm，差 2 cm 只少约 0.7% 的分，不值得为它冒险。
  - 落地后 0.25 秒内脚掌来回晃 0.9～1.4°（参考 0.2～0.4°），真机 f3 0.91°，仿真 f3 0.94°：没有一项奖励管支撑脚稳不稳。
只加在训练用的奖励里（w_contact > 0 时），评测的分数不变。脚底高度用碰撞胶囊的端点算，脚尖、脚跟哪个低算哪个。
"""
import os
import sys

NEW = '''"""--foot_lift: height of the feet's soles (lowest point of the foot's collision capsules), robot against reference."""

from __future__ import annotations

import mujoco
import numpy as np
import torch

from .rotations import mv3

NAMES = ("left_ankle_roll_link", "right_ankle_roll_link")


def sole_points(robot, device: str):
    """End points of the foot capsules in the ankle-roll frames, (2, 1, n, 3), and their common radius."""
    m = mujoco.MjModel.from_xml_path(robot.mjcf_path)
    out, rad = [], set()
    for b in NAMES:
        pts = []
        for g in range(m.ngeom):
            if m.geom_bodyid[g] != m.body(b).id or not m.geom(g).name.endswith("_collision"):
                continue
            assert m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE, m.geom(g).name
            R = np.zeros(9)
            mujoco.mju_quat2Mat(R, m.geom_quat[g])
            h = R.reshape(3, 3)[:, 2] * m.geom_size[g][1]
            pts += [m.geom_pos[g] - h, m.geom_pos[g] + h]
            rad.add(round(float(m.geom_size[g][0]), 6))
        out.append(np.array(pts))
    assert len(rad) == 1 and out[0].shape == out[1].shape and len(out[0]) > 0, rad
    return torch.tensor(np.stack(out), dtype=torch.float32, device=device), rad.pop()


def height(p, R, pts, r: float):
    """World height of the lowest point of each foot; p (..., 2, 3), R (..., 2, 3, 3) -> (..., 2)."""
    row = R[..., 2, :]  # third row: world z of a foot-frame vector
    return p[..., 2] + (row.unsqueeze(-2) * pts).sum(-1).min(-1).values - r


def set_floor(motion, feet, pts, r: float, q: float = 0.05):
    """motion.sole_h (frames, 2): the reference soles' height above the clip's own floor (the q-quantile of each foot),
    0 where the reference pelvis is not upright."""
    z, up = [], []
    with torch.no_grad():
        for s in range(0, motion.num_frames, 65536):
            f = torch.arange(s, min(s + 65536, motion.num_frames), device=motion.device)
            bp, bR, _, _ = motion.bodies(f)
            z.append(height(bp[:, feet], bR[:, feet], pts, r)), up.append(motion.root_R[f][:, 2, 2])
    z, up = torch.cat(z), torch.cat(up)
    for s, n in zip(motion.clip_start.tolist(), motion.clip_len.tolist()):
        z[s : s + n] -= z[s : s + n].quantile(q, dim=0)
    motion.sole_h = z * (up > 0.8).unsqueeze(-1)
    return motion.sole_h


def target(h, extra: float, cap: float = 0.08):
    return (h + extra * ((h - 0.01) / 0.02).clamp(0.0, 1.0)).clamp(max=cap)


def short(h_ref, h, extra: float, on: float = 0.008):
    """How far (m) each sole is below its target while the reference foot is in the air."""
    return (target(h_ref, extra) - h).clamp(min=0.0) * (h_ref > on)
'''

MDP = [('''    contact_floor: bool = False
''', '''    w_steady: float = 0.0
    steady_w_std: float = 1.0
    steady_v_std: float = 0.2
    """--foot_steady: --foot_stance's kernel as a share taken off the tracking reward, w_steady c_ref (1 - exp(...)), mean over
    the feet: the largest reward per step (the critic's range against --v_clip) stays, and it never turns negative (a policy
    that cannot walk yet must not gain by falling early)."""
    w_lift: float = 0.0
    lift_extra: float = 0.0
    """--foot_lift: share w_lift min(short / 2 cm, 2) taken off the tracking reward, mean over the feet, short: how far the sole
    is below the reference's sole height (+ up to lift_extra) while the reference foot is in the air."""
    contact_floor: bool = False
'''),
       ('''            r = r + w_contact * r_contact.mean(-1) * CONTROL_DT
''', '''            r = r + w_contact * r_contact.mean(-1) * CONTROL_DT
            if c.w_steady > 0 or c.w_lift > 0:
                share = 0.0
                if c.w_steady > 0:
                    e_sw = ((bw - mbw)[..., self.feet, :] ** 2).sum(-1) / c.steady_w_std**2
                    e_sv = ((bv - mbv)[..., self.feet, :] ** 2).sum(-1) / c.steady_v_std**2
                    share = share + c.w_steady * (rc[f] * (1 - torch.exp(-e_sw - e_sv))).mean(-1)
                if c.w_lift > 0:
                    hz = footwork.height(bp[..., self.feet, :], bR[..., self.feet, :, :], self.sole[0], self.sole[1])
                    miss = footwork.short(m.sole_h[f], hz, c.lift_extra)
                    share = share + c.w_lift * (miss / 0.02).clamp(max=2.0).mean(-1)
                r = r - r_track * CONTROL_DT * share.clamp(max=0.8)
''')]
TRAIN = [('''parser.add_argument("--contact_floor", action="store_true",''', '''parser.add_argument("--foot_steady", type=float, default=0.0,
                    help="weight of the training cost on stance feet that rock or slip against the reference's (0 = off)")
parser.add_argument("--steady_w_std", type=float, default=1.0, help="--foot_steady: angular velocity std (rad/s)")
parser.add_argument("--steady_v_std", type=float, default=0.2, help="--foot_steady: linear velocity std (m/s)")
parser.add_argument("--foot_lift", type=float, default=0.0,
                    help="weight of the training cost on soles below the reference's while its foot is in the air (0 = off)")
parser.add_argument("--lift_extra", type=float, default=0.0, help="--foot_lift: ask for up to this much more than the reference (m)")
parser.add_argument("--contact_floor", action="store_true",'''),
         ('''w_foot=args.foot_stance, contact_floor=args.contact_floor))''', '''w_foot=args.foot_stance, w_steady=args.foot_steady,
                    steady_w_std=args.steady_w_std, steady_v_std=args.steady_v_std, w_lift=args.foot_lift, lift_extra=args.lift_extra,
                    contact_floor=args.contact_floor))'''),
         ('''motion.set_ref_contact(FEET)
LEG = None
''', '''motion.set_ref_contact(FEET)
if args.foot_lift > 0:
    from partymimic import footwork

    assert FEET and args.contact_reward > 0 and not args.terrain, "--foot_lift: g1 feet, --contact_reward, flat ground"
    mdp.sole = footwork.sole_points(robot, dev)
    _h = footwork.set_floor(motion, FEET, *mdp.sole)
    _on = _h > 0.008
    print(f"--foot_lift {args.foot_lift:g}: soles in the air {100 * float(_on.float().mean()):.0f} % of the foot frames, "
          f"height there median {100 * float(_h[_on][:4000000].median()):.1f} cm; one foot 2 cm short costs "
          f"{50 * args.foot_lift:.0f} % of the tracking reward", flush=True)
if args.foot_steady > 0:
    assert FEET and args.contact_reward > 0, "--foot_steady: g1 feet, --contact_reward"
    print(f"--foot_steady {args.foot_steady:g}: std {args.steady_w_std:g} rad/s, {args.steady_v_std:g} m/s; reference feet down "
          f"{100 * float(motion.ref_contact.mean()):.0f} % of the foot frames", flush=True)


def foot_diag():
    """Simulated envs now: soles below the reference's (cm, feet in the air), stance feet against the reference (0-1)."""
    with torch.no_grad():
        S, f = env.state(), env.f
        bp, bR, bv, bw = (x[:, FEET] for x in kin.forward(*S))
        _, _, mv, mw = (x[:, FEET] for x in motion.bodies(f))
        air = motion.sole_h[f] > 0.008
        d = footwork.short(motion.sole_h[f], footwork.height(bp, bR, *mdp.sole), 0.0)
        s = torch.exp(-((bw - mw) ** 2).sum(-1) / args.steady_w_std**2 - ((bv - mv) ** 2).sum(-1) / args.steady_v_std**2)
        c = motion.ref_contact[f]
        return 100 * float((d * air).sum() / air.sum().clamp(min=1)), float((s * c).sum() / c.sum().clamp(min=1))


LEG = None
'''),
         ('''float((LEG.gap(env.state()[4]) < 0.003).float().mean())) if LEG is not None else "")
''', '''float((LEG.gap(env.state()[4]) < 0.003).float().mean())) if LEG is not None else "")
              + (" | feet sim short {:.2f} cm steady {:.3f}".format(*foot_diag()) if args.foot_lift > 0 else "")
''')]
MARK = "foot_work.py v1"


def apply(root):
    src = os.path.join(root, "src", "partymimic"); mark = os.path.join(root, ".foot_work"); base = os.path.join(root, ".motor_model")
    if os.path.exists(mark):
        if open(mark).read().strip() == MARK:
            return False
        raise SystemExit(f"!! {root} 打过另一版改动：换一份干净的拷贝")
    if not os.path.exists(base) or "v1" not in open(base).read():
        raise SystemExit(f"!! {root} 还没有打 motor_model.py v1")
    done = {"footwork.py": NEW}
    for f, R in (("mdp.py", MDP), ("train.py", TRAIN)):
        s = open(os.path.join(src, f), encoding="utf-8").read()
        for a, b in R:
            if s.count(a) != 1:
                raise SystemExit(f"!! {f} 和预期的版本不同（{a.strip()[:60]} 出现 {s.count(a)} 次）")
            s = s.replace(a, b)
        done[f] = s
    import re
    s = done["mdp.py"]; a = re.findall(r"^from \. import (.*)$", s, re.M)
    if len(a) != 1:
        raise SystemExit("!! mdp.py 的 import 和预期的版本不同")
    done["mdp.py"] = s.replace(f"from . import {a[0]}\n", "from . import " + ", ".join(sorted([x.strip() for x in a[0].split(",")] + ["footwork"])) + "\n")
    for name, x in done.items():
        compile(x, name, "exec")
    for name, x in done.items():
        open(os.path.join(src, name), "w", encoding="utf-8").write(x)
    open(mark, "w").write(MARK + "\n"); return True


if __name__ == "__main__":
    print("改好了" if apply(sys.argv[1]) else "已经改过")
