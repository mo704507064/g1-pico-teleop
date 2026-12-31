#!/usr/bin/env python3
"""训练时让策略自己把两条腿分开，打在已经打过 improve.py v2、lag_aware.py v1 的 PartyMimic 拷贝上；不给 --leg_clear 时行为和原来逐位相同。

    python3 integration/partymimic/leg_clear.py <打过前两个改动的拷贝>

--leg_clear 1.0 --leg_margin 0.05：想象的轨迹里，两条腿（髋、大腿、小腿、脚的碰撞胶囊）最近距离不到 5 cm 就扣分，离得越近扣得越多：
    扣分 = 权重 × 一拍的满分 0.1 × min((0.05 − 距离) / 0.05, 3)
为什么：策略是在学出来的动力学模型里优化的，那个模型不会算两条腿相撞，腿穿过去也不吃亏，所以没有梯度告诉策略要躲开。2026-12-28 查到 T9 小跑时左脚挂到右小腿而摔；
2026-12-29 在交叉步上，参考里两腿已经分开 4 cm，T9 跟着做还是会碰（跟踪误差）。做法和数值来自 MimicNow（arXiv 2612.39768，Apache-2.0，mimicnow/self_collision.py），两处不同：
1. 它用一个小网络近似距离；G1 的腿部碰撞体全是胶囊，这里直接算胶囊之间的精确距离，不用另外拟合。先不带梯度找出最近的一对，再只对这一对求梯度。
2. 它只加在策略的目标里；PartyMimic 的价值网络还要和策略的状态梯度对得上（--v_gcons），所以这里加在训练用的奖励里，策略、价值网络、自我模仿用的是同一个分数。评测的分数不变。
"""
import os
import sys

NEW = '''"""--leg_clear: a training cost on the smallest gap between the two legs, exact on the robot's collision capsules (after
MimicNow, arXiv 2612.39768: the learned dynamics let the legs pass through each other, so the imagined return carries no
gradient away from a leg-leg collision)."""

from __future__ import annotations

import mujoco
import numpy as np
import torch

from .rotations import mm3, mv3, quat_to_mat

LINKS = ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
SKIP = ("foot3", "foot5")  # between two other foot capsules 8-10 mm apart: at most 4 mm on the gap


class LegGap:
    def __init__(self, robot, device: str, margin: float = 0.05, scale: float = 0.1):
        m = mujoco.MjModel.from_xml_path(robot.mjcf_path)
        self.margin, self.scale = float(margin), float(scale)
        t = lambda x: torch.tensor(np.array(x), dtype=torch.float32, device=device)  # noqa: E731
        ids = [[m.body(f"{s}_{n}_link").id for n in LINKS] for s in ("left", "right")]
        for c in ids:
            assert all(m.body_parentid[b] == a for a, b in zip(c, c[1:])) and m.body_parentid[c[0]] == m.body_parentid[ids[0][0]]
        jnt = [[m.body_jntadr[b] for b in c] for c in ids]
        self.q_idx = torch.tensor([[robot.joint_names.index(m.joint(j).name) for j in c] for c in jnt], device=device).flatten()
        self.off_p = t([[m.body_pos[b] for b in c] for c in ids])  # (2, 6, 3)
        self.off_R = quat_to_mat(t([[m.body_quat[b] for b in c] for c in ids]))
        ax = t([[m.jnt_axis[j] for j in c] for c in jnt])
        z = torch.zeros_like(ax[..., 0])
        self.K = torch.stack((z, -ax[..., 2], ax[..., 1], ax[..., 2], z, -ax[..., 0], -ax[..., 1], ax[..., 0], z), -1).view(2, 6, 3, 3)
        self.K2, self.eye = self.K @ self.K, torch.eye(3, device=device)
        self.caps = []
        for s, c in zip(("left", "right"), ids):
            link, p0, d, r = [], [], [], []
            for g in range(m.ngeom):
                n = m.geom(g).name
                if m.geom_bodyid[g] not in c or not n.endswith("_collision") or any(k in n for k in SKIP):
                    continue
                assert m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE, n
                R = np.zeros(9)
                mujoco.mju_quat2Mat(R, m.geom_quat[g])
                h = R.reshape(3, 3)[:, 2] * m.geom_size[g][1]
                link.append(c.index(m.geom_bodyid[g])), p0.append(m.geom_pos[g] - h), d.append(2 * h), r.append(m.geom_size[g][0])
            self.caps.append((torch.tensor(link, device=device), t(p0), t(d), t(r)))
        nl, nr = (len(c[0]) for c in self.caps)
        self.names = (nl, nr)
        self.il = torch.arange(nl, device=device).repeat_interleave(nr)
        self.ir = torch.arange(nr, device=device).repeat(nl)
        self.rsum = self.caps[0][3][self.il] + self.caps[1][3][self.ir]
        self.aa = (self.caps[0][2] ** 2).sum(-1)[self.il]  # squared lengths: rotations keep them
        self.ee = (self.caps[1][2] ** 2).sum(-1)[self.ir]

    def segments(self, q):
        """Start points and directions of the capsules' axes in the pelvis frame: ((..., nl, 3) x 2, (..., nr, 3) x 2)."""
        x = q.index_select(-1, self.q_idx).unflatten(-1, (2, 6))
        s, c = torch.sin(x)[..., None, None], (1 - torch.cos(x))[..., None, None]
        J = self.off_R @ (self.eye + s * self.K + c * self.K2)  # (..., 2, 6, 3, 3)
        P, R = self.off_p[:, 0].expand(*x.shape[:-1], 3), J[..., 0, :, :]
        Ps, Rs = [P], [R]
        for k in range(1, 6):
            P = P + mv3(R, self.off_p[:, k])
            R = mm3(R, J[..., k, :, :])
            Ps.append(P), Rs.append(R)
        P, R = torch.stack(Ps, -2), torch.stack(Rs, -3)  # (..., 2, 6, 3), (..., 2, 6, 3, 3)
        out = []
        for i, (link, p0, d, _) in enumerate(self.caps):
            Ri = R[..., i, :, :, :].index_select(-3, link)
            out += [P[..., i, :, :].index_select(-2, link) + mv3(Ri, p0), mv3(Ri, d)]
        return out

    def gap(self, q):
        """Smallest signed distance [m] between a left-leg and a right-leg collision capsule; (..., J) -> (...)."""
        pl, dl, pr, dr = self.segments(q.float())
        with torch.no_grad():  # the closest pair and its closest points (Ericson, Real-Time Collision Detection 5.1.9)
            r = pl.index_select(-2, self.il) - pr.index_select(-2, self.ir)
            u, v = dl.index_select(-2, self.il), dr.index_select(-2, self.ir)
            a, e = self.aa, self.ee
            b, c, f = (u * v).sum(-1), (u * r).sum(-1), (v * r).sum(-1)
            den = a * e - b * b
            s = torch.where(den > 1e-6 * a * e, ((b * f - c * e) / den.clamp_min(1e-12)).clamp(0.0, 1.0), torch.zeros_like(b))
            t = ((b * s + f) / e).clamp(0.0, 1.0)
            s = ((b * t - c) / a).clamp(0.0, 1.0)
            d = (r + s[..., None] * u - t[..., None] * v).norm(dim=-1) - self.rsum
            k = d.argmin(-1, keepdim=True)
            s, t = s.gather(-1, k), t.gather(-1, k)
            il, ir = (i.index_select(0, k.flatten()).view(*k.shape, 1).expand(*k.shape, 3) for i in (self.il, self.ir))
            rs = self.rsum.index_select(0, k.flatten()).view(k.shape)
        # with the closest points held fixed on their links, the gradient of this distance is that of the gap
        w = (pl.gather(-2, il) + s[..., None] * dl.gather(-2, il)) - (pr.gather(-2, ir) + t[..., None] * dr.gather(-2, ir))
        return (((w**2).sum(-1) + 1e-10).sqrt() - rs).squeeze(-1)

    def cost(self, q):
        return self.scale * ((self.margin - self.gap(q)) / self.margin).clamp(0.0, 3.0)
'''

TRAIN = [('''parser.add_argument("--amp", type=str, default="bf16"''', '''parser.add_argument("--leg_clear", type=float, default=0.0,
                    help="weight of the training cost on legs closer than --leg_margin, in units of the largest tracking reward (0 = off)")
parser.add_argument("--leg_margin", type=float, default=0.05, help="--leg_clear: gap between the legs' collision capsules (m)")
parser.add_argument("--amp", type=str, default="bf16"'''),
         ('''motion.set_ref_contact(FEET)

''', '''motion.set_ref_contact(FEET)
LEG = None
if args.leg_clear > 0:
    from partymimic.legclear import LegGap
    from partymimic.mdp import MAX_STEP_REWARD

    LEG = LegGap(robot, dev, args.leg_margin, args.leg_clear * MAX_STEP_REWARD)
    LEG_DIAG = torch.zeros(3, device=ldev)
    print(f"--leg_clear {args.leg_clear:g}: legs closer than {100 * args.leg_margin:g} cm cost up to "
          f"{3 * LEG.scale:.2f} per step; capsules {LEG.names}; standing gap {100 * float(LEG.gap(Q0.to(dev))):.1f} cm", flush=True)
    with torch.no_grad():
        g = torch.cat([LEG.gap(x) for x in motion.q[torch.randint(0, len(motion.q), (200000,), device=motion.q.device)].split(20000)])
    print(f"--leg_clear: legs in the library closer than 5 / 2 / 0 cm: {100 * float((g < 0.05).float().mean()):.1f} / "
          f"{100 * float((g < 0.02).float().mean()):.1f} / {100 * float((g < 0).float().mean()):.1f} % of the frames", flush=True)

'''),
         ('''reward_term = torch.compile(_reward_term)
''', '''reward_term = torch.compile(_reward_term)
if LEG is not None:  # the compiled part stays as it is; the cost runs eagerly (the updates are captured as CUDA graphs)
    _reward_c = reward_term

    def reward_term(S, f, a, a_prev):
        r, d = _reward_c(S, f, a, a_prev)
        return r - LEG.cost(S[4]), d
'''),
         ('''    r, d = r.view(HZ, B), d.view(HZ, B)
    if GRIP:
        r_g = torch.stack(RG)
''', '''    r, d = r.view(HZ, B), d.view(HZ, B)
    if LEG is not None:  # imagined legs within the margin / through each other at the end of the rollout, and the cost
        with torch.no_grad():
            g_leg = LEG.gap(S[4])
            LEG_DIAG[0].copy_((g_leg < LEG.margin).float().mean())
            LEG_DIAG[1].copy_((g_leg < 0).float().mean())
            LEG_DIAG[2].copy_((((LEG.margin - g_leg) / LEG.margin).clamp(0.0, 3.0) * LEG.scale).mean())
    if GRIP:
        r_g = torch.stack(RG)
'''),
         ('''              + (" | kp_aux rms {:.4f}".format(*KP_DIAG.tolist()) if args.kp_aux > 0 else "")
''', '''              + (" | kp_aux rms {:.4f}".format(*KP_DIAG.tolist()) if args.kp_aux > 0 else "")
              + (" | legs imag <{:.0f}cm {:.3f} <0 {:.3f} cost {:.4f} sim touching {:.4f}".format(
                  100 * LEG.margin, *LEG_DIAG.tolist(), float((LEG.gap(env.state()[4]) < 0.003).float().mean())) if LEG is not None else "")
''')]
MARK = "leg_clear.py v1"


def apply(root):
    src = os.path.join(root, "src", "partymimic"); mark = os.path.join(root, ".leg_clear"); base = os.path.join(root, ".lag_aware")
    if os.path.exists(mark):
        if open(mark).read().strip() == MARK:
            return False
        raise SystemExit(f"!! {root} 打过另一版改动：换一份干净的拷贝")
    if not os.path.exists(base) or "v1" not in open(base).read():
        raise SystemExit(f"!! {root} 还没有打 lag_aware.py v1")
    s = open(os.path.join(src, "train.py"), encoding="utf-8").read()
    for a, b in TRAIN:
        if s.count(a) != 1:
            raise SystemExit(f"!! train.py 和预期的版本不同（{a.strip()[:60]} 出现 {s.count(a)} 次）")
        s = s.replace(a, b)
    for name, x in (("legclear.py", NEW), ("train.py", s)):
        compile(x, name, "exec"); open(os.path.join(src, name), "w", encoding="utf-8").write(x)
    open(mark, "w").write(MARK + "\n"); return True


if __name__ == "__main__":
    print("改好了" if apply(sys.argv[1]) else "已经改过")
