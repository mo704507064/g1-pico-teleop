#!/usr/bin/env python3
"""T19：脚掌平着落地。打在打过 human_scale.py v1 的 PartyMimic 拷贝上（单独一份拷贝）；不给 --flat_land 时和 T18 原来逐位相同。

    python3 integration/partymimic/flat_foot.py <打过 human_scale.py 的拷贝>

为什么：人的脚软、脚跟圆，斜着落再滚平；机器人的脚是一整块硬板，斜着落只有一条边撑着。2026-12-31 量的：T11、T16 落地时脚斜多少，和参考那一刻斜多少几乎一样
（相关 0.57–0.90），自己多歪的只有 2–3.5 度：机器人是在照抄，不是做不到。所以改的是“要它学什么”，不是加一条打分。
做法：策略看到的参考不变（还是人的动作），训练里拿来比的目标，脚这一项换成放平的脚：
  · 踩着的时候放平（人自己抬脚跟蹬地时放开），离落地 0.4 秒以外完全是人的，中间取变化最平缓的那条（一个带状方程，不是硬切换）；
    先试过“前 0.2 秒按比例放平”：平是平了，但目标里踝的 4–12 Hz 动作从 0.29° 涨到 0.58°，等于要机器人脚抖，换掉了；现在这样是 0.26°，比人自己还小一点；
  · 只换两个踝关节和脚掌朝向；什么时候着地、抬多高、腿怎么摆，都还是人的；
  · 踮着脚站（脚掌放平后离地 4.5 厘米以上）、跪、爬：不动。训练库 48 段抽样：平着落 21%（只看前后倾）→ 92%；没放平的是跪、爬、摔倒。
实时链路、重定向网络、75 ms 缓冲、机器人上的程序都不变。
直接把参考改掉（策略看到的也是放平的）试过两种，都不好：只转踝，鞋底悬空；整条腿一起解，膝盖多抖两三成（docs/policy_training_plan.md）。
"""
import os
import sys

MARK = "flat_foot.py v1"
NEW = '''"""--flat_land: the feet the policy is compared with land flat; what it is shown (the goal) stays the human's motion."""

from __future__ import annotations

import torch

from . import footwork
from .rotations import mm3

EARLY, FREE, SMOOTH = 2, 20, 6.0  # flat 2 frames before contact; from 0.4 s away the human's; weight of the smoothness in between
SETTLE = 15  # within 0.3 s of contact ...
REACH = 0.045  # ... a flat sole at the human's ankle height must come this close to the ground (m): the leg can make that up


def rx(a):
    c, s, o, i = torch.cos(a), torch.sin(a), torch.zeros_like(a), torch.ones_like(a)
    return torch.stack((i, o, o, o, c, -s, o, s, c), -1).unflatten(-1, (3, 3))


def ry(a):
    c, s, o, i = torch.cos(a), torch.sin(a), torch.zeros_like(a), torch.ones_like(a)
    return torch.stack((c, o, s, o, i, o, -s, o, c), -1).unflatten(-1, (3, 3))


def blend(q, flat, on, a, e, start, length, cells: int = 2_000_000):
    """x (frames, 2, 2) with the least on (x - flat)^2 + b (x - q)^2 + SMOOTH (x'' - b q'')^2: level while the foot bears, the human's
    further than FREE frames from that (b = 1: exactly his), and no faster than it takes in between. One banded system per clip and foot."""
    N = torch.arange(len(q), device=q.device).unsqueeze(-1).expand_as(on)
    far = torch.full_like(N, 10**9)
    before = N - torch.cummax(torch.where(on > 0, N, -far), 0).values
    after = torch.where(on > 0, N, far).flip(0).cummin(0).values.flip(0) - N
    d = torch.minimum(torch.where(before <= N - a.unsqueeze(-1), before, far), torch.where(after <= e.unsqueeze(-1) - N, after, far))
    b = ((d - EARLY).clamp(min=0) / FREE).clamp(max=1.0) ** 2 * (1 - on) + 1e-4 * (1 - on)
    b = torch.where(d >= EARLY + FREE, torch.ones_like(b), b)
    x = q.clone()
    near = torch.zeros(len(start), device=q.device).index_add_(0, torch.searchsorted(start, torch.arange(len(q), device=q.device), right=True) - 1, on.sum(-1))
    size, near = length.tolist(), near.tolist()
    todo = [c for c in sorted(range(len(size)), key=size.__getitem__) if near[c] > 0 and size[c] > 3]
    while todo:
        n = 1
        while n < len(todo) and (n + 1) * size[todo[n]] <= cells:
            n += 1
        c, todo = torch.tensor(todo[:n], device=q.device), todo[n:]
        T = int(length[c].max())
        k = torch.arange(T, device=q.device).unsqueeze(-1)  # (T, clips); past a clip's end: rows of their own
        ok = k < length[c]
        i = (start[c] + torch.minimum(k, length[c] - 1))
        ok2 = ok.unsqueeze(-1).double()
        B, O, Q, L = b[i].double() * ok2, on[i].double() * ok2, q[i].double(), flat[i].double()  # (T, clips, 2[, 2])
        mid = torch.zeros_like(B)
        mid[1:-1] = ok2[2:]  # second differences inside the clip
        g = torch.zeros_like(Q)
        g[1:-1] = Q[2:] - 2 * Q[1:-1] + Q[:-2]
        g = SMOOTH * (mid * B).unsqueeze(-1) * g
        y = O.unsqueeze(-1) * L + B.unsqueeze(-1) * Q - 2 * g
        y[1:] += g[:-1]
        y[:-1] += g[1:]
        s = SMOOTH * mid
        D0 = O + B + (1 - ok2) + 4 * s
        D0[1:] += s[:-1]
        D0[:-1] += s[1:]
        D1, D2 = torch.zeros_like(D0), torch.zeros_like(D0)  # to the row before, two before
        D1[1:] = -2 * (s[1:] + s[:-1])
        D2[2:] = s[1:-1]
        ds, l1, l2, z = [], [], [], []  # L D L^T, forward
        for t in range(T):
            u2 = D2[t] / ds[t - 2] if t > 1 else torch.zeros_like(D0[0])
            u1 = (D1[t] - (u2 * ds[t - 2] * l1[t - 1] if t > 1 else 0)) / ds[t - 1] if t > 0 else torch.zeros_like(D0[0])
            dd = D0[t] - (u1**2 * ds[t - 1] if t > 0 else 0) - (u2**2 * ds[t - 2] if t > 1 else 0)
            zz = y[t] - (u1.unsqueeze(-1) * z[t - 1] if t > 0 else 0) - (u2.unsqueeze(-1) * z[t - 2] if t > 1 else 0)
            ds.append(dd), l1.append(u1), l2.append(u2), z.append(zz)
        for t in range(T - 1, -1, -1):  # back
            z[t] = z[t] / ds[t].unsqueeze(-1) if t > T - 2 else z[t] / ds[t].unsqueeze(-1) - l1[t + 1].unsqueeze(-1) * z[t + 1] - (l2[t + 2].unsqueeze(-1) * z[t + 2] if t < T - 2 else 0)
        z = torch.stack(z).to(q.dtype)
        x[i[ok]] = z[ok]
    return torch.where((d >= EARLY + FREE).unsqueeze(-1), q, x)


@torch.no_grad()
def prepare(m, robot, feet, sole):
    """Sets m.flat_q (frames, 4: left pitch, left roll, right pitch, right roll) and turns the flat target on. Returns a line to print."""
    dev, pts, r = m.root_p.device, *sole
    n = lambda s, k: robot.joint_names.index(f"{s}_ankle_{k}_joint")  # noqa: E731
    J = torch.tensor([n(s, k) for s in ("left", "right") for k in ("pitch", "roll")], device=dev)
    z, low, up = [], [], []
    for f in torch.arange(m.num_frames, device=dev).split(65536):
        P, R = (x[:, feet] for x in m.bodies(f)[:2])
        z.append(P[..., 2]), low.append(footwork.height(P, R, pts, r)), up.append(R[..., 2, :])  # up: the world's z in the foot
    z, low, up = torch.cat(z), torch.cat(low), torch.cat(up)
    N = torch.arange(m.num_frames, device=dev)
    a, e = m.clip_start[m.clip_id], m.clip_end[m.clip_id]
    at = lambda x, k: x[torch.minimum(torch.maximum(N + k, a), e)]  # noqa: E731  # k frames later, within the clip

    def ext(x, k0, k1, op):  # over the frames t+k0 .. t+k1
        y = at(x, k0)
        for k in range(k0 + 1, k1 + 1):
            y = op(y, at(x, k))
        return y

    floor = ext(low.min(-1, keepdim=True).values, -62, 62, torch.minimum)
    sm = sum(w * at(z, k) for w, k in ((0.06, -2), (0.24, -1), (0.4, 0), (0.24, 1), (0.06, 2)))
    vz = (at(sm, 1) - at(sm, -1)) / 0.04
    con = low - floor < 0.015  # the foot bears on the ground
    gap = z - (r - pts[..., 2].min()) - low  # how far a flat sole at this ankle height would be above the lowest point now
    pitch = torch.asin(up[..., 0].clamp(-1, 1))  # > 0: toes up (the foot's x axis points above the horizon)
    ns = N.unsqueeze(-1).expand_as(con)
    first = con & ~(at(con, -1) & (N > a).unsqueeze(-1))
    since = torch.cummax(torch.where(first, ns, torch.zeros_like(ns)), 0).values
    rise = con & (ns >= since + 4) & (vz > 0.06) & (pitch < -0.05) & (ext(z, 0, 5, torch.minimum) >= z - 0.002)
    off = torch.cummax(torch.where(rise, ns, torch.full_like(ns, -1)), 0).values >= since  # the human has begun to push off
    settles = ext(torch.where(con & ~off, gap, torch.full_like(gap, 9.0)), 0, SETTLE, torch.minimum) < REACH
    stand = (m.root_R[:, 2, 2] > 0.8) & (m.root_p[:, 2] - floor[:, 0] > 0.55)
    on = (con & ~off & settles & stand.unsqueeze(-1)).float()
    for _ in range(EARLY):
        on = torch.maximum(on, at(on, 1))
    q = m.q[:, J].view(-1, 2, 2)
    # the two joint angles that lay the sole level on this shank: the world's z in the shank is s = Ry(p) Rx(r) up; Ry(p') Rx(r') (0, 0, 1) = s
    s = (mm3(ry(q[..., 0]), rx(q[..., 1])) @ up.unsqueeze(-1)).squeeze(-1)
    p, roll = torch.atan2(s[..., 0], s[..., 2]), -torch.asin(s[..., 1].clamp(-1, 1))
    lo, hi = m.kin.q_lo[J].view(2, 2), m.kin.q_hi[J].view(2, 2)
    t = torch.maximum(torch.minimum(torch.stack((p, roll), -1), hi), lo)
    t = blend(q, t, on, a, e, m.clip_start, m.clip_len)
    t = torch.where((t - q).abs() > 1e-6, torch.maximum(torch.minimum(t, torch.maximum(hi, q)), torch.minimum(lo, q)), q)
    m.flat_q, m.flat_J, m.flat_feet = t.flatten(1), J, torch.tensor(list(feet), device=dev)
    R2 = mm3(mm3(rx(-q[..., 1]), ry(t[..., 0] - q[..., 0])), rx(t[..., 1]))  # foot now -> foot flat, in the foot's frame
    up2 = (R2.transpose(-1, -2) @ up.unsqueeze(-1)).squeeze(-1)
    tilt = lambda x: 57.3 * torch.acos(x[..., 2].clamp(-1, 1))  # noqa: E731
    land = first & (N > a + 5).unsqueeze(-1) & stand.unsqueeze(-1)
    x, y = tilt(up)[land], tilt(up2)[land]
    pc = lambda b: 100 * float(b.float().mean()) if b.numel() else 0.0  # noqa: E731
    top = lambda x: float(torch.quantile(((at(x, 1) - at(x, 0)).abs().max(-1).values * 50)[:: max(1, len(x) // 1000000)], 0.999))  # noqa: E731
    return (f"--flat_land: {int(land.sum())} landings, tilted by less than 5 deg {pc(x < 5):.0f}% -> {pc(y < 5):.0f}%; the target differs from the human's "
            f"in {pc((t - q).abs().amax((-1, -2)) > 0.0175):.0f}% of the frames; ankle speed, 99.9% below: human {top(m.q[:, J]):.1f}, target {top(m.flat_q):.1f} rad/s")


def joints(m, f, q):
    """The reference joints q = m.q[f] with the flat landing's ankles."""
    return q.index_copy(-1, m.flat_J, m.flat_q[f])


def turn(m, f, R):
    """The reference bodies' rotations R (..., bodies, 3, 3) of the frames f, before any re-anchoring, with the feet of the flat landing."""
    q, t = m.q[f].index_select(-1, m.flat_J).unflatten(-1, (2, 2)), m.flat_q[f].unflatten(-1, (2, 2))
    D = mm3(mm3(rx(-q[..., 1]), ry(t[..., 0] - q[..., 0])), rx(t[..., 1]))
    return R.index_copy(-3, m.flat_feet, mm3(R.index_select(-3, m.flat_feet), D).to(R.dtype))  # to: under autocast a matmul gives half precision
'''
EDITS = {
    "motion.py": [
        ("    terrain_boxes: torch.Tensor | None = None  # --terrain:", "    flat_q: torch.Tensor | None = None  # --flat_land: flatfoot.prepare\n\n    terrain_boxes: torch.Tensor | None = None  # --terrain:"),
    ],
    "mdp.py": [
        ("from . import footwork, grip, scorecard, terrain\n", "from . import flatfoot, footwork, grip, scorecard, terrain\n"),
        ("        mbp, mbR, mbv, mbw = m.bodies(f)\n        ref_bp = anchor", "        mbp, mbR, mbv, mbw = m.bodies(f)\n        if m.flat_q is not None:\n            mbR = flatfoot.turn(m, f, mbR)\n        ref_bp = anchor"),
    ],
    "humanscale.py": [
        ("from . import footwork\n", "from . import flatfoot, footwork\n"),
        ('''    def ref(self, f):
        m = self.m
        return self._row(m.q[f], ''', '''    def ref(self, f, goal: bool = False):
        """goal: what the robot is compared with (--flat_land: flat landings), not the motion a restarted robot comes from."""
        m = self.m
        q = m.q[f]
        if goal and m.flat_q is not None:
            q = flatfoot.joints(m, f, q)
        return self._row(q, '''),
        ("    def ref_window(self, f, n: int = W):\n", "    def ref_window(self, f, n: int = W, goal: bool = False):\n"),
        ("        return self.ref(i)\n", "        return self.ref(i, goal)\n"),
        ("        x = self.ref(f0.unsqueeze(0) + torch.arange(1, H + 1, device=f0.device).unsqueeze(-1))\n        return self.windows(self.ref_window(f0), x)\n",
         "        x = self.ref(f0.unsqueeze(0) + torch.arange(1, H + 1, device=f0.device).unsqueeze(-1), True)\n        return self.windows(self.ref_window(f0, goal=True), x)\n"),
        ("        c = self.cost(h, self.ref_window(f + 1))\n", "        c = self.cost(h, self.ref_window(f + 1, goal=True))\n"),
    ],
    "train.py": [
        ('parser.add_argument("--robot_file", type=str', '''parser.add_argument("--flat_land", type=int, default=0,
                    help="1: the feet the policy is compared with land flat (flatfoot.py); the goal it is shown stays the human's motion")
parser.add_argument("--robot_file", type=str'''),
        ("    HUMAN_R = torch.zeros((), device=dev)  # grows to its full weight", '''    if args.flat_land:  # after the ruler is measured on the human's own motion
        from partymimic import flatfoot

        print(flatfoot.prepare(motion, robot, FEET, mdp.sole), flush=True)
    HUMAN_R = torch.zeros((), device=dev)  # grows to its full weight'''),
        ("if args.human > 0:\n    from partymimic import footwork\n", 'assert not args.flat_land or args.human > 0, "--flat_land needs --human"\nif args.human > 0:\n    from partymimic import footwork\n'),
    ],
}


def apply(root):
    src = os.path.join(root, "src", "partymimic"); mark = os.path.join(root, ".flat"); base = os.path.join(root, ".human")
    if os.path.exists(mark):
        if open(mark).read().strip() == MARK:
            return False
        raise SystemExit(f"!! {root} 打过另一版改动：换一份干净的拷贝")
    if not os.path.exists(base) or "human_scale.py v1" not in open(base).read():
        raise SystemExit(f"!! {root} 要先打 human_scale.py v1")
    out = {"flatfoot.py": NEW}
    for name, edits in EDITS.items():
        s = open(os.path.join(src, name), encoding="utf-8").read()
        for a, b in edits:
            if s.count(a) != 1:
                raise SystemExit(f"!! {name} 和预期的版本不同（{a.strip()[:60]} 出现 {s.count(a)} 次）")
            s = s.replace(a, b)
        out[name] = s
    for name, s in out.items():
        compile(s, name, "exec")
    for name, s in out.items():
        open(os.path.join(src, name), "w", encoding="utf-8").write(s)
    open(mark, "w").write(MARK + "\n"); return True


if __name__ == "__main__":
    print("改好了" if apply(sys.argv[1]) else "已经改过")
