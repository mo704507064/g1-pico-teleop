#!/usr/bin/env python3
"""T18：跟人的姿势 + 跟人的动态（真人尺度）+ 物理限制。打在打过 whole.py v2 的 PartyMimic 拷贝上（单独一份拷贝）；不给 --human 时和原来逐位相同。

    python3 integration/partymimic/human_scale.py <打过 whole.py v2 的拷贝>

训练目标只有三样，没有手写的走路打分、没有自动调权重、没有保护线：
1. 姿势：原版的跟踪奖励（身体、根、手腕），管“摆成什么样、在哪里”。脚踝不再单独打分。
2. 动态：连续 16 帧（0.32 秒）里腿和腰怎么动，机器人和同一时刻的真人比。去掉平均姿势，按快慢分成 8 档（1.6–12.5 Hz），每一档的差别除以“真人自己在同样激烈的动作里，这一档一般动多大”。
   尺子全部从动作库里算出来：真人站着时踝的快速晃动不到 0.3°，机器人晃 1° 就很显眼；踢腿时真人自己也有 1° 多，就不苛求。抖、落地弹、抬脚不够、跳不起来，都是这一把尺子量出来的。
   --human 是动态占多少，全方案只有这一个数要定。得分沿学出来的动力学模型一直传回策略。
3. 物理限制：摔倒结束、力矩上限（仿真里本来就有）、两腿不能相碰。

为什么不用学出来的裁判（对抗训练）：2026-12-30 离线模拟“边学裁判边改动作”，没见过的 9-12 动作上膝踝 4–12 Hz 的抖（真人 1.07°）：
原来 2.24°；裁判只看像不像真人 2.12°；裁判和同一时刻的真人比 1.74°；这里的办法 1.15°，而且稳定。同一把尺子量已有记录：SONIC 0.37、T16 0.40、T11 0.55–0.73。（/tmp/gm/gan3u.py、gan3.py、scale.py）
原来的跟踪奖励为什么管不住抖：它按米算，宽度 10.5 厘米，踝抖 1° 脚只动几毫米，几乎不扣分。
这一项也计入重开的抽样：跟得最不像的动作（多半是跑和跳）自然会多练。前 1000 步从 0 慢慢加满：先学会不摔。
"""
import os
import sys

MARK = "human_scale.py v1"
NEW = '''"""--human: leg and waist motion against the human's at the same moment, per frequency, in units of how much humans move."""

from __future__ import annotations

import math

import torch

from . import footwork

W, K = 16, 8  # frames of a window (0.32 s); frequencies 1.6 .. 12.5 Hz (above: mostly capture noise)
BINS = 8  # how lively the human's window is: a scale of its own for each eighth of the library
FLOOR = 0.005  # rad (heights: 1.7 mm): the smallest scale


class HumanScale:
    def __init__(self, motion, kin, robot, feet, sole, dev):
        self.m, self.kin, self.feet, self.sole = motion, kin, list(feet), sole
        self.J = torch.tensor([i for i, n in enumerate(robot.joint_names) if any(k in n for k in ("hip", "knee", "ankle", "waist"))],
                              dtype=torch.long, device=dev)
        self.legs = torch.tensor([i for i, j in enumerate(self.J.tolist()) if "waist" not in robot.joint_names[j]], dtype=torch.long, device=dev)
        self.up = (motion.root_R[:, 2, 2] > 0.8).float()  # sole heights only count upright
        # the reference soles' plain height: with the clip's floor taken off (motion.sole_h) a window that joins the reference
        # to the robot at a restart would show a step no foot has made
        z = []
        n, k = torch.meshgrid(torch.arange(W, device=dev).float(), torch.arange(1, K + 1, device=dev).float(), indexing="ij")
        self.C = math.sqrt(2 / W) * torch.cos(math.pi * (n + 0.5) * k / W)  # (W, K): the DCT without the mean pose
        self.D = len(self.J) + 3 + 1 + 2
        with torch.no_grad():
            for f in torch.arange(motion.num_frames, device=dev).split(65536):
                P, Q = kin.pose(motion.root_R[f], motion.q[f], self.feet)
                z.append(footwork.height(P, Q, *sole) + motion.root_p[f][:, 2:3])
            self.ref_sole = torch.cat(z) * self.up.unsqueeze(-1)
            g = torch.Generator(device=dev).manual_seed(0)
            f = torch.randint(motion.num_frames, (200000,), device=dev, generator=g)
            c = torch.cat([self.coef(self.ref_window(y)) for y in f.split(10000)])  # (N, K, D)
            a = self.lively(c)
            self.edges = torch.quantile(a, torch.linspace(0, 1, BINS + 1, device=dev)[1:-1])
            b = self.bin(a)
            self.scale = torch.stack([(c[b == i] ** 2).mean(0).sqrt() for i in range(BINS)]).clamp(min=FLOOR)  # (BINS, K, D)
        assert bool(torch.isfinite(self.scale).all())
        self.stat = torch.zeros(2, device=dev)
        self.hist = None

    # ---- one row per frame, linear in what moves; the mean over a window is dropped later
    def _row(self, q, R, z, sole):
        return torch.cat((q.index_select(-1, self.J), -R[..., 2, :], 3 * z.unsqueeze(-1), 3 * sole), -1)

    def ref(self, f):
        m = self.m
        return self._row(m.q[f], m.root_R[f], m.root_p[f][..., 2], self.ref_sole[f])

    def feats(self, p, R, q, f):
        """(B, D) of robot states; f: their reference frames."""
        P, Q = self.kin.pose(R, q, self.feet)
        h = footwork.height(P, Q, *self.sole) + p[..., 2:3]
        return self._row(q, R, p[..., 2], h * self.up[f].unsqueeze(-1))

    def ref_window(self, f, n: int = W):
        """(B, n, D): the reference's frames f-n+1 .. f (the clip's first frame repeated before its start)."""
        b = torch.arange(n - 1, -1, -1, device=f.device)
        i = torch.maximum(f.unsqueeze(-1) - b, self.m.clip_start[self.m.clip_id[f]].unsqueeze(-1))
        return self.ref(i)

    def coef(self, x):
        """(..., W, D) -> (..., K, D)"""
        return torch.einsum("...td,tk->...kd", x, self.C)

    def lively(self, c):
        """How much the legs move in a window (the slow part: 1.6 and 3.1 Hz)."""
        return (c[..., :2, :].index_select(-1, self.legs) ** 2).mean((-2, -1)).sqrt()

    def bin(self, a):
        return (a.unsqueeze(-1) > self.edges).sum(-1)

    def cost(self, x, ref):
        """x, ref (..., W, D): 0 = moves like the human; 1 = the typical difference is about 1.7 x the human's own motion."""
        h = self.coef(ref)
        u = (self.coef(x) - h) / self.scale[self.bin(self.lively(h))]
        return ((1 + u**2).sqrt() - 1).mean((-2, -1))

    def reward(self, x, ref):
        return torch.exp(-self.cost(x, ref))

    # ---- the motion before a recorded state
    @torch.no_grad()
    def past(self, buffer, s, unflatten):
        """(B, W, D): the recorded states up to and including the start s; before the episode, the reference it was put on."""
        ep = buffer.data["ep_step"][buffer._row(s["age"]), s["env"]].long()
        b = torch.arange(W - 1, -1, -1, device=ep.device).unsqueeze(0)  # frames back
        k = torch.minimum(torch.minimum(b, ep.unsqueeze(-1)), s["age"].unsqueeze(-1))
        rows, env = buffer._row(s["age"].unsqueeze(-1) - k), s["env"].unsqueeze(-1).expand(-1, W)
        S = unflatten(buffer.data["s"][rows, env].flatten(0, 1))
        x = self.feats(S[0], S[1], S[4], buffer.data["f"][rows, env].flatten()).view(len(ep), W, -1)
        return torch.where((k == b).unsqueeze(-1), x, self.ref_window(s["f"]))

    @staticmethod
    def windows(past, x):
        """past (B, W, D) up to S_0, x (H, B, D) of S_1..S_H -> (H, B, W, D)."""
        return torch.cat((past[:, 1:], x.transpose(0, 1)), 1).unfold(1, W, 1).permute(1, 0, 3, 2)

    def ref_windows(self, f0, H: int):
        """(H, B, W, D): the reference's windows of the same steps, from the start frames f0."""
        x = self.ref(f0.unsqueeze(0) + torch.arange(1, H + 1, device=f0.device).unsqueeze(-1))
        return self.windows(self.ref_window(f0), x)

    @torch.no_grad()
    def collect(self, S0, S1, f, fresh):
        """The reward (N,) of the step into S1, inside the captured collection step: the windows roll in self.hist."""
        x = torch.cat((self.ref_window(f)[:, :-1], self.feats(S0[0], S0[1], S0[4], f).unsqueeze(1)), 1)
        h = torch.where(fresh[:, None, None], x, self.hist)
        h = torch.cat((h[:, 1:], self.feats(S1[0], S1[1], S1[4], f + 1).unsqueeze(1)), 1)
        self.hist.copy_(h)
        c = self.cost(h, self.ref_window(f + 1))
        self.stat[0] += c.clamp(max=5.0).mean()
        self.stat[1] += 1
        return torch.exp(-c)

    def line(self):
        s = self.stat.tolist()
        self.stat.zero_()
        return f" | human {s[0] / max(s[1], 1):.3f}"
'''
TRAIN = [
    ('parser.add_argument("--robot_file", type=str', '''parser.add_argument("--human", type=float, default=0.0,
                    help="weight of the motion reward in human units (humanscale.py) next to the tracking reward (at most about 6.3)")
parser.add_argument("--robot_file", type=str'''),
    ("if args.card and not args.foot_lift:\n", '''if args.human > 0:
    from partymimic import footwork

    assert FEET and not args.card and not args.foot_lift and not args.terrain and not args.pipeline and not GRIP, "--human"
    mdp.sole = footwork.sole_points(robot, dev)
    if args.v_clip > 0:  # the critic's limit is the largest return: without this it would cut off this reward's part
        args.v_clip += args.human * 0.02 / (1 - args.gamma)
if args.card and not args.foot_lift:
'''),
    ("CARD = None  # --card, once the simulator exists\n", '''CARD = None  # --card, once the simulator exists
HUMAN = None
if args.human > 0:
    from partymimic.humanscale import HumanScale

    HUMAN = HumanScale(motion, kin, robot, FEET, mdp.sole, dev)
    HUMAN_R = torch.zeros((), device=dev)  # grows to its full weight over the first 1000 iterations: first learn to stay up
    _a = [HUMAN.J.tolist().index(robot.joint_names.index("left_ankle_pitch_joint"))] * 3
    print(f"--human {args.human:g}: up to {0.02 * args.human:.3f} per step, largest return {args.v_clip:g}; the human's left ankle at 8 Hz: "
          f"{57.3 * float(HUMAN.scale[0, 4, _a[0]]):.2f} deg in the calmest eighth of the library, {57.3 * float(HUMAN.scale[-1, 4, _a[0]]):.2f} in the "
          f"liveliest", flush=True)
'''),
    ('''    G = (disc * c_t * r.view(HZ, B)).sum(0) + args.gamma**HZ * alive[-1] * V(X_end)
''', '''    if HUMAN is not None:
        x = HUMAN.feats(S1[0], S1[1], S1[4], (w["f"] + 1).flatten()).view(HZ, B, -1)
        r = r + HUMAN_R * HUMAN.reward(HUMAN.windows(s["past"], x), s["ref_w"]).flatten()
    G = (disc * c_t * r.view(HZ, B)).sum(0) + args.gamma**HZ * alive[-1] * V(X_end)
'''),
    ("def value_grad_targets(Ss, r, d, c_t, v_boot, S_all, f_all, A_flat, Ap_flat):\n", "def value_grad_targets(Ss, r, d, c_t, v_boot, S_all, f_all, A_flat, Ap_flat, hw=None, hr=None):\n"),
    ("    rl, dl = reward_term(S_leaf, f_all[:n], A_flat[:n].detach(), Ap_flat[:n].detach())\n", '''    rl, dl = reward_term(S_leaf, f_all[:n], A_flat[:n].detach(), Ap_flat[:n].detach())
    if hw is not None:  # its direct term at S_k: the window with everything but the last frame fixed
        x = HUMAN.feats(S_leaf[0], S_leaf[1], S_leaf[4], f_all[:n]).unsqueeze(1)
        rl = rl + HUMAN_R * HUMAN.reward(torch.cat((hw[: H - 1].flatten(0, 1)[:, :-1].detach(), x), 1), hr[: H - 1].flatten(0, 1))
'''),
    ("    r, d = r.view(HZ, B), d.view(HZ, B)\n    if LEG is not None:", '''    r, d = r.view(HZ, B), d.view(HZ, B)
    hw = None
    if HUMAN is not None:
        with torch.no_grad():
            s["past"], s["ref_w"] = HUMAN.past(buffer, s, unflatten_state), HUMAN.ref_windows(s["f"], HZ)
        hw = HUMAN.windows(s["past"], HUMAN.feats(S_all[0], S_all[1], S_all[4], f_all).view(HZ, B, -1))
        r = r + HUMAN_R * HUMAN.reward(hw, s["ref_w"])
    if LEG is not None:'''),
    ("        gc_T, gc_m = value_grad_targets(Ss, r, d, c_t, v_boot, S_all, f_all, A_flat, Ap_flat)\n", "        gc_T, gc_m = value_grad_targets(Ss, r, d, c_t, v_boot, S_all, f_all, A_flat, Ap_flat, hw, s.get(\"ref_w\"))\n"),
    ("    out = env.step_tail_masked(out)  # writes f, ep_step, a_prev in place\n", '''    if HUMAN is not None:  # after the buffer took the plain reward: only the reset statistics see it here
        out["r"] = out["r"] + HUMAN_R * HUMAN.collect(S0, S1, out["f"], fresh)
    out = env.step_tail_masked(out)  # writes f, ep_step, a_prev in place
'''),
    ("buffer = ReplayBuffer(args.buffer_steps, args.num_envs, dev, J, layout.dim)\n", '''buffer = ReplayBuffer(args.buffer_steps, args.num_envs, dev, J, layout.dim)
if HUMAN is not None:
    HUMAN.hist = HUMAN.ref_window(env.f)
'''),
    ("    for _ in range(args.wm_batches):\n        l, e8 = wm_update_g()\n", '''    if HUMAN is not None:
        HUMAN_R.fill_(0.02 * args.human * min(1.0, (it + 1) / 1000))
    for _ in range(args.wm_batches):
        l, e8 = wm_update_g()
'''),
    ("        if CARD is not None:\n            ck[\"ctrl\"][\"card\"] = CARD.w.clone()\n", '''        if CARD is not None:
            ck["ctrl"]["card"] = CARD.w.clone()
        if HUMAN is not None:  # the ruler, to measure logs with later
            ck["human"] = {"scale": HUMAN.scale.cpu(), "edges": HUMAN.edges.cpu()}
'''),
    ('              + (CARD.line() if CARD is not None and CARD.ema is not None else "")\n', '''              + (CARD.line() if CARD is not None and CARD.ema is not None else "")
              + (HUMAN.line() if HUMAN is not None else "")
'''),
]


def apply(root):
    src = os.path.join(root, "src", "partymimic"); mark = os.path.join(root, ".human"); base = os.path.join(root, ".whole")
    if os.path.exists(mark):
        if open(mark).read().strip() == MARK:
            return False
        raise SystemExit(f"!! {root} 打过另一版改动：换一份干净的拷贝")
    if not os.path.exists(base) or "v2" not in open(base).read() or os.path.exists(os.path.join(root, ".balance")):
        raise SystemExit(f"!! {root} 要刚好打到 whole.py v2")
    s = open(os.path.join(src, "train.py"), encoding="utf-8").read()
    for a, b in TRAIN:
        if s.count(a) != 1:
            raise SystemExit(f"!! train.py 和预期的版本不同（{a.strip()[:60]} 出现 {s.count(a)} 次）")
        s = s.replace(a, b)
    compile(s, "train.py", "exec"); compile(NEW, "humanscale.py", "exec")
    open(os.path.join(src, "train.py"), "w", encoding="utf-8").write(s); open(os.path.join(src, "humanscale.py"), "w", encoding="utf-8").write(NEW); open(mark, "w").write(MARK + "\n"); return True


if __name__ == "__main__":
    print("改好了" if apply(sys.argv[1]) else "已经改过")
