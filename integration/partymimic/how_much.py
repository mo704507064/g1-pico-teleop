#!/usr/bin/env python3
"""T20：修正 T18 的打分。打在打过 flat_foot.py v1 的 PartyMimic 拷贝上（单独一份拷贝）。

    python3 integration/partymimic/how_much.py <打过 flat_foot.py 的拷贝>

T18 错在哪（2026-12-31 的结果：腿抖 1.40 → 0.78°，抬脚 1.25 → 0.69 cm；动态分量加到 5 的 T18b 抖更少、抬得更低）：它拿机器人减真人，除以真人一般动多大。
时间只要对得不完全准，误差就跟着动作一起变大，所以少动最划算：腿完全不动只扣 0.29，T11、T16 真的跟着动扣 0.62、0.55；人抬脚 17 cm 时机器人完全不抬，扣得比抬了还少。
现在三样分开（每个量、0.32 秒一段）：
  动多大    慢的部分（1.6–4.7 Hz）的大小和人的比例，大了小了一样扣（取对数：做一半和做两倍扣得一样多）
  什么时候  各自除以自己的大小再比形状，所以时间没对准时，少动也不会少扣
  多出来的  快的部分（6–12.5 Hz）只扣比人多的（抖），比人少不扣；占几份由 --human_fast 定
单位不用人定：人最安静的八分之一时间里自己有多大（鞋底、脚的位置、骨盆高至少 1 mm，角度至少 0.1°）。关节、身体、抬脚、脚的位置各占四分之一。
离线模拟（小网络按打分改 T11、T16 的动作，带去不掉的误差；没见过的 9-12，人抬脚时抬多高，改之前 5.1 cm、人 7.4）：T18 的打分 → 2.0–2.6 cm，这里 → 5.2–6.0 cm；
膝踝快抖 0.86° → 0.46–0.49（T18 的打分）、0.50–0.66（快的占 2 份）、0.58–0.92（占 1 份）：抖会比 T18 多一点，这是抬脚的代价。
得分 = 1 − 扣分 / 3：完全不动扣 2.6 左右，落在哪儿推力都一样大（原来的 exp(−扣分) 在差得最多的地方几乎没有推力）。
"""
import os
import sys

MARK = "how_much.py v1"
EDITS = {
    "humanscale.py": [
        ('"""--human: leg and waist motion against the human\'s at the same moment, per frequency, in units of how much humans move."""',
         '"""--human: how much legs, waist, body and feet move compared with the human (a ratio), when, and how much faster shaking there is on top."""'),
        ("FLOOR = 0.005  # rad (heights: 1.7 mm): the smallest scale\n",
         "FLOOR = 0.005  # rad (heights: 1.7 mm): the smallest scale\nSLOW = 3  # the first frequencies (1.6 .. 4.7 Hz) are the motion; above it only what exceeds the human's counts\nWORST = 3.0  # cost at which the reward is 0 (not moving at all while the human walks: about 2.6)\n"),
        ("class HumanScale:\n", "class HumanScale:\n    fast = 1.0  # --human_fast: how much the shaking on top counts\n\n"),
        ("        self.D = len(self.J) + 3 + 1 + 2\n", "        self.D = len(self.J) + 3 + 1 + 2 + 4\n        n = len(self.J)\n        self.parts_of = ((0, n), (n, n + 4), (n + 4, n + 6), (n + 6, n + 10))  # joints, body, sole heights, feet's place\n"),
        ("        z = []\n", "        z, xy = [], []\n"),
        ("                z.append(footwork.height(P, Q, *sole) + motion.root_p[f][:, 2:3])\n",
         "                z.append(footwork.height(P, Q, *sole) + motion.root_p[f][:, 2:3])\n                xy.append(P[..., :2].flatten(-2))\n"),
        ("            self.ref_sole = torch.cat(z) * self.up.unsqueeze(-1)\n", "            self.ref_sole = torch.cat(z) * self.up.unsqueeze(-1)\n            self.ref_xy = torch.cat(xy)  # the feet's place from the pelvis\n"),
        ("            self.scale = torch.stack(", '''            q = c[b == 0]  # the human's own size in the calmest eighth: the unit below which nothing counts
            low = torch.full((self.D,), 0.0017, device=dev)
            low[n + 3 :] = 0.003  # heights and places are carried times 3: 1 mm
            self.unit = torch.stack([torch.maximum((q[:, i:j] ** 2).mean((0, 1)).sqrt(), low) for i, j in ((0, SLOW), (SLOW, K))])  # (2, D)
            self.scale = torch.stack('''),
        ("        self.stat = torch.zeros(2, device=dev)\n", "        self.stat = torch.zeros(5, device=dev)\n"),
        ('''    def _row(self, q, R, z, sole):
        return torch.cat((q.index_select(-1, self.J), -R[..., 2, :], 3 * z.unsqueeze(-1), 3 * sole), -1)
''', '''    def _row(self, q, R, z, sole, xy):
        return torch.cat((q.index_select(-1, self.J), -R[..., 2, :], 3 * z.unsqueeze(-1), 3 * sole, 3 * xy), -1)
'''),
        ("m.root_p[f][..., 2], self.ref_sole[f])\n", "m.root_p[f][..., 2], self.ref_sole[f], self.ref_xy[f])\n"),
        ("        return self._row(q, R, p[..., 2], h * self.up[f].unsqueeze(-1))\n", "        return self._row(q, R, p[..., 2], h * self.up[f].unsqueeze(-1), P[..., :2].flatten(-2))\n"),
        ('''    def cost(self, x, ref):
        """x, ref (..., W, D): 0 = moves like the human; 1 = the typical difference is about 1.7 x the human's own motion."""
        h = self.coef(ref)
        u = (self.coef(x) - h) / self.scale[self.bin(self.lively(h))]
        return ((1 + u**2).sqrt() - 1).mean((-2, -1))

    def reward(self, x, ref):
        return torch.exp(-self.cost(x, ref))
''', '''    def parts(self, x, ref):
        """x, ref (..., W, D) -> how much, when, too fast: 0 = moves like the human; about 2.6 in all = does not move while he walks."""
        y, h = self.coef(x), self.coef(ref)
        size = lambda c: ((c**2).mean(-2) + 1e-12).sqrt()  # noqa: E731
        soft = lambda v: (v**2 + 0.01).sqrt() - 0.1  # noqa: E731
        mean = lambda e: sum(e[..., i:j].mean(-1) for i, j in self.parts_of) / len(self.parts_of)  # noqa: E731
        ys, hs = y[..., :SLOW, :], h[..., :SLOW, :]
        a, b = size(ys) + self.unit[0], size(hs) + self.unit[0]
        much = soft(torch.log(a / b))
        when = ((ys / a.unsqueeze(-2) - hs / b.unsqueeze(-2)) ** 2).mean(-2) / 2  # each by its own size: moving less does not help
        fast = soft(torch.log((size(y[..., SLOW:, :]) + self.unit[1]) / (size(h[..., SLOW:, :]) + self.unit[1])).clamp(min=0.0))
        return mean(much), mean(when), mean(fast)

    def cost(self, x, ref):
        return self.total(self.parts(x, ref))

    def total(self, p):
        return p[0] + p[1] + self.fast * p[2]

    @staticmethod
    def score(c):
        return 1 - c.clamp(max=1.5 * WORST) / WORST

    def reward(self, x, ref):
        return self.score(self.cost(x, ref))
'''),
        ('''        c = self.cost(h, self.ref_window(f + 1, goal=True))
        self.stat[0] += c.clamp(max=5.0).mean()
        self.stat[1] += 1
        return torch.exp(-c)
''', '''        p = self.parts(h, self.ref_window(f + 1, goal=True))
        c = self.total(p)
        self.stat[0] += c.clamp(max=5.0).mean()
        self.stat[1] += 1
        for i, v in enumerate(p):
            self.stat[2 + i] += v.clamp(max=5.0).mean()
        return self.score(c)
'''),
        ('''        return f" | human {s[0] / max(s[1], 1):.3f}"''', '''        n = max(s[1], 1)
        return f" | human {s[0] / n:.3f} (much {s[2] / n:.3f} when {s[3] / n:.3f} fast {s[4] / n:.3f})"'''),
    ],
    "train.py": [
        ('parser.add_argument("--flat_land", type=int', '''parser.add_argument("--human_fast", type=float, default=1.0,
                    help="--human: weight of the 6-12.5 Hz motion beyond the human's (shaking) against how much and when")
parser.add_argument("--flat_land", type=int'''),
        ("    HUMAN = HumanScale(motion, kin, robot, FEET, mdp.sole, dev)\n", "    HUMAN = HumanScale(motion, kin, robot, FEET, mdp.sole, dev)\n    HUMAN.fast = args.human_fast\n"),
        ('ck["human"] = {"scale": HUMAN.scale.cpu(), "edges": HUMAN.edges.cpu()}', 'ck["human"] = {"scale": HUMAN.scale.cpu(), "edges": HUMAN.edges.cpu(), "unit": HUMAN.unit.cpu()}'),
        ('''the human's left ankle at 8 Hz: "
          f"{57.3 * float(HUMAN.scale[0, 4, _a[0]]):.2f} deg in the calmest eighth of the library, {57.3 * float(HUMAN.scale[-1, 4, _a[0]]):.2f} in the "
          f"liveliest", flush=True)''', '''units (the human at his calmest): "
          f"ankle {57.3 * float(HUMAN.unit[0, _a[0]]):.2f} deg slow, {57.3 * float(HUMAN.unit[1, _a[0]]):.2f} fast; sole {1000 / 3 * float(HUMAN.unit[0, len(HUMAN.J) + 4]):.1f} mm slow, "
          f"{1000 / 3 * float(HUMAN.unit[1, len(HUMAN.J) + 4]):.1f} fast", flush=True)'''),
    ],
}


def apply(root):
    src = os.path.join(root, "src", "partymimic"); mark = os.path.join(root, ".much"); base = os.path.join(root, ".flat")
    if os.path.exists(mark):
        if open(mark).read().strip() == MARK:
            return False
        raise SystemExit(f"!! {root} 打过另一版改动：换一份干净的拷贝")
    if not os.path.exists(base) or "flat_foot.py v1" not in open(base).read():
        raise SystemExit(f"!! {root} 要先打 flat_foot.py v1")
    out = {}
    for name, edits in EDITS.items():
        s = open(os.path.join(src, name), encoding="utf-8").read()
        for a, b in edits:
            if s.count(a) != 1:
                raise SystemExit(f"!! {name} 和预期的版本不同（{a.strip()[:60]} 出现 {s.count(a)} 次）")
            s = s.replace(a, b)
        compile(s, name, "exec"); out[name] = s
    for name, s in out.items():
        open(os.path.join(src, name), "w", encoding="utf-8").write(s)
    open(mark, "w").write(MARK + "\n"); return True


if __name__ == "__main__":
    print("改好了" if apply(sys.argv[1]) else "已经改过")
