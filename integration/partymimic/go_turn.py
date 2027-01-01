#!/usr/bin/env python3
"""T22：T20 的打分再加一组“走了多远、朝哪转”。打在打过 how_much.py v1 的 PartyMimic 拷贝上（单独一份拷贝）。

    python3 integration/partymimic/go_turn.py <打过 how_much.py 的拷贝>
    --human_go 1    多一组：骨盆往前走、往旁边走、朝向，和人同一段 0.32 秒比；0 = 和 T20 完全一样

为什么（2026-12-31，用参考里脚不滑的真跑真走量 T16）：直着走、跑朝向只差 1–2°，转身时差 5–9°；走出的路是人的 84–89%。T20 的打分有关节、身体倾斜和高度、抬脚、脚的位置，唯独没有这两样；
原版跟踪奖励里朝向的宽度是 23°，差 9° 只扣这一项的一成多。规则和其他几组一样：动多大、什么时候动、比人多出来的抖。
往前、往旁边按人在这 0.32 秒中间那一刻的朝向分；只看这段时间里走了多少、转了多少，所以早先攒下的位置偏差不算。
"""
import os
import sys

MARK = "go_turn.py v1"
EDITS = {
    "humanscale.py": [
        ("    fast = 1.0  # --human_fast: how much the shaking on top counts\n", "    fast = 1.0  # --human_fast: how much the shaking on top counts\n    go = False  # --human_go: one more group, where the pelvis goes and turns\n"),
        ("    def __init__(self, motion, kin, robot, feet, sole, dev):\n", "    def __init__(self, motion, kin, robot, feet, sole, dev, go=False):\n        self.go = go\n"),
        ("(n + 4, n + 6), (n + 6, n + 10))  # joints, body, sole heights, feet's place\n",
         "(n + 4, n + 6), (n + 6, n + 10))  # joints, body, sole heights, feet's place\n        if go:\n            self.D += 4  # x, y, cos and sin of the heading; compared as forward, sideways, heading (local)\n            self.parts_of += ((n + 10, n + 13),)\n"),
        ("            c = torch.cat([self.coef(self.ref_window(y)) for y in f.split(10000)])  # (N, K, D)\n",
         "            c = torch.cat([self.coef(self.local(r, r)) for r in map(self.ref_window, f.split(10000))])  # (N, K, D)\n"),
        ("            low = torch.full((self.D,), 0.0017, device=dev)\n            low[n + 3 :] = 0.003  # heights and places are carried times 3: 1 mm\n",
         "            low = torch.full((c.shape[-1],), 0.0017, device=dev)\n            low[n + 3 : n + 12] = 0.003  # heights and places are carried times 3: 1 mm\n"),
        ('''    def _row(self, q, R, z, sole, xy):
        return torch.cat((q.index_select(-1, self.J), -R[..., 2, :], 3 * z.unsqueeze(-1), 3 * sole, 3 * xy), -1)
''', '''    def _row(self, q, R, p, sole, xy):
        x = (q.index_select(-1, self.J), -R[..., 2, :], 3 * p[..., 2:3], 3 * sole, 3 * xy)
        if self.go:
            h = R[..., :2, 0]
            x += (3 * p[..., :2], h / ((h**2).sum(-1, keepdim=True) + 1e-8).sqrt())
        return torch.cat(x, -1)

    def local(self, x, ref):
        """(..., W, D) with world x, y and heading at the end -> forward, sideways and heading, all from the reference's heading in
        the middle of the window; the rest as it is."""
        if not self.go:
            return x
        c, s = ref[..., W // 2, -2].unsqueeze(-1), ref[..., W // 2, -1].unsqueeze(-1)
        o = ref[..., W // 2, -4:-2].unsqueeze(-2)
        d = x[..., -4:-2] - o
        yaw = torch.atan2(x[..., -1] * c - x[..., -2] * s, x[..., -2] * c + x[..., -1] * s + 1e-9)
        return torch.cat((x[..., :-4], torch.stack((d[..., 0] * c + d[..., 1] * s, d[..., 1] * c - d[..., 0] * s, yaw), -1)), -1)
'''),
        ("        return self._row(q, m.root_R[f], m.root_p[f][..., 2], self.ref_sole[f], self.ref_xy[f])\n", "        return self._row(q, m.root_R[f], m.root_p[f], self.ref_sole[f], self.ref_xy[f])\n"),
        ("        return self._row(q, R, p[..., 2], h * self.up[f].unsqueeze(-1), P[..., :2].flatten(-2))\n", "        return self._row(q, R, p, h * self.up[f].unsqueeze(-1), P[..., :2].flatten(-2))\n"),
        ("        y, h = self.coef(x), self.coef(ref)\n        size = lambda", "        y, h = self.coef(self.local(x, ref)), self.coef(self.local(ref, ref))\n        size = lambda"),
    ],
    "train.py": [
        ('parser.add_argument("--human_fast", type=float', '''parser.add_argument("--human_go", type=int, default=0, choices=(0, 1),
                    help="--human: 1 = one more group: how far the pelvis goes (forward, sideways) and turns")
parser.add_argument("--human_fast", type=float'''),
        ("    HUMAN = HumanScale(motion, kin, robot, FEET, mdp.sole, dev)\n", "    HUMAN = HumanScale(motion, kin, robot, FEET, mdp.sole, dev, go=bool(args.human_go))\n"),
    ],
}


def apply(root):
    src = os.path.join(root, "src", "partymimic"); mark = os.path.join(root, ".go"); base = os.path.join(root, ".much")
    if os.path.exists(mark):
        if open(mark).read().strip() == MARK:
            return False
        raise SystemExit(f"!! {root} 打过另一版改动：换一份干净的拷贝")
    if not os.path.exists(base) or "how_much.py v1" not in open(base).read():
        raise SystemExit(f"!! {root} 要先打 how_much.py v1")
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
