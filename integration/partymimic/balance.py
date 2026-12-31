#!/usr/bin/env python3
"""T15：人给意图，机器人自己找平衡。打在打过 whole.py v2 的 PartyMimic 拷贝上（单独一份拷贝，T14 那份不动）；不给 --card 时行为不变。

    python3 integration/partymimic/balance.py <打过 whole.py v2 的拷贝>

为什么：人的落脚点稳住的是人自己。2026-12-29 真机走路 56 秒，25% 的落地 0.25 秒内又抬起来，每分钟多踩 3 步；仿真里落地前身体速度和参考差得越大，脚越容易又抬起来（23% → 50%）。落地后膝盖被压弯约 6°（人只有 2°），100 毫秒才到底，再弹回来：缓冲是被动的。
改的是“脚跟得准”和“落地”怎么算，不是再加一项：
    落脚点   还没落地的脚，目标 = 人的落脚点 + (机器人的速度 − 人的速度) × 0.28 秒（倒立摆，骨盆高 0.75 m），前后最多 10 厘米，向外最多 10 厘米，向里最多 3 厘米。速度一致时就是人的落脚点
             这个修正不传梯度：不许靠改变速度去凑脚的位置。脚在朝向坐标系里算（身体歪一点不再算成脚错了）
    踩下去后 0.4 秒内水平差 5 厘米以内不罚（已经踩住了，挪不动），0.6 秒恢复原来的要求
    平衡     代替“两脚间距”那一项：骨盆的位置 + 速度 × 0.28 秒，相对支撑脚应该和参考一样。踩得偏了但刚好接住身体，这一项是 0；踩得和人一样但身体要倒，这一项会扣
    缓冲     落地后 0.4 秒内：允许往下沉（脚踝相对骨盆的高低只算三成）、允许身体多歪 2°；往上弹得比参考快要扣（并在“落地”那一项）
手的要求一点没放松。
"""
import os
import sys

MARK = "balance.py v1"
HELP = '''

T0 = 0.2765  # sqrt(h / g) for a pelvis height of 0.75 m: 0.2 m/s of speed error moves the foothold that catches it by 5.5 cm


def prepare(motion):
    """motion.landed (frames, 2): 1 from the reference foot's touchdown to 0.4 s after it, 0 from 0.6 s on and in the air."""
    rc, start = motion.ref_contact, motion.clip_start[motion.clip_id].unsqueeze(-1)
    i = torch.arange(len(rc), device=rc.device).unsqueeze(-1)
    prev = torch.cat((rc[:1], rc[:-1]))
    td = (rc > 0.5) & (prev < 0.5) & (i > start)
    last = torch.where(td, i, torch.full_like(i, -1)).cummax(0).values
    s = torch.where(last > start, i - last, torch.full_like(i, 10**6)).float() * CONTROL_DT
    motion.landed = (rc > 0.5) * ((0.6 - s) / 0.2).clamp(0.0, 1.0)
    return motion.landed


def feet_err(mdp, S, f, fp, rfp):
    """Ankle position errors (..., 2, 3) in the heading frames, against the robot's own foothold: a foot that is not down yet
    aims at the human's foothold moved by T0 x (speed error); one that has just landed is free within 5 cm, and the pelvis may
    sink onto it."""
    m = mdp.motion
    p, R, v = S[:3]
    Ht, rHt = yaw_mat(R).transpose(-1, -2), yaw_mat(m.root_R[f]).transpose(-1, -2)
    e = mv3(Ht.unsqueeze(-3), fp - p.unsqueeze(-2)) - mv3(rHt.unsqueeze(-3), rfp - m.root_p[f].unsqueeze(-2))
    land = m.landed[f].unsqueeze(-1)
    with torch.no_grad():
        d = T0 * (mv3(Ht, v) - mv3(rHt, m.root_v[f]))[..., :2]
        d = torch.minimum(torch.maximum(d.unsqueeze(-2), mdp.step_lo), mdp.step_hi) * (1 - m.ref_contact[f]).unsqueeze(-1)
    xy = e[..., :2] - d
    xy = xy * torch.relu(1 - 0.05 * land / (xy**2).sum(-1, keepdim=True).add(1e-10).sqrt())
    return torch.cat((xy, e[..., 2:] * (1 - 0.7 * land)), -1)


def catch_err(mdp, S, f, fp, rfp):
    """Horizontal distance (m) between the robot's and the reference's capture point, each relative to its own support (the
    feet the reference stands on), and whether there is a support."""
    m = mdp.motion
    p, R, v = S[:3]
    w = m.ref_contact[f].unsqueeze(-1)
    n = w.sum(-2)

    def b(p, R, v, x):
        s = (w * x).sum(-2) / n.clamp(min=1.0)
        return mv3(yaw_mat(R).transpose(-1, -2), p + T0 * v - s)[..., :2]

    d = b(p, R, v, fp) - b(m.root_p[f], m.root_R[f], m.root_v[f], rfp)
    return (d**2).sum(-1).add(1e-10).sqrt(), (n[..., 0] > 0.5).float()

'''
SCORE = [('"sway", "width", "hand"', '"sway", "balance", "hand"'),
         ('from .rotations import mv3, yaw_mat\n', 'from .motion import CONTROL_DT\nfrom .rotations import mv3, yaw_mat\n'),
         ('''    return 2 * (1 - torch.exp(-x / 2))

''', '''    return 2 * (1 - torch.exp(-x / 2))
''' + HELP),
         ('''    hit = near * sat(hit)
''', '''    # ... and the pelvis springing back up after a landing faster than the reference's (sinking onto the leg is free)
    land = m.landed[f].amax(-1)
    hit = (near * sat(hit)).mean(-1) + land * sat(torch.relu(S[2][..., 2] - m.root_v[f][..., 2] - 0.08) / 0.2)
'''),
         ('sway = up * sat(torch.relu(ang - 1.0) / 4.0)', 'sway = up * sat(torch.relu(ang - 1.0 - 2.0 * land) / 4.0)'),
         ('''    # width: distance between the feet across the heading, narrower than the reference's
    lat = lambda x, H: ((x[..., 0, :] - x[..., 1, :]) * H[..., :, 1]).sum(-1)  # noqa: E731
    dw = lat(fp, yaw_mat(R)) - lat(rfp, yaw_mat(rR))
    width = up * sat(torch.relu(-dw - 0.01) / 0.03)
''', '''    # balance: the capture point over the support, against the reference's
    ec, sup = catch_err(mdp, S, f, fp, rfp)
    balance = up * sup * sat(torch.relu(ec - 0.03) / 0.06)
'''),
         ('    eh, ef = e(W), e(F)\n', '    eh, ef = e(W), (feet_err(mdp, S, f, fp, rfp) ** 2).sum(-1).add(1e-10).sqrt()\n'),
         ('(down * k).mean(-1), hit.mean(-1), sway, width, hand', '(down * k).mean(-1), hit, sway, balance, hand'),
         ('(down * k).sum(-1), hit.sum(-1), up * ang, up * dw.abs() * 100,', '(down * k).sum(-1), hit, up * ang, up * sup * ec * 100,'),
         ('down.sum(-1), near.sum(-1), up, up, one', 'down.sum(-1), one, up, up * sup, one'),
         ('        mdp.card_dt = dt\n', '''        mdp.card_dt = dt
        prepare(mdp.motion)
        mdp.step_lo = torch.tensor([[-0.10, -0.03], [-0.10, -0.10]], device=dev)  # left, right foot: forward, to the left
        mdp.step_hi = torch.tensor([[0.10, 0.10], [0.10, 0.03]], device=dev)
        print(f"--card with the robot's own footholds: {100 * float((mdp.motion.landed > 0).any(-1).float().mean()):.1f} % of the "
              f"library's frames are within 0.6 s of a landing", flush=True)
''')]
MDP = [('''        if c.w_ankle > 0:
            A = self.ankles
''', '''        if c.w_ankle > 0 and c.card:  # the robot's own footholds (scorecard.feet_err)
            e = scorecard.feet_err(self, S, f, bp.index_select(-2, self.card_feet), mbp.index_select(-2, self.card_feet))
            r_track = r_track + c.w_ankle * torch.exp(-(e**2).sum(-1) / c.ankle_std**2).mean(-1)
        elif c.w_ankle > 0:
            A = self.ankles
''')]


def apply(root):
    src = os.path.join(root, "src", "partymimic"); mark = os.path.join(root, ".balance"); base = os.path.join(root, ".whole")
    if os.path.exists(mark):
        if open(mark).read().strip() == MARK:
            return False
        raise SystemExit(f"!! {root} 打过另一版改动：换一份干净的拷贝")
    if not os.path.exists(base) or "v2" not in open(base).read():
        raise SystemExit(f"!! {root} 还没有打 whole.py v2")
    done = {}
    for f, R in (("scorecard.py", SCORE), ("mdp.py", MDP)):
        s = open(os.path.join(src, f), encoding="utf-8").read()
        for a, b in R:
            if s.count(a) != 1:
                raise SystemExit(f"!! {f} 和预期的版本不同（{a.strip()[:60]} 出现 {s.count(a)} 次）")
            s = s.replace(a, b)
        compile(s, f, "exec"); done[f] = s
    for f, s in done.items():
        open(os.path.join(src, f), "w", encoding="utf-8").write(s)
    open(mark, "w").write(MARK + "\n"); return True


if __name__ == "__main__":
    print("改好了" if apply(sys.argv[1]) else "已经改过")
