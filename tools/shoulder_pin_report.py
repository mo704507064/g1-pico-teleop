#!/usr/bin/env python3
"""统计 roto 标签里“肩关节顶在限位上”的时刻，并核对那是不是解错了：同一时刻有没有不顶限位、又和真人手臂方向一致的姿势。只读，不改任何文件。

    python3 tools/shoulder_pin_report.py --pairs ~/roto_pairs_v3/bones ~/roto_pairs_v3/roto_lafan1 ~/roto_pairs_v2/roto_100style ~/roto_pairs_v3/small --mjcf ~/roto_T800pro/assets/unitree_g1/g1_retarget.xml
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import pico2g1.rotonet as RN
import pico2g1.train_rotonet as TR

SIDES = (("left", "l"), ("right", "r"))
unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)
deg = lambda a, b: float(np.degrees(np.arccos(np.clip((unit(a) * unit(b)).sum(-1), -1, 1))))


class Arms:
    def __init__(self, mjcf):
        import mujoco
        self.m = m = TR.load_kinematic_model(mjcf); name = lambda t, i: mujoco.mj_id2name(m, t, i)
        self.jn = [name(mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(1, m.njnt)]; bn = [name(mujoco.mjtObj.mjOBJ_BODY, b) for b in range(1, m.nbody)]
        self.js = [np.array([self.jn.index(f"{s}_{k}_joint") for k in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow")]) for s, _ in SIDES]
        self.bs = [[bn.index(f"{s}_{k}_link") for k in ("shoulder_roll", "elbow", "wrist_yaw")] for s, _ in SIDES]
        self.wrist = np.array([j for j, n in enumerate(self.jn) if "wrist" in n]); self.lim = m.jnt_range[1:]

    def pinned(self, q, side, tol=np.radians(1.5)):
        """肩外展顶在“往外抬”的那个限位（±129°）。"""
        lo, hi = self.lim[self.js[side][1]]; r = q[:, 7 + self.js[side][1]]
        return (r > hi - tol) if side == 0 else (r < lo + tol)

    def check(self, q, H, side):
        """一帧：(标签上臂、前臂和真人方向差多少度，最好的解差多少度，最好的解的肩外展角)"""
        from scipy.optimize import least_squares
        js, b, c = self.js[side], self.bs[side], SIDES[side][1]; A = RN.A
        U, F = unit(H[A[f"{c}_elb"]] - H[A[f"{c}_sho"]]), unit(H[A[f"{c}_wri"]] - H[A[f"{c}_elb"]]); q = q.astype(float).copy(); q[7 + self.wrist] = 0; x0 = q[7 + js].copy()

        def limbs(x):
            q[7 + js] = x; B = TR.body_positions(self.m, q[None])[0][b]; return B[1] - B[0], B[2] - B[1]
        f = lambda x: np.concatenate([unit(v) - w for v, w in zip(limbs(x), (U, F))])
        lo, hi = self.lim[js, 0] + 1e-3, self.lim[js, 1] - 1e-3; s = 1 if side == 0 else -1; best = None
        for x in ([x0[0] - np.pi * np.sign(x0[0]), s * (np.pi - abs(x0[1])), x0[2] - np.pi * np.sign(x0[2]), x0[3]], [0, s * .5, 0, .8], [-1.5, s * .5, 0, .8], [-2.5, s * .4, 0, .8], [1., s * .4, 0, .8]):
            g = least_squares(f, np.clip(x, lo, hi), bounds=(lo, hi)); best = g if best is None or g.cost < best.cost else best
            if best.cost < 1e-6:
                break
        l, n = limbs(x0), limbs(best.x)
        return deg(l[0], U), deg(l[1], F), deg(n[0], U), deg(n[1], F), float(np.degrees(abs(best.x[1])))


def report(pairs, arms, checks=400, seed=0, printer=print):
    rng = np.random.default_rng(seed); out = {}
    printer(f"{'数据集':<30}{'片段':>8}{'有顶限位的片段':>12}{'占比 %':>9}{'顶限位的时刻 %':>12}{'低姿态里 %':>11} | 抽查：标签 上臂/前臂差 °（中位） → 最好的解；最好的解不顶限位的占比")
    for g in sorted({p["group"] for p in pairs}):
        ps = [p for p in pairs if p["group"] == g]; n = bad = pin = tot = lp = lt = 0; cand = []; worst = []
        for p in ps:
            q = np.asarray(p["qpos"]); k = [arms.pinned(q, s) for s in (0, 1)]; a = k[0] | k[1]; low = q[:, 2] < 0.55
            n += 1; bad += a.sum() * float(np.median(np.diff(p["t_r"]))) > 0.2; pin += a.sum(); tot += len(a); lp += (a & low).sum(); lt += low.sum()
            if a.any():
                s = 0 if k[0].any() else 1; i = int(rng.choice(np.where(k[s])[0])); t = p["t_r"][i]
                worst.append((int(a.sum()), p["name"]))
                if p["t_h"][0] <= t <= p["t_h"][-1]:
                    cand.append((p, s, i))
        r = np.array([arms.check(np.asarray(p["qpos"][i]), RN.interp_points(p["t_h"], np.asarray(p["P"], float), np.array([p["t_r"][i]]))[0], s) for p, s, i in (cand[j] for j in rng.permutation(len(cand))[:checks])]).reshape(-1, 5)
        line = "没有" if not len(r) else "{:.0f}/{:.0f} → {:.1f}/{:.1f}；{:.0f}%（{} 帧）".format(*np.median(r[:, :4], 0), 100 * np.mean(r[:, 4] < 127), len(r))
        printer(f"{g:<30}{n:>8}{bad:>16}{100 * bad / max(n, 1):>12.2f}{100 * pin / max(tot, 1):>15.2f}{100 * lp / max(lt, 1):>14.2f} | {line}")
        out[g] = dict(clips=n, pinned_clips=int(bad), pinned_share=pin / max(tot, 1), low_share=lp / max(lt, 1), check=r)
        for c, k in sorted(worst, reverse=True)[:3]:
            printer(f"      最多的：{k}  {c} 帧")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", nargs="+", required=True); ap.add_argument("--mjcf", required=True); ap.add_argument("--checks", type=int, default=400); a = ap.parse_args(); ex = os.path.expanduser
    report(TR.load_pairs([ex(d) for d in a.pairs], max_check_mm=35.0, qpos_dtype=np.float32), Arms(ex(a.mjcf)), a.checks)
