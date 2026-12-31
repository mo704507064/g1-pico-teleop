"""用评分表（robot/card.json）的指标给一份真机记录打分，和同一个策略在仿真里的成绩逐项比：看仿真像不像这台真机。

    python -m g1_live.score logs/2027-01-05_01.npz                     和 robot/sim.json 里的仿真成绩比
    python -m g1_live.score logs/…npz --sim robot/sim.json --name T11
指标和仿真考试一样算，差别只有三处：真机没有身体高度，脚底高度以低的那只脚为准（两脚都离地时不准），仿真成绩里也存了一份这样算的，比的是这一份；两腿相碰没有算；参考里没有水平移动的记录（骨盆平移没录到）改用抬脚来认走路；“停”是跟随中途进了阻尼的次数，有人手动停也会算进去。
差 25% 以上的项会标出来：先用 tools/robot_from_logs.py 更新参数表，再谈训练。动作不同也会有差别，最好拿同样的动作（站、慢走、快走）比。
"""
import argparse
import json
import os

import numpy as np

from pico2g1.gait_marks import foot_marks, kicks
from pico2g1.score_card import rules

from .record import COL

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); XML = os.path.join(ROOT, "assets", "g1_train_collision.xml")


class Body:
    def __init__(self, names):
        import mujoco
        self.mj, self.m = mujoco, mujoco.MjModel.from_xml_path(XML); m = self.m; self.d = mujoco.MjData(m); self.qa = [m.joint(n).qposadr[0] for n in names]; self.f = [m.body(s + "_ankle_roll_link").id for s in ("left", "right")]; self.h = [m.body(s + "_wrist_yaw_link").id for s in ("left", "right")]
        self.g = [[g for g in range(m.ngeom) if m.geom_bodyid[g] == b and m.geom(g).name.endswith("_collision")] for b in self.f]

    def run(self, quat, q):
        """→ 脚底高度 (T, 2)（低的那只为 0）、脚掌倾角 (T, 2, 2) 度、脚踝和手腕在骨盆坐标系里 (T, 4, 3)、两脚左右距离 (T,)"""
        m, d = self.m, self.d; n = len(q); L, A, P, W = np.zeros((n, 2)), np.zeros((n, 2, 2)), np.zeros((n, 4, 3)), np.zeros(n)
        for i in range(n):
            d.qpos[:3] = 0; d.qpos[3:7] = quat[i]; d.qpos[self.qa] = q[i]; self.mj.mj_kinematics(m, d); R = d.xmat[1].reshape(3, 3); P[i] = (d.xpos[self.f + self.h] - d.xpos[1]) @ R; y = np.arctan2(R[1, 0], R[0, 0]); W[i] = (d.xpos[self.f[0]] - d.xpos[self.f[1]]) @ [-np.sin(y), np.cos(y), 0]
            for k in (0, 1):
                M = d.xmat[self.f[k]].reshape(3, 3); A[i, k] = M[2, 0], M[2, 1]; L[i, k] = min(d.geom_xpos[g][2] - abs(d.geom_xmat[g].reshape(3, 3)[2, 2]) * m.geom_size[g][1] - m.geom_size[g][0] for g in self.g[k])
        return L - L.min(1, keepdims=True), np.degrees(np.arcsin(np.clip(A, -1, 1))), P, W


def score(X, mode, ahead, names, effort, say=print):
    B = Body(names); f = mode == "follow"; run = [s for s in np.split(np.arange(len(X)), np.flatnonzero(np.diff(f.astype(int))) + 1) if f[s[0]] and len(s) > 150]; stop = sum(1 for s in run if s[-1] + 1 < len(X) and mode[s[-1] + 1] == "damp"); G = {k: [] for k in ("lift", "land", "kick", "w", "t", "e", "acc", "shake", "full")}; K = np.ones(9) / 9; sec = 0.0
    up = lambda Q: np.stack((2 * (Q[:, 1] * Q[:, 3] - Q[:, 0] * Q[:, 2]), 2 * (Q[:, 2] * Q[:, 3] + Q[:, 0] * Q[:, 1]), 1 - 2 * (Q[:, 1] ** 2 + Q[:, 2] ** 2)), 1)  # noqa: E731
    for s in run:
        D = X[s]; r, q, w = D[:, COL["ref"]], D[:, COL["q"]], D[:, COL["quat"]]; n = len(s); sec += n / 50; h0, _, p0, w0 = B.run(r[:, 3:7], r[:, 7:]); h1, a1, p1, w1 = B.run(w, q); j = np.arange(n); v = np.linalg.norm(r[np.minimum(j + 25, n - 1), :2] - r[np.maximum(j - 25, 0), :2], axis=1); walk = (v > .15) & (r[:, 2] > .68); walk = walk if walk.any() else (np.convolve(h0.max(1) > .01, np.ones(51), "same") > 0) & (r[:, 2] > .68); a, b = foot_marks(h0, h1, a1, walk, j); G["lift"] += a; G["land"] += b; G["kick"] += kicks(h0, h1, j)
        k = np.arange(26, n - ahead); e = np.linalg.norm(p1[k] - p0[k + ahead], axis=-1); G["e"].append(np.stack(((e[:, :2] ** 2).mean(1), (e[:, 2:] ** 2).mean(1)), 1) * 1e6); G["t"].append(np.degrees(np.arccos(np.clip((up(w[k]) * up(r[k + ahead, 3:7])).sum(1), -1, 1))) ** 2); G["w"].append(100 * np.abs(w1 - w0)[walk]); G["acc"].append((np.diff(q[:, :12], 2, axis=0) * 2500) ** 2); x = np.degrees(q - r[:, 7:])[:, :12]; G["shake"].append((x - np.stack([np.convolve(x[:, i], K, "same") for i in range(12)], 1))[8:-8] ** 2); G["full"].append((np.abs(D[:, COL["tau"]])[:, :12] / np.asarray(effort)[:12]).max(1) > .95)
    if not run:
        raise SystemExit("记录里没有 3 秒以上的跟随")
    a, b, c = np.array(G["lift"], float).reshape(-1, 2), np.array(G["land"], float).reshape(-1, 2), G["kick"]; E = np.concatenate(G["e"]).mean(0); cat = lambda k: np.concatenate(G[k]); med = lambda x: float(np.median(x)) if len(x) else None  # noqa: E731
    say(f"跟随 {sec:.0f} 秒，中途进阻尼 {stop} 次；数到 {len(a)} 步、{len(b)} 次落地、{len(c)} 次高抬腿"); w = cat("w")
    return dict(lift=med(a[:, 1]), lift_ref=med(a[:, 0]), low=100 * float((a[:, 1] < 1.5).mean()) if len(a) else None, kick=med(c), rock=med(b[:, 0]), bounce=100 * float(b[:, 1].mean()) if len(b) else None, width=float(w.mean()) if len(w) else None, tilt=float(np.sqrt(cat("t").mean())), wrist=float(np.sqrt(E[1])), ankle=float(np.sqrt(E[0])), acc=float(np.sqrt(cat("acc").mean())), shake=float(np.sqrt(cat("shake").mean())), full=100 * float(cat("full").mean()), stop=stop, sec=sec)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("log"); ap.add_argument("--models", default=os.path.join(ROOT, "g1_live", "models")); ap.add_argument("--sim", default=os.path.join(ROOT, "robot", "sim.json")); ap.add_argument("--name", help="仿真成绩里的策略名，默认第一个"); ap.add_argument("--out"); a = ap.parse_args(argv)
    c = json.load(open(os.path.join(a.models, "policy.json"))); z = np.load(a.log, allow_pickle=False); v = score(z["X"], z["mode"], int(z["ahead"]), c["joints"], c["effort"]); base = None
    if os.path.exists(a.sim):
        S = json.load(open(a.sim, encoding="utf-8")); base = S[a.name or next(iter(S))]
    if v["lift_ref"] is not None:
        print(f"参考每步抬脚 {v['lift_ref']:.1f} cm" + (f"（仿真考试的动作是 {base['lift_ref']:.1f} cm）" if base and base.get("lift_ref") else ""))
    print(f"{'仿真':>8}{'真机':>8}{'差':>7}" if base else f"{'真机':>8}（没有仿真成绩可比）"); off = []
    for q in rules():
        k = q["key"]
        if k in ("fall", "hit", "extra", "wob") or v.get(k) is None:
            continue
        b = base.get(k) if base else None; g = "" if not b else f"{100 * (v[k] / b - 1):+.0f}%"; n = lambda y: "—" if y is None else f"{y:.1f}" if abs(y) >= 10 else f"{y:.2f}"  # noqa: E731
        far = bool(b) and abs(v[k] / b - 1) > .25; off += [q["名"]] if far else []; print((f"{n(b):>10}{n(v[k]):>10}{g:>8}" if base else f"{n(v[k]):>10}") + f"  {'! ' if far else '  '}{q['名']}")
    if base:
        print("差得多的：" + "、".join(off) if off else "每一项都在 25% 以内：仿真和这份真机记录像")
    if a.out:
        json.dump(v, open(a.out, "w"), ensure_ascii=False, indent=1)
    return v


if __name__ == "__main__":
    main()
