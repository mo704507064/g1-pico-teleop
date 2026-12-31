#!/usr/bin/env python3
"""给动作库补“两脚靠得很近”的片段：一字步、交叉步、跑步。

    python integration/partymimic/cross_mix.py --lib <lib_t9> --out <lib_t10> [--line 250] [--cross 250] [--near 300] [--run 300] [--jobs 8]

为什么：真人两脚交叉、走一字步时，T9 做得不到位，两腿还会碰（2026-12-29 仿真）；小跑时左脚挂到右小腿而摔（2026-12-28）。
    line   把库里真实的走路改成脚落在一条线附近（左右间距 1–7 cm）
    cross  改成两脚交叉落地（左右间距 −5–0 cm：左脚落在右脚的右边）
    near   库里本来就有的：站着、两脚左右间距不到 4 cm 或两腿不到 3 cm 的片段，重新切出来，等于多练几遍
    run    库里本来就有的跑步（快过 1.6 m/s），同上
line、cross 的改法：找出每只脚每次踩地的时段，整段往里平移同样多，所以脚不打滑；摆腿时往外绕开另一条腿，绕多少由两腿的实际距离决定（≥ 2.5 cm）；身体的左右晃动按步宽缩小；
再逐帧解两条腿的 12 个关节，脚的位置和朝向都要对上。做不到的（够不着、超限位、太快、两腿太近）整段丢掉。上身不动。
原来的片段一段不动，用链接放进新库。考试用的片段（留出的、12-18 录制、12-27 的动作）都不在库里，也不会被用到。
"""
import argparse
import glob
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from arms_mix import FPS, XML, runs  # noqa: E402

LEG = [("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")] * 2; SIDE = ("left", "right"); W = {}


def smooth(x, s):
    if s <= 0 or len(x) < 3:
        return np.array(x, float)
    n = int(4 * s); k = np.exp(-.5 * (np.arange(-n, n + 1) / s) ** 2); k /= k.sum(); x = np.asarray(x, float); y = x.reshape(len(x), -1); p = np.concatenate((np.repeat(y[:1], n, 0), y, np.repeat(y[-1:], n, 0))); return np.stack([np.convolve(p[:, i], k, "valid") for i in range(y.shape[1])], 1).reshape(x.shape)


def yaw_of(r):
    w, x, y, z = r.T; return np.unwrap(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


class Legs:
    def __init__(self):
        import mujoco
        self.mj = mujoco; m = self.m = mujoco.MjModel.from_xml_path(XML); self.d = mujoco.MjData(m); self.foot = [m.body(s + "_ankle_roll_link").id for s in SIDE]
        self.j = [np.array([m.joint(f"{s}_{n}_joint").id for n in LEG[0]]) for s in SIDE]; self.qa = [m.jnt_qposadr[j] for j in self.j]; self.va = [m.jnt_dofadr[j] for j in self.j]; self.lim = [m.jnt_range[j] for j in self.j]
        leg = lambda g, s: (lambda n: n.startswith(s) and any(k in n for k in ("hip", "knee", "ankle")))(m.body(m.geom_bodyid[g]).name) and (m.geom_contype[g] or m.geom_conaffinity[g]); self.G = [[g for g in range(m.ngeom) if leg(g, s)] for s in SIDE]

    def set(self, p, r, q):
        self.d.qpos[:3] = p; self.d.qpos[3:7] = r; self.d.qpos[7:36] = q; self.mj.mj_kinematics(self.m, self.d)

    def feet(self, p, r, q):
        P, R = np.zeros((len(q), 2, 3)), np.zeros((len(q), 2, 3, 3))
        for t in range(len(q)):
            self.set(p[t], r[t], q[t]); P[t] = self.d.xpos[self.foot]; R[t] = self.d.xmat[self.foot].reshape(2, 3, 3)
        return P, R

    def gap(self):
        m, d = self.m, self.d; best = .15
        for a in self.G[0]:
            for b in self.G[1]:
                if np.linalg.norm(d.geom_xpos[a] - d.geom_xpos[b]) - m.geom_rbound[a] - m.geom_rbound[b] < best:
                    best = min(best, self.mj.mj_geomDistance(m, d, a, b, best, None))
        return best

    def gaps(self, p, r, q, idx):
        o = []
        for t in idx:
            self.set(p[t], r[t], q[t]); o.append(self.gap())
        return np.array(o)

    def solve(self, p, r, q, P, R, turn=.08):
        """逐帧把两只脚放到 P、R；返回新的 q 和每帧最大位置误差（米）。从膝盖略弯开始解（从反向伸直开始会卡住）；误差不变小就加大阻尼重来；关节碰到限位就固定住，用其余关节接着解；脚底角度的要求比位置松"""
        out, err = q.copy(), np.zeros(len(q)); jp, jr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv)); d = self.d; dq = np.zeros(12); lo, hi = np.concatenate(self.lim).T

        def res(x):
            self.set(p[t], r[t], x); e = np.zeros((2, 6))
            for i in range(2):
                A = R[t, i] @ d.xmat[self.foot[i]].reshape(3, 3).T; e[i, :3] = P[t, i] - d.xpos[self.foot[i]]; e[i, 3:] = turn * .5 * np.array([A[2, 1] - A[1, 2], A[0, 2] - A[2, 0], A[1, 0] - A[0, 1]])
            return e
        for t in range(len(q)):
            x = out[t]; x[:12] = np.clip(q[t][:12] + dq, lo, hi); x[[3, 9]] = np.maximum(x[[3, 9]], .08); e = res(x); damp = np.full(2, 1e-5); ok = np.zeros(2, bool)
            for _ in range(25):
                self.set(p[t], r[t], x); self.mj.mj_comPos(self.m, d); y = x.copy()
                for i in range(2):
                    if ok[i]:
                        continue
                    k = slice(6 * i, 6 * i + 6); self.mj.mj_jacBody(self.m, d, jp, jr, self.foot[i]); J = np.concatenate((jp[:, self.va[i]], turn * jr[:, self.va[i]])); free = np.ones(6, bool); s = np.zeros(6)
                    for _ in range(4):
                        F = J[:, free]; s[:] = 0; s[free] = np.linalg.solve(F.T @ F + damp[i] * np.eye(F.shape[1]), F.T @ e[i]); stuck = free & (((x[k] >= hi[k] - 1e-9) & (s > 0)) | ((x[k] <= lo[k] + 1e-9) & (s < 0)))
                        if not stuck.any():
                            break
                        free &= ~stuck
                    y[k] = np.clip(x[k] + s, lo[k], hi[k])
                n = res(y)
                for i in range(2):
                    k = slice(6 * i, 6 * i + 6)
                    if ok[i]:
                        continue
                    if (n[i] ** 2).sum() < (e[i] ** 2).sum():
                        ok[i] = np.abs(y[k] - x[k]).max() < 3e-4; x[k] = y[k]; e[i] = n[i]; damp[i] = max(damp[i] * .2, 1e-7)
                    else:
                        damp[i] *= 10; ok[i] = damp[i] > 1
                if ok.all() or np.linalg.norm(e, axis=1).max() < 2e-4:
                    break
            err[t] = np.linalg.norm(e[:, :3], axis=1).max(); dq = x[:12] - q[t][:12]
        return out, err

    def hips(self, p, r, q):
        o = np.zeros((len(q), 2, 3)); b = [self.m.body(s + "_hip_pitch_link").id for s in SIDE]
        for t in range(len(q)):
            self.set(p[t], r[t], q[t]); o[t] = self.d.xpos[b]
        return o


def steps(P):
    """每只脚踩地的时段：离地不到 2.5 cm、水平速度不到 0.4 m/s、至少 0.1 秒"""
    v = np.linalg.norm(np.gradient(smooth(P[:, :, :2], 1), axis=0) * FPS, axis=2); z = P[:, :, 2]; return [runs((z[:, i] < np.percentile(z[:, i], 5) + .025) & (v[:, i] < .4), 5, 2) for i in range(2)]


def lateral(P, yaw):
    d = P[:, 0] - P[:, 1]; return -np.sin(yaw) * d[:, 0] + np.cos(yaw) * d[:, 1], np.cos(yaw) * d[:, 0] + np.sin(yaw) * d[:, 1]


def narrow(B, p, r, q, target, rng):
    """把一段走路的步宽改成 target（米，负的 = 交叉）。返回 (p, q, 说明) 或 None"""
    T = len(q); P, R = B.feet(p, r, q); hip = B.hips(p, r, q); yaw = smooth(yaw_of(r), 12); st = steps(P); lat, fwd = lateral(P, yaw)
    if min(len(s) for s in st) < 3:
        return "步数太少"
    land = np.array([lat[(a + b) // 2] for s in st for a, b in s]); both = np.zeros(T, bool); c = [np.zeros(T, bool), np.zeros(T, bool)]
    for i in range(2):
        for a, b in st[i]:
            c[i][a:b] = True
    both = c[0] & c[1]; w0 = float(np.median(lat[both])) if both.sum() > 10 else float(np.median(land))
    if not .08 < w0 < .32:
        return "原来的步宽不合适"
    if np.mean([far_ > .5 for far_ in [min(1, max(0, (np.abs(fwd[(x + y) // 2 - 0: y]).max() if y > (x + y) // 2 else 0) - .16) / .14) for s_ in st for x, y in s_]]) < .6:
        return "步子太短"
    a = (w0 - target) / 2; t0 = int(rng.integers(0, 40)); ramp = lambda t: float(np.clip((t - t0) / 40, 0, 1)); side = np.stack((-np.sin(yaw), np.cos(yaw), 0 * yaw), 1); sg = (1.0, -1.0); S = np.zeros((T, 2, 3)); swing = []
    # 步子短的地方少收：两只脚一前一后至少要错开一个脚长（约 20 cm），不然脚尖碰脚跟
    far = lambda x, y: float(np.clip((min(np.abs(fwd[max(x - 3, 0): x + 6]).max(), np.abs(fwd[max(y - 6, 0): y + 3]).max()) - .16) / .14, 0, 1))
    for i in range(2):
        k = [(x, y, -sg[i] * a * ramp(x) * far(x, y) * side[(x + y) // 2]) for x, y in st[i]]; S[: k[0][1], i] = k[0][2]; S[k[-1][0]:, i] = k[-1][2]
        for (x, y, v), (x1, y1, v1) in zip(k, k[1:]):
            n = x1 - y; u = np.linspace(0, 1, n + 2)[1:-1][:, None]; S[x:y, i] = v; S[y:x1, i] = v + (v1 - v) * (10 * u ** 3 - 15 * u ** 4 + 6 * u ** 5); swing.append((i, y, x1))
    mid = smooth(p, 25); lt = ((p - mid) * side).sum(1); g = np.array([ramp(t) for t in range(T)]); p2 = p + (g * (np.clip(target / w0, -.3, 1) - 1) * lt)[:, None] * side                          # 步子窄了，身体左右晃动跟着变小
    bump = {k: 0.0 for k in range(len(swing))}; best = None
    for it in range(9):
        P2 = P + S
        for k, (i, x, y) in enumerate(swing):
            if bump[k]:
                u = (np.arange(x, y) - x + 1) / (y - x + 1); P2[x:y, i] += sg[i] * bump[k] * (np.sin(np.pi * u) ** 2)[:, None] * side[x:y]
        h = hip + (p2 - p)[:, None]; reach = np.minimum(np.linalg.norm(P - hip, axis=2), .648); flat = ((h - P2)[:, :, :2] ** 2).sum(2); low = np.clip(h[:, :, 2] - P2[:, :, 2] - np.sqrt(np.maximum(reach ** 2 - flat, .01)), 0, None).max(1)          # 腿快伸直时，脚往里挪就够不着：身体跟着降一点
        low = smooth(np.array([low[max(0, t - 12): t + 13].max() for t in range(T)]), 5); p3 = p2 - np.stack((0 * low, 0 * low, low), 1)
        if low.max() > .07:
            return "身体要降太多"
        q2, e = B.solve(p3, r, q, P2, R)
        d = np.linalg.norm(B.feet(p3, r, q2)[0] - P2, axis=2); hold = np.concatenate([d[c[i], i] for i in range(2)])
        if np.percentile(hold, 98) > .015 or np.percentile(d, 99) > .05:
            return "脚够不着"
        g_ = B.gaps(p3, r, q2, range(0, T, 2)); bad = [k for k, (i, x, y) in enumerate(swing) if y - x > 3 and g_[x // 2: (y + 1) // 2].size and g_[x // 2: (y + 1) // 2].min() < .025]
        if not bad:
            best = q2; p2 = p3; break
        for k in bad:
            bump[k] += .02
    if best is None:
        return "两腿分不开"
    if g_.min() < .012:
        return "两腿太近"
    v = np.abs(np.diff(best[:, :12], axis=0)).max() * FPS
    if v > max(18.0, 1.3 * np.abs(np.diff(q[:, :12], axis=0)).max() * FPS):
        return "太快"
    l2, _ = lateral(P2, yaw); hit = sum(l2[x: x + 4].mean() < max(target, 0) + .025 or l2[y - 4: y].mean() < max(target, 0) + .025 for s_ in st for x, y in s_)
    if hit < 4:
        return "没收窄几步"
    return p2, best, dict(width0=round(w0, 3), want=round(target, 3), width=round(float(np.median(l2[both])) if both.any() else target, 3), hit=int(hit), gap=round(float(g_.min()), 3), bump=round(max(bump.values()), 2), low=round(float(low.max()), 3))


def scan(f):
    """一段原始动作里：走路、跑步、两脚很近的区间"""
    B = W.setdefault("B", Legs()); z = np.load(f); assert abs(float(np.ravel(z["fps"])[0]) - FPS) < 1e-6, f; q, p, r = z["joint_pos"].astype(float), z["body_pos_w"][:, 0].astype(float), z["body_quat_w"][:, 0].astype(float); T = len(q); k = 25; v = np.zeros(T)
    if T > 2 * k:
        v[k: T - k] = np.linalg.norm(p[2 * k:, :2] - p[: T - 2 * k, :2], axis=1) / (2 * k / FPS); v[:k], v[T - k:] = v[k], v[T - k - 1]
    up = (p[:, 2] > .62) & (1 - 2 * (r[:, 1] ** 2 + r[:, 2] ** 2) > .87); s = 2; P, _ = B.feet(p[::s], r[::s], q[::s]); lat, _ = lateral(P, yaw_of(r[::s])); near = np.zeros(len(P), bool); gap = np.full(len(P), .15)
    for t in np.flatnonzero(up[::s] & (np.linalg.norm(P[:, 0] - P[:, 1], axis=1) < .45)):
        B.set(p[t * s], r[t * s], q[t * s]); gap[t] = B.gap()
    ex = lambda x: np.repeat(x, s)[:T]; lat, gap = ex(lat), ex(gap); near = up & ((lat < .04) | (gap < .03))
    return dict(f=f, T=T, walk=[(a, b, float(v[a:b].mean())) for a, b in runs(up & (v > .3) & (v < 1.5), 200, 10)], run=runs(up & (v > 1.6), 60, 15), near=runs(near, 4, 40), sec=dict(all=T / FPS, up=float(up.sum() / FPS), walk=float((up & (v > .3)).sum() / FPS), run=float((up & (v > 1.6)).sum() / FPS), cross=float((up & (lat < 0)).sum() / FPS), line=float((up & (lat >= 0) & (lat < .06)).sum() / FPS), tight=float((up & (gap < .03)).sum() / FPS)))


def make(job):
    kind, f, a, b, target, seed = job; B = W.setdefault("B", Legs()); z = np.load(f); q, p, r = z["joint_pos"][a:b].astype(float), z["body_pos_w"][a:b, 0].astype(float), z["body_quat_w"][a:b, 0].astype(float)
    try:
        o = narrow(B, p, r, q, target, np.random.default_rng(seed))
    except np.linalg.LinAlgError:
        o = "解不出来"
    return job, o if isinstance(o, str) else (o[0].astype(np.float32), r.astype(np.float32), o[1].astype(np.float32), o[2])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("--lib", required=True); ap.add_argument("--out", required=True); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--least", type=int, default=20, help="走路的片段少于这么多就停"); ap.add_argument("--minutes", type=float, default=15, help="一字步、交叉步各最多做多久"); ap.add_argument("--jobs", type=int, default=max(1, min(8, (os.cpu_count() or 2) // 2)))
    for k, n in (("line", 250), ("cross", 250), ("near", 300), ("run", 300)):
        ap.add_argument("--" + k, type=int, default=n)
    a = ap.parse_args()
    if os.path.exists(a.out):
        raise SystemExit(f"{a.out} 已经有了：换个名字或先挪走")
    files = sorted(glob.glob(os.path.join(os.path.abspath(a.lib), "*.npz"))); assert files, f"{a.lib} 是空的"; rng = np.random.default_rng(a.seed); t0 = time.time()
    with mp.get_context("spawn").Pool(a.jobs) as pool:
        S = pool.map(scan, files, chunksize=8); h = {k: sum(s["sec"][k] for s in S) / 60 for k in S[0]["sec"]}
        print(f"原来的库 {len(files)} 段 {h['all'] / 60:.1f} 小时；站着的 {h['up'] / 60:.1f} 小时，其中走路 {h['walk']:.0f} 分钟，跑步（>1.6 m/s）{h['run']:.1f} 分钟，两脚交叉 {h['cross']:.1f} 分钟，一字步（间距 0–6 cm）{h['line']:.1f} 分钟，两腿不到 3 cm {h['tight']:.1f} 分钟（统计用时 {time.time() - t0:.0f} 秒）", flush=True)
        # 只从原始片段里取，不从 T9 合成的举手片段里取
        real = [s for s in S if not os.path.basename(s["f"]).startswith("arms_")]; walk = [(s["f"], x, y, v) for s in real for x, y, v in s["walk"]]; run = [(s["f"], x, y, s["T"]) for s in real for x, y in s["run"]]; near = [(s["f"], x, y, s["T"]) for s in real for x, y in s["near"]]; print(f"可用：走路 {len(walk)} 段，跑步 {len(run)} 段，两脚很近 {len(near)} 段", flush=True)
        if len(walk) < a.least:
            raise SystemExit("!! 走路的片段太少：先别训，把上面两行发给我")
        if os.path.exists(a.out + ".part"):                                         # 上次中断留下的：挪开，不删
            os.rename(a.out + ".part", a.out + f".part_old_{int(time.time())}")
        os.makedirs(a.out + ".part"); info, why, done, sec = [], {}, dict(line=0, cross=0, near=0, run=0), dict(line=0.0, cross=0.0, near=0.0, run=0.0)

        def save(kind, f, p, r, q, **k):
            n = f"{kind}__{done[kind]:04d}__{os.path.basename(f)[:-4]}"[:180]; np.savez(os.path.join(a.out + ".part", n + ".npz"), fps=np.array([float(FPS)]), joint_pos=q.astype(np.float32), body_pos_w=p[:, None].astype(np.float32), body_quat_w=r[:, None].astype(np.float32)); done[kind] += 1; sec[kind] += len(q) / FPS; info.append(dict(name=n, src=os.path.basename(f)[:-4], frames=len(q), **k))
        w = np.array([min(y - x, 400) for _, x, y, _ in walk], float); w /= w.sum()

        def jobs(kind, n):
            for _ in range(n):
                f, x, y, _ = walk[rng.choice(len(walk), p=w)]; n_ = min(y - x, int(rng.integers(200, 401))); x += int(rng.integers(0, y - x - n_ + 1)); yield kind, f, x, x + n_, float(rng.uniform(.01, .07) if kind == "line" else rng.uniform(-.05, .0)), int(rng.integers(1 << 30))
        for kind, want in (("line", a.line), ("cross", a.cross)):
            tried, t1 = 0, time.time()
            while done[kind] < want and tried < 60 * want + 40 and time.time() - t1 < 60 * a.minutes:
                n = max(2 * a.jobs, min(4 * (want - done[kind]), 400)); tried += n
                for (k, f, x, y, tg, _), o in pool.imap(make, list(jobs(kind, n)), chunksize=2):
                    if isinstance(o, str):
                        why[o] = why.get(o, 0) + 1
                    elif done[kind] < want:
                        save(kind, f, o[0], o[1], o[2], start=x, **o[3])
            print(f"  {'一字步' if kind == 'line' else '交叉步'}：做成 {done[kind]} 段（试了 {tried} 段），用时 {time.time() - t0:.0f} 秒", flush=True)
        if done["line"] + done["cross"] < .1 * (a.line + a.cross):                    # 少一些不要紧，几乎没有才停
            raise SystemExit(f"!! 做成的太少，丢掉的原因 {why}：先别训，把上面几行发给我")
    for kind, L, n_ in (("near", near, a.near), ("run", run, a.run)):
        for i in (rng.permutation(np.arange(max(n_, len(L))) % len(L))[:n_] if L else []):       # 片段多就不重复，少就轮着来
            f, x, y, T = L[i]; n = int(rng.integers(150, 351)); c = (x + min(y, x + n)) // 2; s = int(np.clip(c - n // 2 + rng.integers(-40, 41), 0, max(T - n, 0))); z = np.load(f); e = min(s + n, T)
            if e - s >= 60:
                save(kind, f, z["body_pos_w"][s:e, 0], z["body_quat_w"][s:e, 0], z["joint_pos"][s:e], start=s)
    for f in files:
        os.symlink(os.path.realpath(f), os.path.join(a.out + ".part", os.path.basename(f)))
    json.dump(info, open(a.out + ".json", "w"), ensure_ascii=False, indent=0); os.rename(a.out + ".part", a.out)
    print("新做：" + "，".join(f"{n} {done[k]} 段 {sec[k] / 60:.0f} 分钟" for k, n in (("line", "一字步"), ("cross", "交叉步"), ("near", "两脚很近（真实）"), ("run", "跑步（真实）"))) + f"；丢掉的原因 {why}\n新库 {len(files) + len(info)} 段：{a.out}（共用时 {time.time() - t0:.0f} 秒）", flush=True)


if __name__ == "__main__":
    main()
