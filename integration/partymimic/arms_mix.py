#!/usr/bin/env python3
"""给动作库补“腿在走、手臂做别的”的片段，主要是双手举过肩膀走路。

    python integration/partymimic/arms_mix.py --lib <lib_t4> --out <lib_t9> [--up 700] [--mix 300]

为什么：2026-12-27 的真人测试里有一段举着双手快走，T7 在仿真里电机滞后 20 ms 时 36 次摔 20 次；只把手臂放下、腿不动，24 次一次没摔。
做法：腿、腰、身体位置原样取自库里走路的片段；手臂 14 个关节换成库里另一段的手臂。都是真实动作，不是编出来的姿势，手臂相对躯干的样子不变。
    up    手臂取自双手都高过肩膀的片段，八成配走路，两成配站着、挪步
    mix   手臂随机取自任何片段，配走路
换手臂的时候用 0.5–1 秒平滑过渡。手臂碰到头、躯干或另一只手的不要。原来的片段一段不动，用链接放进新库。
考试用的片段（留出的、12-18 录制、12-27 举手快走）都不在库里，也不会被用到。
"""
import argparse
import glob
import json
import os
import time

import numpy as np

XML = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "assets", "g1_train_collision.xml")
SIDE = ("left", "right"); ARM = slice(15, 29); FPS = 50


class Body:
    def __init__(self):
        import mujoco
        self.mj = mujoco; self.m = mujoco.MjModel.from_xml_path(XML); self.d = mujoco.MjData(self.m); m = self.m; b = lambda n: m.body(n).id
        self.names = [m.joint(i).name for i in range(m.njnt) if m.jnt_type[i] == mujoco.mjtJoint.mjJNT_HINGE]; assert len(self.names) == 29 and all(any(k in n for k in ("shoulder", "elbow", "wrist")) for n in self.names[ARM]), self.names
        self.torso, self.sh, self.ha = b("torso_link"), [b(s + "_shoulder_pitch_link") for s in SIDE], [b(s + "_wrist_yaw_link") for s in SIDE]
        self.arm = np.zeros(m.nbody, bool); self.arm[[i for i in range(m.nbody) if any(k in m.body(i).name for k in ("shoulder", "elbow", "wrist"))]] = True; self.par = m.body_parentid

    def set(self, q):
        self.d.qpos[:] = 0; self.d.qpos[2:4] = (2.0, 1.0); self.d.qpos[7:36] = q

    def hands(self, q):
        """两只手比肩膀高多少（躯干坐标系，米），(T, 2)"""
        o = np.zeros((len(q), 2))
        for t, x in enumerate(q):
            self.set(x); self.mj.mj_kinematics(self.m, self.d); up = self.d.xmat[self.torso].reshape(3, 3)[:, 2]; o[t] = [(self.d.xpos[h] - self.d.xpos[s]) @ up for h, s in zip(self.ha, self.sh)]
        return o

    def hit(self, q):
        """手臂碰到别的部位（隔着一个关节以上）最深多少米"""
        w = 0.0
        for x in q:
            self.set(x); self.mj.mj_kinematics(self.m, self.d); self.mj.mj_collision(self.m, self.d)
            for c in self.d.contact[: self.d.ncon]:
                a, b = self.m.geom_bodyid[c.geom1], self.m.geom_bodyid[c.geom2]
                if (self.arm[a] or self.arm[b]) and a and b and a != b and self.par[a] != b and self.par[b] != a and self.par[self.par[a]] != b and self.par[self.par[b]] != a:
                    w = max(w, -float(c.dist))
        return w


def runs(ok, least, bridge=0):
    """连续为真的区间 [a, b)，中间断开不超过 bridge 的连起来"""
    i = np.flatnonzero(ok)
    return [(int(s[0]), int(s[-1]) + 1) for s in (np.split(i, np.flatnonzero(np.diff(i) > bridge + 1) + 1) if len(i) else []) if s[-1] + 1 - s[0] >= least]


def ease(n):
    s = np.linspace(0, 1, n + 2)[1:-1]; return (10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5)[:, None]


def compose(own, pick, rng):
    """own (T, 14)：腿那段原来的手臂；pick()：给一段要换上去的手臂 (n, 14)。先原样走一会，过渡过去，不够长就再接一段，一半的片段最后再放回来"""
    T = len(own); out = own.copy(); t = int(rng.integers(5, 26)); end = T - int(rng.integers(35, 61)) if rng.random() < .5 and T > 200 else T
    cur = own                                                                        # 此刻放着的那条手臂轨迹（和 out 同一根时间轴）
    while t < end - 30:
        b = int(rng.integers(25, 51)); a = pick(); a = a[: end - t]; n = len(a)
        if n < b + 10:
            break
        w = np.ones((n, 1)); w[:b] = ease(b); tr = np.empty_like(own); tr[:t] = a[0]; tr[t: t + n] = a; tr[t + n:] = a[-1]; out[t: t + n] = (1 - w) * cur[t: t + n] + w * a; out[t + n:] = a[-1]; cur = out.copy(); t = t + n - 51 if t + n < end else end
    if end < T:
        w = np.ones((T - end, 1)); b = min(T - end, 35); w[:b] = ease(b); out[end:] = (1 - w) * out[end - 1] + w * own[end:]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("--lib", required=True); ap.add_argument("--out", required=True); ap.add_argument("--up", type=int, default=700); ap.add_argument("--mix", type=int, default=300); ap.add_argument("--seed", type=int, default=0); a = ap.parse_args()
    if os.path.exists(a.out):
        raise SystemExit(f"{a.out} 已经有了：换个名字或先挪走")
    files = sorted(glob.glob(os.path.join(os.path.abspath(a.lib), "*.npz"))); assert files, f"{a.lib} 是空的"
    body, rng = Body(), np.random.default_rng(a.seed); Q, P, R, name = [], [], [], []; walk, calm, upw, every = [], [], [], []; hours = dict(all=0, walk=0, up=0, both=0); S = 5
    for f in files:
        z = np.load(f); assert abs(float(np.ravel(z["fps"])[0]) - FPS) < 1e-6, f; q, p, r = z["joint_pos"].astype(np.float64), z["body_pos_w"][:, 0].astype(np.float64), z["body_quat_w"][:, 0].astype(np.float64); T = len(q); i = len(Q); Q.append(q); P.append(p); R.append(r); name.append(os.path.basename(f)[:-4])
        h = np.repeat(body.hands(q[::S]).min(1), S)[:T]; k = 25; v = np.zeros(T)
        if T > 2 * k:
            v[k: T - k] = np.linalg.norm(p[2 * k:, :2] - p[: T - 2 * k, :2], axis=1) / (2 * k / FPS); v[:k], v[T - k:] = v[k], v[T - k - 1]
        good = (p[:, 2] > .62) & (1 - 2 * (r[:, 1] ** 2 + r[:, 2] ** 2) > .87); go = good & (v > .3); raised = h > .05
        walk += [(i, s, e, float(v[s:e].mean())) for s, e in runs(go, 150, 25)]; calm += [(i, s, e) for s, e in runs(good & (v <= .3), 150, 10)]; upw += [(i, s, e) for s, e in runs(raised, 60, 5)]; every.append((i, 0, T)) if T >= 100 else None
        for key, x in (("all", np.ones(T, bool)), ("walk", go), ("up", raised), ("both", go & raised)):
            hours[key] += x.sum() / FPS / 3600
    print(f"原来的库 {len(files)} 段 {hours['all']:.1f} 小时：走路 {hours['walk']:.2f} 小时，双手高过肩膀 {hours['up']:.2f} 小时，两样同时 {60 * hours['both']:.1f} 分钟", flush=True); print(f"可用：走路 {len(walk)} 段，站着或挪步 {len(calm)} 段，举手 {len(upw)} 段", flush=True)
    if len(walk) < 20 or len(upw) < 20:
        raise SystemExit("!! 走路或举手的片段太少：先别训，把上面两行发给我")
    speed = np.array([min(max(w[3], .3), 1.5) for w in walk]); long = lambda L: np.array([min(e - s, 300) for _, s, e in L], float)
    pw, pc, pu, pe = speed * long([w[:3] for w in walk]), long(calm) if calm else None, long(upw), long(every); pw, pu, pe = pw / pw.sum(), pu / pu.sum(), pe / pe.sum(); pc = pc / pc.sum() if calm else None

    def arms(L, prob):
        i, s, e = L[rng.choice(len(L), p=prob)]; n = min(e - s, int(rng.integers(100, 301))); s += int(rng.integers(0, e - s - n + 1)); used.append(name[i]); return Q[i][s: s + n, ARM]

    if os.path.exists(a.out + ".part"):                                             # 上次中断留下的：挪开，不删
        os.rename(a.out + ".part", a.out + f".part_old_{int(time.time())}")
    os.makedirs(a.out + ".part"); info, done, drop = [], dict(up=0, mix=0), 0; got = dict(sec=0.0, up=0.0)
    while done["up"] < a.up or done["mix"] < a.mix:
        kind = "up" if done["up"] < a.up else "mix"; stand = kind == "up" and calm and rng.random() < .2; i, s, e = calm[rng.choice(len(calm), p=pc)] if stand else walk[rng.choice(len(walk), p=pw)][:3]
        n = min(e - s, int(rng.integers(200, 501))); s += int(rng.integers(0, e - s - n + 1)); used = []; q = Q[i][s: s + n].copy(); q[:, ARM] = compose(q[:, ARM], (lambda: arms(upw, pu)) if kind == "up" else (lambda: arms(every, pe)), rng); used = list(used)
        fast = np.abs(np.diff(q[:, ARM], axis=0)).max() * FPS; deep = body.hit(q[::4]); h = body.hands(q[::S]).min(1)
        if deep > .01 or fast > 25 or not used or (kind == "up" and (h > .05).mean() < .4):
            drop += 1
            if drop > 20 * (a.up + a.mix) + 200:
                raise SystemExit(f"!! 做了 {sum(done.values())} 段，丢了 {drop} 段：碰撞太多，先别训，把上面几行发给我")
            continue
        o = f"arms_{kind}__{done[kind]:04d}__{name[i]}"[:180]; np.savez(os.path.join(a.out + ".part", o + ".npz"), fps=np.array([float(FPS)]), joint_pos=q.astype(np.float32), body_pos_w=P[i][s: s + n, None].astype(np.float32), body_quat_w=R[i][s: s + n, None].astype(np.float32)); done[kind] += 1; info.append(dict(name=o, legs=name[i], start=s, frames=n, arms=used)); got["sec"] += n / FPS; got["up"] += (h > .05).mean() * n / FPS
    for f in files:
        os.symlink(os.path.realpath(f), os.path.join(a.out + ".part", os.path.basename(f)))
    json.dump(info, open(a.out + ".json", "w"), ensure_ascii=False, indent=0); os.rename(a.out + ".part", a.out)
    print(f"新做 {len(info)} 段 {got['sec'] / 3600:.2f} 小时（其中双手高过肩膀 {got['up'] / 60:.0f} 分钟），因为碰撞、太快等丢掉 {drop} 段；新库 {len(files) + len(info)} 段：{a.out}", flush=True)


if __name__ == "__main__":
    main()
