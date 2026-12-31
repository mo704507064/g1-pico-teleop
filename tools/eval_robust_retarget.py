"""对比 GMR 原样和加了一层 RobustRetarget 之后的表现：干净数据上的精度和耗时，以及注入各种坏数据时输出的突变。

    python tools/eval_robust_retarget.py --motion shard_000.h5 --gmr_dir /path/to/GMR/general_motion_retargeting

人体输入是合成的：取数据里的 G1 姿态，把 GMR 的缩放和偏移反算回去，得到“经过 GMR 的目标准备后恰好等于这些连杆位姿”的人体点，
所以干净数据存在精确解（原姿态），可以量误差。再往人体点里注入：噪声、单帧位置尖峰、朝向翻转、丢帧后跳回、整体瞬移。
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools"))
from integration.sim2real.robust_retarget import RobustRetarget, qmul, qrot  # noqa: E402
from test_gmr_pose import resample  # noqa: E402
from verify_fast_retarget import load_clips, load_gmr, pct  # noqa: E402


def human_from_targets(R, tp, tq):
    """RobustRetarget.targets 的逆：给定目标位姿 (T, N, 3)/(T, N, 4)，返回人体点。"""
    conj = R.rot_off * np.array([1, -1, -1, -1.0])
    Qh = qmul(tq, conj)
    S = tp - qrot(tq, R.pos_off)
    S[..., 2] += R.g.ground_offset
    sroot = S[:, R.root:R.root + 1]
    root_h = sroot / R.scale[R.root]
    Ph = (S - sroot) / R.scale + root_h
    Ph[:, R.root] = root_h[:, 0]
    return Ph, Qh


def rand_rot(rng, ang):
    ax = rng.standard_normal(3); ax /= np.linalg.norm(ax)
    return np.concatenate([[np.cos(ang / 2)], np.sin(ang / 2) * ax])


def disturb(kind, Ph, Qh, rng, root):
    """返回 (Ph, Qh, 被干扰的帧的掩码)。"""
    Ph, Qh = Ph.copy(), Qh.copy()
    T, N = Ph.shape[:2]
    bad = np.zeros(T, bool)
    others = [i for i in range(N) if i != root]
    if kind == "clean":
        return Ph, Qh, bad
    if kind == "noise":
        Ph += rng.normal(0, 0.005, Ph.shape)
        for t in range(T):
            for i in range(N):
                Qh[t, i] = qmul(rand_rot(rng, rng.normal(0, np.radians(2.0))), Qh[t, i])
        return Ph, Qh, bad
    if kind == "spike":                       # 每 2 秒左右一次：一个点的位置跳开 0.15–0.5 m，持续 1 帧
        for t in range(120, T - 10, 180):
            t += int(rng.integers(-30, 30)); i = int(rng.choice(others))
            d = rng.standard_normal(3); d *= rng.uniform(0.15, 0.5) / np.linalg.norm(d)
            Ph[t, i] += d; bad[t] = True
    elif kind == "flip":                      # 一个点的朝向翻 90–180 度，持续 1–2 帧
        for t in range(120, T - 10, 180):
            t += int(rng.integers(-30, 30)); i = int(rng.choice(range(N))); n = int(rng.integers(1, 3))
            r = rand_rot(rng, rng.uniform(np.pi / 2, np.pi))
            Qh[t:t + n, i] = qmul(r, Qh[t:t + n, i]); bad[t:t + n] = True
    elif kind == "dropout":                   # 所有点冻结 3–10 帧，然后跳回当前姿态
        for t in range(200, T - 20, 450):
            n = int(rng.integers(3, 11))
            Ph[t:t + n] = Ph[t - 1]; Qh[t:t + n] = Qh[t - 1]; bad[t:t + n + 1] = True
    elif kind == "teleport":                  # 整个人水平瞬移 0.3 m，之后保持（重新定位）
        for t in range(300, T - 20, 900):
            d = np.zeros(3); a = rng.uniform(0, 2 * np.pi); d[:2] = 0.3 * np.array([np.cos(a), np.sin(a)])
            Ph[t:] += d; bad[t] = True
    return Ph, Qh, bad


class Arena:
    def __init__(self, gmr_factory, **robust_kw):
        import mujoco
        self.mj = mujoco
        self.g0, self.g1 = gmr_factory(), gmr_factory()
        self.R = RobustRetarget(self.g1, **robust_kw)
        m = self.g0.model
        self.model, self.data = m, mujoco.MjData(m)
        self.bid = np.array([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, t.frame_name) for t in self.R.tasks2])
        self.lo, self.hi = m.jnt_range[1:, 0].copy(), m.jnt_range[1:, 1].copy()

    def make_sequence(self, q, fps, hz, n_src):
        seq = resample(q[:n_src], fps, hz)
        seq[:, 7:] = np.clip(seq[:, 7:], self.lo, self.hi)
        tp, tq = np.zeros((len(seq), len(self.bid), 3)), np.zeros((len(seq), len(self.bid), 4))
        for i, qq in enumerate(seq):
            self.data.qpos[:] = qq; self.mj.mj_kinematics(self.model, self.data)
            tp[i], tq[i] = self.data.xpos[self.bid], self.data.xquat[self.bid]
        Ph, Qh = human_from_targets(self.R, tp, tq)
        return seq, Ph, Qh

    def run(self, seq, Ph, Qh, hz):
        names = self.R.names
        self.g0.configuration.update(seq[0]); self.g1.configuration.update(seq[0]); self.R.reset()
        T = len(seq)
        out0, out1, t0s, t1s = np.zeros((T, seq.shape[1])), np.zeros((T, seq.shape[1])), np.zeros(T), np.zeros(T)
        for i in range(T):
            h0 = {n: (Ph[i, j].copy(), Qh[i, j].copy()) for j, n in enumerate(names)}
            h1 = {n: (Ph[i, j].copy(), Qh[i, j].copy()) for j, n in enumerate(names)}
            a = time.perf_counter(); out0[i] = self.g0.retarget(h0); b = time.perf_counter()
            out1[i] = self.R.retarget(h1, t_ns=int(i * 1e9 / hz)); c = time.perf_counter()
            t0s[i], t1s[i] = (b - a) * 1e3, (c - b) * 1e3
        return out0, out1, t0s, t1s


def summarize(kind, seqs, outs0, outs1, bads, t0s, t1s, stats, printer=print):
    p = printer

    def metrics(outs):
        exc, err_quiet, jit, err_all = [], [], [], []
        for seq, out, bad in zip(seqs, outs, bads):
            dq = np.abs(np.diff(out[:, 7:], axis=0)).max(1); dT = np.abs(np.diff(seq[:, 7:], axis=0)).max(1)
            exc.append(dq - dT)
            near = np.convolve(bad.astype(float), np.ones(31), mode="same") > 0
            e = np.degrees(np.abs(out[:, 7:] - seq[:, 7:]).max(1))
            err_quiet.append(e[~near]); err_all.append(e)
            jit.append(np.diff(out[:, 7:], 2, axis=0).ravel())
        exc, err_quiet, jit, err_all = map(np.concatenate, (exc, err_quiet, jit, err_all))
        return exc, err_quiet, float(np.sqrt(np.mean(jit ** 2))), err_all
    e0, q0, j0, a0 = metrics(outs0); e1, q1, j1, a1 = metrics(outs1)
    n = len(e0)
    p(f"\n===== {kind}: {n} frames, {int(sum(b.sum() for b in bads))} disturbed =====")
    p(f"time per call (ms)                          GMR: mean {t0s.mean():.2f} p99 {np.percentile(t0s, 99):.2f} max {t0s.max():.2f}   |   robust: mean {t1s.mean():.2f} p99 {np.percentile(t1s, 99):.2f} max {t1s.max():.2f}")
    p(f"largest joint step beyond the true motion (rad/frame)   GMR: {e0.max():.3f}   |   robust: {e1.max():.3f}")
    p(f"frames where that excess is >0.1 rad        GMR: {int((e0 > 0.1).sum())}   |   robust: {int((e1 > 0.1).sum())}        (>0.3 rad: GMR {int((e0 > 0.3).sum())}, robust {int((e1 > 0.3).sum())})")
    p(f"worst-joint error away from disturbances (deg)   GMR: {pct(q0, (50, 99))}   |   robust: {pct(q1, (50, 99))}")
    p(f"worst-joint error, all frames (deg)         GMR: mean {a0.mean():.3f} p99 {np.percentile(a0, 99):.2f} max {a0.max():.1f}   |   robust: mean {a1.mean():.3f} p99 {np.percentile(a1, 99):.2f} max {a1.max():.1f}")
    p(f"jitter (RMS second difference, rad/frame^2) GMR: {j0:.5f}   |   robust: {j1:.5f}")
    r0 = max(np.linalg.norm(np.diff(o[:, :3], axis=0), axis=1).max() for o in outs0); r1 = max(np.linalg.norm(np.diff(o[:, :3], axis=0), axis=1).max() for o in outs1)
    rT = max(np.linalg.norm(np.diff(sq[:, :3], axis=0), axis=1).max() for sq in seqs)
    p(f"largest root position step (m/frame)        GMR: {r0:.3f}   |   robust: {r1:.3f}        (clean motion itself: {rT:.3f})")
    p(f"gate: position flags {stats['pos_flags']}, orientation flags {stats['rot_flags']}, frames in transition {stats['slew_frames']}, output clamped on {stats['out_clamped']} frames")
    return dict(exc0=e0, exc1=e1, quiet0=q0, quiet1=q1, t0=t0s, t1=t1s, all0=a0, all1=a1)


def main(argv=None, printer=print):
    ap = argparse.ArgumentParser()
    ap.add_argument("--motion", required=True); ap.add_argument("--gmr_dir", default=None)
    ap.add_argument("--hz", type=float, default=90.0); ap.add_argument("--src_frames", type=int, default=900, help="每段取原始数据的前多少帧")
    ap.add_argument("--clips", type=int, nargs="+", default=[1, 2, 4, 7])
    ap.add_argument("--kinds", nargs="+", default=["clean", "noise", "spike", "flip", "dropout", "teleport"])
    ap.add_argument("--solver", default="gmr", choices=["gmr", "fast"]); ap.add_argument("--fast_iters", type=int, default=2)
    ap.add_argument("--extra_iters", type=int, default=3)
    ap.add_argument("--anchor", type=float, default=0.0, help="把关节往上一帧的解拉的权重（只对 --solver fast 有效）")
    a = ap.parse_args(argv)
    clips = load_clips(a.motion)
    A = Arena(lambda: load_gmr(a.gmr_dir), rate_hz=a.hz, solver=a.solver, fast_iters=a.fast_iters, extra_iters=a.extra_iters, anchor_reg=a.anchor)
    printer(f"robust settings: solver={a.solver}, fast_iters={a.fast_iters}, extra_iters={a.extra_iters}, anchor={a.anchor}")
    base = [A.make_sequence(clips[c][1], clips[c][2], a.hz, a.src_frames) for c in a.clips]
    res = {}
    for kind in a.kinds:
        rng = np.random.default_rng(0)
        for k in A.R.stats:
            A.R.stats[k] = 0
        seqs, o0, o1, bads, t0, t1 = [], [], [], [], [], []
        for seq, Ph, Qh in base:
            Pd, Qd, bad = disturb(kind, Ph, Qh, rng, A.R.root)
            x0, x1, a0, a1 = A.run(seq, Pd, Qd, a.hz)
            if kind == "teleport":                       # 瞬移之后真值的根位置也跟着变，关节不变
                pass
            seqs.append(seq); o0.append(x0); o1.append(x1); bads.append(bad); t0.append(a0); t1.append(a1)
        res[kind] = summarize(kind, seqs, o0, o1, bads, np.concatenate(t0), np.concatenate(t1), dict(A.R.stats), printer)
    return res


if __name__ == "__main__":
    main()
