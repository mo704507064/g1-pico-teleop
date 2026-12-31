"""验证快速求解器（fastik）：和 GMR 自己的求解器在完全相同的目标上逐帧对比。

    python tools/verify_fast_retarget.py --motion data/datasets/pico_record/shard_000.h5 --frames 400
    python tools/verify_fast_retarget.py --motion ~/data/any4hdmi/g1-real-pico --gmr_dir /path/to/GMR/general_motion_retargeting

--motion：G1 的动作数据（Teleopit 的 .h5 分片，或 any4hdmi 数据集目录）。用里面的真实姿态生成“各连杆的目标位姿”，
          再按不同场景加上体型比例和噪声的扰动，喂给两个求解器。
需要装有 GMR（和 mink）。给了 --gmr_dir 时只加载 GMR 的 params.py 和 motion_retarget.py 两个文件。

对比三种解：
  G   GMR 原样：每帧调用一次它自己的求解循环，从它上一帧的解出发（部署时的实际行为）
  F   fastik：每帧迭代到收敛，从它上一帧的解出发
  G*  GMR 的不动点：用 GMR 的二次规划一步步迭代到不再移动（GMR“想去”的地方），只在抽样帧上算
"""
import argparse
import contextlib
import glob
import importlib
import io
import json
import os
import sys
import time
import types
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fastik.retarget import FastRetarget, task_frames  # noqa: E402

SCENARIOS = {
    # 名字: (位置绕骨盆的缩放, 朝向噪声的标准差（度）, 位置噪声的标准差（m）)
    "consistent": (1.00, 0.0, 0.000),     # 目标互相一致，存在精确解（= 原始姿态）
    "shape":      (1.08, 0.0, 0.000),     # 人和机器人比例不同：目标不可能同时满足
    "noisy":      (1.08, 2.0, 0.005),     # 再加上逐帧独立的估计噪声
    "hard":       (1.20, 6.0, 0.020),     # 明显超出正常范围的输入
}


def load_gmr(gmr_dir=None, tgt_robot="unitree_g1", human_height=1.7):
    if gmr_dir:
        pkg = types.ModuleType("gmr_ref"); pkg.__path__ = [str(gmr_dir)]; sys.modules["gmr_ref"] = pkg
        cls = importlib.import_module("gmr_ref.motion_retarget").GeneralMotionRetargeting
    else:
        from general_motion_retargeting import GeneralMotionRetargeting as cls
    with contextlib.redirect_stdout(io.StringIO()):
        return cls(src_human="xrobot", tgt_robot=tgt_robot, actual_human_height=human_height, verbose=False)


def load_clips(path):
    """返回 [(名字, qpos (T, 36), 帧率)]。"""
    path = str(Path(path).expanduser())
    if path.endswith(".h5"):
        import h5py
        with h5py.File(path, "r") as f:
            q = np.concatenate([f["root_pos"][()], f["root_quat_w"][()], f["joint_pos"][()]], 1).astype(np.float64)
            st, ln, fps = f["source_clip_starts"][()], f["source_clip_lengths"][()], f["source_clip_fps"][()]
        return [(f"clip{i}", q[s:s + n], float(r)) for i, (s, n, r) in enumerate(zip(st, ln, fps))]
    man = json.loads((Path(path) / "manifest.json").read_text())
    files = sorted(glob.glob(os.path.join(path, man.get("motions_subdir", "motions"), "**", "*.npz"), recursive=True))
    return [(os.path.basename(f), np.load(f)["qpos"].astype(np.float64), 1.0 / man["timestep"]) for f in files]


def _small_rot(v):
    a = np.linalg.norm(v)
    if a < 1e-12:
        return np.eye(3)
    k = v / a
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


class Bench:
    def __init__(self, gmr_factory):
        import mink
        import mujoco
        self.mink, self.mj = mink, mujoco
        self.g_ref = gmr_factory()          # 走 GMR 原样的求解
        self.g_fast = gmr_factory()         # 外面包 FastRetarget
        self.g_star = gmr_factory()         # 用来算 GMR 的不动点和“再走一步会动多少”
        for g in (self.g_ref, self.g_fast, self.g_star):
            g.update_targets = types.MethodType(self._set_targets, g)        # “人体数据”直接就是目标 (tp, tR)
        self.fast = FastRetarget(self.g_fast)
        f1, f2 = task_frames(self.g_ref.tasks1), task_frames(self.g_ref.tasks2)
        assert [a[0] for a in f1] == [a[0] for a in f2], "两张表的连杆不同，这个脚本需要改"
        self.frames = f2
        m = self.g_ref.model
        self.model, self.data = m, mujoco.MjData(m)
        self.bid = np.array([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n[0]) for n in f2])
        self.lo, self.hi = m.jnt_range[1:, 0].copy(), m.jnt_range[1:, 1].copy()

    def _set_targets(self, g, human, offset_to_ground=False):
        tp, tR = human
        for tasks in (g.tasks1, g.tasks2):
            for t, p, R in zip(tasks, tp, tR):
                t.set_target(self.mink.SE3.from_rotation_and_translation(self.mink.SO3.from_matrix(R), p))

    def targets(self, q, scale, rot_deg, pos_m, rng):
        self.data.qpos[:] = q
        self.mj.mj_kinematics(self.model, self.data)
        tp, tR = self.data.xpos[self.bid].copy(), self.data.xmat[self.bid].reshape(-1, 3, 3).copy()
        if scale != 1.0:
            tp = tp[0] + (tp - tp[0]) * scale
        if pos_m > 0:
            tp = tp + rng.normal(0, pos_m, tp.shape)
        if rot_deg > 0:
            tR = np.stack([_small_rot(rng.normal(0, np.radians(rot_deg), 3)) @ R for R in tR])
        return tp, tR

    def gmr_step_norm(self, q):
        """从 q 出发，GMR 的二次规划（第二阶段的任务）再走一步会移动多少（各自由度中的最大值）。越接近 0 说明 q 越接近 GMR 的不动点。"""
        g = self.g_star
        g.configuration.update(q)
        dt = g.model.opt.timestep
        v = self.mink.solve_ik(g.configuration, g.tasks2, dt, g.solver, g.damping, limits=g.ik_limits)
        return float(np.abs(v * dt).max())

    def gmr_fixed_point(self, q, max_steps=400, tol=1e-7):
        """用 GMR 的二次规划从 q 迭代到不再移动。返回 (q*, 步数)。"""
        g = self.g_star
        g.configuration.update(q)
        dt = g.model.opt.timestep
        for k in range(1, max_steps + 1):
            v = self.mink.solve_ik(g.configuration, g.tasks2, dt, g.solver, g.damping, limits=g.ik_limits)
            g.configuration.integrate_inplace(v, dt)
            if np.abs(v * dt).max() < tol:
                break
        return np.asarray(g.configuration.q, np.float64).copy(), k

    def gmr_error2(self, q):
        g = self.g_star
        g.configuration.update(q)
        return float(g.error2())


def pct(x, qs=(50, 95, 99)):
    x = np.asarray(x, np.float64)
    return "  ".join(f"p{q} {np.percentile(x, q):.3g}" for q in qs) + f"  max {x.max():.3g}"


def run_scenario(B, clips, name, n_frames, n_star, seed=0, printer=print):
    scale, rot_deg, pos_m = SCENARIOS[name]
    rng = np.random.default_rng(seed)
    R = dict(tF=[], tG=[], itF=[], convF=[], errF=[], errG=[], dFG=[], stepF=[], stepG=[], speed=[], dqF=[], dqG=[], dqT=[], accF=[], accG=[], accT=[],
             dstar=[], dGstar=[], eF=[], eG=[], estar=[], nstar=[], limF=[])
    fb0, fast0 = B.fast.n_fallback, B.fast.n_fast
    star_every = max(1, (n_frames * len(clips)) // max(n_star, 1))
    k_global = 0
    for cname, q_all, fps in clips:
        n = min(n_frames, len(q_all))
        s = int(rng.integers(0, len(q_all) - n + 1))
        seq = q_all[s:s + n].copy()
        seq[:, 7:] = np.clip(seq[:, 7:], B.lo, B.hi)
        B.g_ref.configuration.update(seq[0]); B.g_fast.configuration.update(seq[0]); B.fast._have_prev = True
        prevF = prevG = None
        hist = {"F": [], "G": [], "T": []}
        for i in range(n):
            h = B.targets(seq[i], scale, rot_deg, pos_m, rng)
            t0 = time.perf_counter(); qG = B.g_ref.retarget(h); tG = time.perf_counter() - t0
            t0 = time.perf_counter(); qF = B.fast.retarget(h); tF = time.perf_counter() - t0
            info = B.fast.last_info
            R["tF"].append(tF * 1e3); R["tG"].append(tG * 1e3); R["itF"].append(info.iters); R["convF"].append(info.converged); R["limF"].append(info.n_at_limit)
            R["errF"].append(np.degrees(np.abs(qF[7:] - seq[i, 7:]).max())); R["errG"].append(np.degrees(np.abs(qG[7:] - seq[i, 7:]).max()))
            R["dFG"].append(np.degrees(np.abs(qF[7:] - qG[7:]).max()))
            R["speed"].append(np.abs(seq[i, 7:] - seq[i - 1, 7:]).max() * fps if i else 0.0)
            if i:
                R["dqF"].append(np.abs(qF[7:] - prevF[7:]).max()); R["dqG"].append(np.abs(qG[7:] - prevG[7:]).max()); R["dqT"].append(np.abs(seq[i, 7:] - seq[i - 1, 7:]).max())
            prevF, prevG = qF, qG
            for key, qq in (("F", qF), ("G", qG), ("T", seq[i])):
                hist[key].append(qq[7:].copy())
            B.g_star.update_targets(h)
            if k_global % 3 == 0:                                   # 每 3 帧查一次：GMR 的二次规划从这个解再走一步会动多少
                R["stepF"].append(B.gmr_step_norm(qF)); R["stepG"].append(B.gmr_step_norm(qG))
            if k_global % star_every == 0:
                qs, ns = B.gmr_fixed_point(qF)
                R["dstar"].append(np.degrees(np.abs(qF[7:] - qs[7:]).max())); R["dGstar"].append(np.degrees(np.abs(qG[7:] - qs[7:]).max()))
                R["eF"].append(B.gmr_error2(qF)); R["eG"].append(B.gmr_error2(qG)); R["estar"].append(B.gmr_error2(qs)); R["nstar"].append(ns)
            k_global += 1
        for key, dst in (("F", "accF"), ("G", "accG"), ("T", "accT")):
            R[dst].append(np.diff(np.stack(hist[key]), 2, axis=0).ravel())
    R = {k: (np.concatenate(v) if k.startswith("acc") else np.asarray(v)) for k, v in R.items()}
    n_tot = len(R["tF"])
    p = printer
    p(f"\n===== scenario '{name}': scale {scale}, rot noise {rot_deg} deg, pos noise {pos_m * 1000:.0f} mm | {n_tot} frames from {len(clips)} clips =====")
    p(f"time per frame (ms)     F: mean {R['tF'].mean():.2f}  {pct(R['tF'])}")
    p(f"                        G: mean {R['tG'].mean():.2f}  {pct(R['tG'])}")
    p(f"F iterations            mean {R['itF'].mean():.1f}  {pct(R['itF'])}   converged {100 * R['convF'].mean():.2f}%   fell back to GMR: {B.fast.n_fallback - fb0} frames   frames with a joint at its limit: {100 * (R['limF'] > 0).mean():.1f}%")
    if name == "consistent":
        sp = R["speed"]
        for lab, msk in (("slow <1 rad/s", sp < 1), ("mid 1-5 rad/s", (sp >= 1) & (sp < 5)), ("fast >5 rad/s", sp >= 5)):
            if msk.sum():
                p(f"worst-joint error vs truth (deg), {lab:14s} n={int(msk.sum()):5d}   F: {pct(R['errF'][msk])}   |   G: {pct(R['errG'][msk])}")
    p(f"F vs G, worst-joint difference (deg):                {pct(R['dFG'])}")
    p(f"GMR's QP step from the solution (rad), F:            {pct(R['stepF'])}")
    p(f"                                        G:            {pct(R['stepG'])}")
    if len(R["dstar"]):
        p(f"distance to GMR's fixed point G* (deg, {len(R['dstar'])} frames)   F: {pct(R['dstar'])}   |   G: {pct(R['dGstar'])}")
        p(f"GMR's own error norm (error2), mean:   F {R['eF'].mean():.5f}   G {R['eG'].mean():.5f}   G* {R['estar'].mean():.5f}   | QP steps to reach G* from F: mean {R['nstar'].mean():.0f} max {R['nstar'].max()}")
    rms = lambda x: float(np.sqrt(np.mean(x ** 2)))
    p(f"jitter (RMS second difference, rad/frame^2):  truth {rms(R['accT']):.5f}   F {rms(R['accF']):.5f}   G {rms(R['accG']):.5f}")
    p(f"largest frame-to-frame joint change (rad):    truth {R['dqT'].max():.3f}   F {R['dqF'].max():.3f}   G {R['dqG'].max():.3f}")
    jF, jG = R["dqF"] - R["dqT"], R["dqG"] - R["dqT"]
    p(f"frames where a joint moved >0.3 rad more than the truth did:   F {int((jF > 0.3).sum())}   G {int((jG > 0.3).sum())}    (>0.6 rad: F {int((jF > 0.6).sum())}   G {int((jG > 0.6).sum())})")
    return R


def run_robustness(B, clips, n=200, seed=1, printer=print):
    """冷启动（从默认站姿出发）和“瞬移”（从毫不相干的姿态出发）：看能不能解回正确姿态。"""
    rng = np.random.default_rng(seed)
    p = printer
    q_default = np.asarray(B.g_ref.model.qpos0, np.float64).copy()
    allq = np.concatenate([c[1] for c in clips])
    allq[:, 7:] = np.clip(allq[:, 7:], B.lo, B.hi)
    idx = rng.choice(len(allq), n, replace=False)
    res = {}
    for label, starts in (("cold start from the default pose", [q_default] * n), ("teleport from an unrelated pose", allq[rng.choice(len(allq), n, replace=False)])):
        eF, eG1, eG10, it, tF, fb, cF, cG = [], [], [], [], [], 0, [], []
        for i, q0 in zip(idx, starts):
            h = B.targets(allq[i], 1.0, 0.0, 0.0, rng)
            B.g_fast.configuration.update(q0); B.fast.reset(); n_fb = B.fast.n_fallback
            t0 = time.perf_counter(); qF = B.fast.retarget(h); tF.append((time.perf_counter() - t0) * 1e3)
            fb += B.fast.n_fallback - n_fb
            eF.append(np.degrees(np.abs(qF[7:] - allq[i, 7:]).max())); it.append(B.fast.last_info.iters)
            B.g_star.update_targets(h); cF.append(B.gmr_error2(qF))
            B.g_ref.configuration.update(q0)
            qG = B.g_ref.retarget(h); eG1.append(np.degrees(np.abs(qG[7:] - allq[i, 7:]).max()))
            for _ in range(9):
                qG = B.g_ref.retarget(h)
            eG10.append(np.degrees(np.abs(qG[7:] - allq[i, 7:]).max())); cG.append(B.gmr_error2(qG))
        eF, eG1, eG10, cF, cG = map(np.asarray, (eF, eG1, eG10, cF, cG))
        p(f"\n----- {label} ({n} random target poses) -----")
        p(f"F: solved (<0.1 deg) {100 * (eF < 0.1).mean():.1f}%   error {pct(eF)}   | iterations mean {np.mean(it):.1f} max {np.max(it)}   time mean {np.mean(tF):.2f} ms max {np.max(tF):.2f}   fell back: {fb}")
        p(f"G after 1 call:  solved {100 * (eG1 < 0.1).mean():.1f}%   error {pct(eG1)}")
        p(f"G after 10 calls: solved {100 * (eG10 < 0.1).mean():.1f}%   error {pct(eG10)}")
        bF, bG = eF >= 0.1, eG10 >= 0.1
        p(f"of the unsolved ones: F {int(bF.sum())}, of which {int((bF & (cF < 1e-3)).sum())} reach the targets exactly with other joint angles (GMR error < 0.001) and {int((bF & (cF >= 1e-3)).sum())} are stuck short of them"
          f"   |   G(10 calls) {int(bG.sum())}: {int((bG & (cG < 1e-3)).sum())} exact with other angles, {int((bG & (cG >= 1e-3)).sum())} short   | unsolved by both: {int((bF & bG).sum())}")
        res[label] = dict(eF=eF, eG1=eG1, eG10=eG10, cF=cF, cG=cG)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--motion", required=True); ap.add_argument("--gmr_dir", default=None)
    ap.add_argument("--tgt_robot", default="unitree_g1"); ap.add_argument("--human_height", type=float, default=1.7)
    ap.add_argument("--frames", type=int, default=400, help="每段取多少帧")
    ap.add_argument("--star", type=int, default=150, help="每个场景抽多少帧算 GMR 的不动点（慢）")
    ap.add_argument("--scenarios", nargs="+", default=list(SCENARIOS)); ap.add_argument("--max_clips", type=int, default=12)
    a = ap.parse_args(argv)
    clips = load_clips(a.motion)[: a.max_clips]
    B = Bench(lambda: load_gmr(a.gmr_dir, a.tgt_robot, a.human_height))
    print(f"{len(clips)} clips, fps {clips[0][2]:.0f}; tasks: {[f[0] for f in B.frames]}")
    out = {s: run_scenario(B, clips, s, a.frames, a.star) for s in a.scenarios}
    out["robust"] = run_robustness(B, clips)
    return out


if __name__ == "__main__":
    main()
