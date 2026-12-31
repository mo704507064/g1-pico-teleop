"""单独测 GMR 的位姿求解：精度（各连杆的位置、朝向误差，关节误差）、每帧求解次数、耗时。

    python tools/test_gmr_pose.py --motion data/datasets/pico_record/shard_000.h5 --gmr_dir /path/to/GMR/general_motion_retargeting

做法：取数据里的 G1 姿态，在 GMR 自己的模型上做正运动学得到各任务连杆的位姿，作为目标交给 GMR（这些目标一定存在精确解，
即原姿态）。GMR 按部署时的方式运行：每帧调用一次 retarget()，从上一帧的解出发。解出来的姿态再做正运动学，和目标比较。
同一段动作按三种输入帧率各测一遍：原始帧率、插值到 90 Hz（PICO 的发布频率）、抽帧到 10 Hz（每帧变化是原来的 3 倍，作为压力测试）。
"""
import argparse
import sys
import time
import types
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify_fast_retarget import load_clips, load_gmr, pct  # noqa: E402


class GmrProbe:
    def __init__(self, gmr):
        import mink
        import mujoco
        self.mink, self.mj, self.g = mink, mujoco, gmr
        self._orig_update = gmr.update_targets
        gmr.update_targets = types.MethodType(lambda g, human, offset_to_ground=False: None, gmr)   # 目标由本脚本直接设置
        m = gmr.model
        self.model, self.data = m, mujoco.MjData(m)
        self.names = [t.frame_name for t in gmr.tasks2]
        assert [t.frame_name for t in gmr.tasks1] == self.names
        self.bid = np.array([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) for n in self.names])
        self.lo, self.hi = m.jnt_range[1:, 0].copy(), m.jnt_range[1:, 1].copy()
        self.n_solve = 0
        orig = mink.solve_ik

        def counted(*a, **k):
            self.n_solve += 1
            return orig(*a, **k)
        mink.solve_ik = counted

    def fk(self, q):
        self.data.qpos[:] = q
        self.mj.mj_kinematics(self.model, self.data)
        return self.data.xpos[self.bid].copy(), self.data.xmat[self.bid].reshape(-1, 3, 3).copy()

    def set_targets(self, tp, tR):
        SE3, SO3 = self.mink.SE3, self.mink.SO3
        for tasks in (self.g.tasks1, self.g.tasks2):
            for t, p, R in zip(tasks, tp, tR):
                t.set_target(SE3.from_rotation_and_translation(SO3.from_matrix(R), p))

    def run(self, seq, fps):
        """seq (T, nq)。返回逐帧记录。第 0 帧从真值出发，不计入统计。"""
        seq = seq.copy(); seq[:, 7:] = np.clip(seq[:, 7:], self.lo, self.hi)
        g = self.g
        g.configuration.update(seq[0])
        T, L = len(seq), len(self.names)
        out = dict(t_ms=np.zeros(T), n_solve=np.zeros(T, int), joint_deg=np.zeros(T), root_mm=np.zeros(T), root_deg=np.zeros(T),
                   pos_mm=np.zeros((T, L)), rot_deg=np.zeros((T, L)), speed=np.zeros(T))
        for i in range(T):
            tp, tR = self.fk(seq[i])
            self.set_targets(tp, tR)
            self.n_solve = 0
            t0 = time.perf_counter(); g.retarget(None); out["t_ms"][i] = (time.perf_counter() - t0) * 1e3
            out["n_solve"][i] = self.n_solve
            q = np.asarray(g.configuration.q, np.float64)
            sp, sR = self.fk(q)
            out["pos_mm"][i] = np.linalg.norm(sp - tp, axis=1) * 1e3
            c = (np.einsum("lij,lij->l", tR, sR) - 1.0) / 2.0
            out["rot_deg"][i] = np.degrees(np.arccos(np.clip(c, -1, 1)))
            out["joint_deg"][i] = np.degrees(np.abs(q[7:] - seq[i, 7:]).max())
            out["speed"][i] = np.abs(seq[i, 7:] - seq[i - 1, 7:]).max() * fps if i else 0.0
        return {k: v[1:] for k, v in out.items()}


def resample(q, fps_in, fps_out):
    """线性插值（根朝向用归一化线性插值）或抽帧。"""
    if fps_out < fps_in and abs(fps_in / fps_out - round(fps_in / fps_out)) < 1e-9:
        return q[:: int(round(fps_in / fps_out))].copy()
    t = np.arange(0, (len(q) - 1) / fps_in, 1.0 / fps_out)
    x = t * fps_in
    i0 = np.minimum(x.astype(int), len(q) - 2); a = (x - i0)[:, None]
    out = q[i0] * (1 - a) + q[i0 + 1] * a
    qa, qb = q[i0, 3:7], q[i0 + 1, 3:7].copy()
    qb[np.sum(qa * qb, 1) < 0] *= -1
    quat = qa * (1 - a) + qb * a
    out[:, 3:7] = quat / np.linalg.norm(quat, axis=1, keepdims=True)
    return out


def cat(rs):
    return {k: np.concatenate([r[k] for r in rs]) for k in rs[0]}


def report(R, title, names, printer=print):
    p = printer
    n = len(R["t_ms"])
    p(f"\n===== {title} | {n} frames =====")
    p(f"time per retarget() call (ms):    mean {R['t_ms'].mean():.2f}  {pct(R['t_ms'], (50, 99, 99.9))}")
    ns = R["n_solve"]
    p(f"QP solves per frame (two phases): mean {ns.mean():.2f}  {pct(ns, (50, 99))}   frames that hit the cap of 22: {int((ns >= 22).sum())}")
    worst_pos, worst_rot = R["pos_mm"].max(1), R["rot_deg"].max(1)
    p(f"worst-joint error (deg):          {pct(R['joint_deg'], (50, 99, 99.9))}")
    p(f"worst-link position error (mm):   {pct(worst_pos, (50, 99, 99.9))}")
    p(f"worst-link orientation error (deg): {pct(worst_rot, (50, 99, 99.9))}")
    p(f"frames with joint error >0.1 deg: {int((R['joint_deg'] > 0.1).sum())} ({100 * (R['joint_deg'] > 0.1).mean():.3f}%)   >1 deg: {int((R['joint_deg'] > 1).sum())}   >5 deg: {int((R['joint_deg'] > 5).sum())}"
      f"   | link position error >1 mm: {int((worst_pos > 1).sum())}   >10 mm: {int((worst_pos > 10).sum())}")
    sp = R["speed"]
    for lab, msk in (("<1 rad/s", sp < 1), ("1-5 rad/s", (sp >= 1) & (sp < 5)), ("5-10 rad/s", (sp >= 5) & (sp < 10)), (">10 rad/s", sp >= 10)):
        if msk.sum():
            p(f"  fastest joint {lab:10s} n={int(msk.sum()):6d}   joint err (deg) {pct(R['joint_deg'][msk], (50, 99))}   |   solves mean {ns[msk].mean():.1f}   |   time mean {R['t_ms'][msk].mean():.2f} ms")


def per_link(R, names, printer=print):
    printer("\nper link, all frames:      position error (mm) p50 / p99 / max        orientation error (deg) p50 / p99 / max")
    for j, nm in enumerate(names):
        a, b = R["pos_mm"][:, j], R["rot_deg"][:, j]
        printer(f"  {nm:26s} {np.percentile(a, 50):9.2e} / {np.percentile(a, 99):9.2e} / {a.max():9.2e}        {np.percentile(b, 50):9.2e} / {np.percentile(b, 99):9.2e} / {b.max():9.2e}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--motion", required=True); ap.add_argument("--gmr_dir", default=None)
    ap.add_argument("--tgt_robot", default="unitree_g1"); ap.add_argument("--human_height", type=float, default=1.7)
    ap.add_argument("--max_frames", type=int, default=0, help="每段最多取多少帧（0 = 全部）")
    ap.add_argument("--hz90_frames", type=int, default=1500, help="90 Hz 测试每段取原始数据的前多少帧")
    a = ap.parse_args(argv)
    clips = load_clips(a.motion)
    P = GmrProbe(load_gmr(a.gmr_dir, a.tgt_robot, a.human_height))
    cut = (lambda q: q[: a.max_frames]) if a.max_frames else (lambda q: q)
    R_nat = cat([P.run(cut(q), fps) for _, q, fps in clips])
    report(R_nat, f"native rate ({clips[0][2]:.0f} Hz)", P.names); per_link(R_nat, P.names)
    R_90 = cat([P.run(resample(q[: a.hz90_frames], fps, 90.0), 90.0) for _, q, fps in clips])
    report(R_90, "interpolated to 90 Hz", P.names)
    R_10 = cat([P.run(resample(cut(q), fps, 10.0), 10.0) for _, q, fps in clips])
    report(R_10, "decimated to 10 Hz (3x larger change per frame)", P.names)
    return dict(native=R_nat, hz90=R_90, hz10=R_10)


if __name__ == "__main__":
    main()
