"""在真实的 PICO 实录上评估进策略之前的部分：真实时序需要多大容错、姿态有多抖、各种重定向设置的输出差别。

输入是 SONIC 的 PICO 实录目录（见 tools/pico_sonic_recording.py 的说明），不是 PICO 原始数据：
    python tools/eval_real_pico.py --summary PICO_xxx_poses.npz --vr_events <录制目录>/vr_events.csv \\
        --gmr_dir <GMR>/general_motion_retargeting [--robot_q <录制目录>/q.csv]

真实数据没有“正确答案”。这里的做法：
  时序    直接用头显时间戳和电脑读取时刻，按打过补丁的 sim2real 的对钟方式，算每个策略节拍上最新样本有多旧；
  抖动    只在操作者基本不动的帧里，用二阶差分估计（白噪声标准差 s 的二阶差分标准差是 √6·s）；
  重定向  以原版 GMR 的输出为参照，比较各设置的差别、各组关节的最高速度、被限速的帧数、静止时的抖动、耗时；
  核对    给了 --robot_q 时，把原版 GMR 的参考关节角和同一场次机器人的关节角做相关，确认格式转换没有错。
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools"))
import pico_sonic_recording as S  # noqa: E402
from integration.sim2real.clock import MinOffsetClockAligner  # noqa: E402

from integration.sim2real.g1_motor_limits import g1_joint_vel_limits, joint_group  # noqa: E402

WRIST_LIMIT = 10.0   # 定版的手腕限速（rad/s），和发布程序 --robust-wrist-vel-limit 的默认值一致
VARIANTS = {
    "wrapper, stock solve, no limit": dict(solver="stock", joint_vel_limit=None),
    "uniform 30 rad/s": dict(solver="stock", joint_vel_limit=30.0),
    "uniform 10 rad/s": dict(solver="stock", joint_vel_limit=10.0),
    "G1 motor limits": dict(solver="stock", joint_vel_limit=lambda n: g1_joint_vel_limits(n)),
    "G1 motor limits, wrist 15": dict(solver="stock", joint_vel_limit=lambda n: g1_joint_vel_limits(n, wrist=15.0)),
    "G1 motor limits, wrist 10": dict(solver="stock", joint_vel_limit=lambda n: g1_joint_vel_limits(n, wrist=WRIST_LIMIT)),
    "split solve, same limits (settled)": dict(solver="split", joint_vel_limit=lambda n: g1_joint_vel_limits(n, wrist=WRIST_LIMIT)),
    "same, limit fed back to solver": dict(solver="stock", joint_vel_limit=lambda n: g1_joint_vel_limits(n, wrist=WRIST_LIMIT), limit_feedback=True),
    "old: fast solve, weight 3": dict(solver="fast", anchor_reg=3.0, joint_vel_limit=30.0, limit_feedback=True),
}


def pct(x, ps):
    return ", ".join(f"p{p:g} {np.percentile(x, p):.2f}" for p in ps)


def timing(vr_csv, t_lo_ns, t_hi_ns, printer):
    import pandas as pd
    vr = pd.read_csv(vr_csv)
    ps = vr[vr.event_type == "pico_sample"]
    dev = ps.source_device_timestamp_ns.to_numpy(np.int64); pc = ps.source_pc_monotonic_ns.to_numpy(np.int64)
    gaps = np.diff(dev) * 1e-6
    inwin = (pc[1:] >= t_lo_ns) & (pc[1:] <= t_hi_ns)
    printer(f"raw samples: {len(dev)} over {(dev[-1] - dev[0]) * 1e-9:.1f} s; in the pose-streaming period: {int(inwin.sum())}")
    for label, g in (("whole recording", gaps), ("streaming period", gaps[inwin])):
        printer(f"  {label}: interval median {np.median(g):.2f} ms, mean rate {1e3 / g.mean():.1f} Hz, > 17 ms {100 * (g > 17).mean():.2f}%, > 60 ms {int((g > 60).sum())}, max {g.max():.0f} ms")
    recv = pc + 1_300_000                                           # 发布端的求解和发送：按 1.3 ms 计（常数，不影响下面的结果）
    al = MinOffsetClockAligner()
    st = np.array([al.align_time(int(a), int(b), i) for i, (a, b) in enumerate(zip(dev, recv))], np.int64)
    m = (pc >= t_lo_ns) & (pc <= t_hi_ns)
    excess = (recv - st) * 1e-6
    printer(f"  arrival delay above the fastest path, streaming period (ms): {pct(excess[m], (50, 90, 99, 99.9))}, max {excess[m].max():.1f}")
    ticks = np.arange(t_lo_ns, t_hi_ns, 20_000_000)
    age = (ticks - st[np.searchsorted(recv, ticks, side='right') - 1]) * 1e-6
    printer(f"  newest-sample age at 50 Hz ticks (ms): {pct(age, (50, 90, 99, 99.9))}, max {age.max():.1f}")
    out = {}
    for tol in (10, 15, 20, 40):
        out[tol] = (100 * (age >= tol).mean(), 100 * (age > tol + 12).mean())
        printer(f"  tolerance {tol:2d} ms: late on {out[tol][0]:5.2f}% of ticks; reference stalls even with 12 ms extrapolation on {out[tol][1]:5.2f}%")
    return out


def still_mask(smpl_pose):
    """基本不动的帧：0.3 秒窗口内最快的关节转速低于 10°/s。返回对“二阶差分”数组的掩码（长度 T−2）和每帧的最快转速。"""
    from scipy.spatial.transform import Rotation as Rot
    P = np.asarray(smpl_pose, np.float64)
    speed = np.stack([(Rot.from_rotvec(P[:-1, j]).inv() * Rot.from_rotvec(P[1:, j])).magnitude() for j in range(P.shape[1])], 1) / 0.02
    fast = np.degrees(speed.max(1))
    sm = np.convolve(fast, np.ones(15) / 15, mode="same")
    return (sm[1:] < 10.0) & (sm[:-1] < 10.0), fast


def main(argv=None, printer=print):
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", required=True); ap.add_argument("--vr_events", default=None); ap.add_argument("--robot_q", default=None)
    ap.add_argument("--gmr_dir", default=None); ap.add_argument("--human_height", type=float, default=1.7)
    ap.add_argument("--skip_gmr", action="store_true")
    a = ap.parse_args(argv)
    rec = S.load_summary(a.summary)
    T = len(rec["smpl_pose"])
    printer(f"pose frames: {T}, {1e-9 * (rec['event_monotonic_ns'][-1] - rec['event_monotonic_ns'][0]):.1f} s")
    results = {}
    if a.vr_events:
        printer("\n== timing ==")
        results["tolerance"] = timing(a.vr_events, int(rec["event_monotonic_ns"][0]), int(rec["event_monotonic_ns"][-1]), printer)

    printer("\n== jitter when nearly still ==")
    still, fast = still_mask(rec["smpl_pose"])
    P = rec["smpl_pose"].astype(np.float64)
    d2 = P[2:] - 2 * P[1:-1] + P[:-2]
    sig = np.degrees(d2[still].std(0)) / np.sqrt(6)
    results["still_frames"], results["jitter_deg"] = int(still.sum()), (float(np.median(sig.max(1))), float(sig.max()))
    printer(f"still frames: {int(still.sum())} of {T} | local joint rotation jitter sd: median over joints {results['jitter_deg'][0]:.4f} deg, largest {results['jitter_deg'][1]:.4f} deg")
    printer(f"fastest local joint speed (deg/s): {pct(fast, (50, 99))}, max {fast.max():.0f}")
    if a.skip_gmr:
        return results

    from integration.sim2real.robust_retarget import RobustRetarget
    from verify_fast_retarget import load_gmr
    import mujoco
    POS, QUAT = S.gmr_input_from_sonic(rec["smpl_pose"], rec["smpl_joints"], rec["body_quat_w"])
    names = S.PICO_BODY_NAMES[: S.N_USED]
    dev_ns = rec["source_device_timestamp_ns"].astype(np.int64)

    def run(make):
        g = load_gmr(a.gmr_dir, human_height=a.human_height)
        r = make(g)
        out, ms = np.zeros((T, g.model.nq)), np.zeros(T)
        for i in range(T):
            h = {n: (POS[i, j].copy(), QUAT[i, j].copy()) for j, n in enumerate(names)}
            t0 = time.perf_counter()
            out[i] = r.retarget(h, t_ns=int(dev_ns[i])) if isinstance(r, RobustRetarget) else r.retarget(h)
            ms[i] = (time.perf_counter() - t0) * 1e3
        return out, ms, (dict(r.stats) if isinstance(r, RobustRetarget) else None), g, (r.clamp_counts if isinstance(r, RobustRetarget) else None)

    printer("\n== retargeting, real frames ==")
    stock, ms0, _, g, _ = run(lambda gm: gm)
    jn = [mujoco.mj_id2name(g.model, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(1, g.model.njnt)]
    legs = [k for k, n in enumerate(jn) if any(s in n for s in ("hip", "knee", "ankle"))]
    arms = [k for k, n in enumerate(jn) if any(s in n for s in ("shoulder", "elbow", "wrist"))]
    sj = np.degrees(stock[:, 7:])
    wrist = [k for k, n in enumerate(jn) if joint_group(n) == "wrist"]
    dts = np.diff(dev_ns) * 1e-9
    okdt = (dts > 0.005) & (dts < 0.04)                                 # 速度只在正常间隔的帧上算
    printer(f"{'':38s} {'ms mean/p99':>12s} | diff from stock, deg: {'legs rms':>8s} {'legs max':>8s} {'arms rms':>8s} | peak rad/s: {'legs':>5s} {'arms':>5s} {'wrist':>5s} | "
            f"limited frames: {'legs':>4s} {'arms':>4s} {'wrist':>5s} | {'still jitter':>12s}")

    def line(label, o, ms, st, cc):
        j = np.degrees(o[:, 7:]); d = j - sj
        v = np.abs(np.diff(o[:, 7:], axis=0))[okdt] / dts[okdt, None]
        dd = j[2:] - 2 * j[1:-1] + j[:-2]
        cc = np.zeros(len(jn), int) if cc is None else cc
        ar = [k for k in arms if k not in wrist]
        r = dict(ms=float(ms.mean()), legs=float(np.sqrt((d[:, legs] ** 2).mean())), legs_max=float(np.abs(d[:, legs]).max()),
                 arms=float(np.sqrt((d[:, arms] ** 2).mean())), v_legs=float(v[:, legs].max()), v_arms=float(v[:, ar].max()), v_wrist=float(v[:, wrist].max()),
                 lim_legs=int(cc[legs].max()), lim_arms=int(cc[ar].max()), lim_wrist=int(cc[wrist].max()),
                 jitter=float(dd[still].std(0).max() / np.sqrt(6)), flags=None if st is None else (st["pos_flags"], st["rot_flags"]))
        printer(f"{label:38s} {ms.mean():6.2f}/{np.percentile(ms, 99):5.2f} | {'':20s} {r['legs']:8.2f} {r['legs_max']:8.2f} {r['arms']:8.2f} | {'':10s} "
                f"{r['v_legs']:5.1f} {r['v_arms']:5.1f} {r['v_wrist']:5.1f} | {'':15s} {r['lim_legs']:4d} {r['lim_arms']:4d} {r['lim_wrist']:5d} | {r['jitter']:12.4f}")
        return r
    results["retarget"] = {"stock GMR": line("stock GMR", stock, ms0, None, None)}
    for label, kw in VARIANTS.items():
        o, ms, st, _, cc = run(lambda gm, kw=kw: RobustRetarget(gm, rate_hz=50.0, gate="enforce", **kw))
        results["retarget"][label] = line(label, o, ms, st, cc)

    if a.robot_q:
        import pandas as pd
        printer("\n== check of the format conversion against the robot's joint angles ==")
        q = pd.read_csv(a.robot_q)
        tq = q.time_monotonic_ms.to_numpy() * 1e-3
        qr = q[[f"q_{i}" for i in range(29)]].to_numpy()
        tp = rec["source_pc_monotonic_ns"] * 1e-9
        lo, hi = max(tq[0], tp[0]) + 15.0, min(tq[-1], tp[-1]) - 1.0
        grid = np.arange(lo, hi, 0.02)
        lags = np.arange(0, 0.6001, 0.01)
        rows = []
        for name in ("left_hip_pitch_joint", "right_hip_pitch_joint", "left_knee_joint", "right_knee_joint", "left_elbow_joint", "right_elbow_joint",
                     "left_shoulder_pitch_joint", "right_shoulder_pitch_joint"):
            k = jn.index(name)
            ref = np.interp(grid, tp, stock[:, 7 + k])
            c, L = max((np.corrcoef(ref, np.interp(grid + L, tq, qr[:, k]))[0, 1], L) for L in lags)
            rows.append((c, L))
            printer(f"  {name:28s} correlation {c:.2f} at a delay of {1e3 * L:.0f} ms")
        results["robot_check"] = (float(min(r[0] for r in rows)), float(np.median([r[1] for r in rows])))
        printer(f"  lowest correlation {results['robot_check'][0]:.2f}; median delay of the robot behind the reference {1e3 * results['robot_check'][1]:.0f} ms")
    return results


if __name__ == "__main__":
    main()
