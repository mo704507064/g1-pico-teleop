"""在打过补丁的 sim2real 上核对“迟到时短外推”：用它自己的 RealtimeMotionBuffer 收帧、取参考。

    python tools/check_late_extrap.py --sim2real_dir /path/to/sim2real（已打 integration/sim2real/sim2real_90hz.patch）

参考动作是匀速的（关节匀速转、连杆匀速平移和转动），所以正确答案就是“数据没有迟到时插值出来的结果”。
三个缓冲区收同样的帧、同样的容错：
  A 数据不迟到（作为正确答案）；B 部分帧迟到，补丁关闭（原来的做法：停在最新一帧）；C 部分帧迟到，补丁打开。
只比较迟到的那些拍里窗口最远的一帧。期望：C 和 A 一致，B 和 A 差一截且速度为零。
"""
import argparse
import json
import sys
import time
import types
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools"))
from bench_chain import _stub_import_only_deps  # noqa: E402

MS = 1_000_000


def qmul(a, b):
    aw, ax, ay, az = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bw, bx, by, bz = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], axis=-1)


def quat_angle(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    d = np.minimum(np.linalg.norm(a - b, axis=-1), np.linalg.norm(a + b, axis=-1))
    return 2.0 * np.arcsin(np.clip(d / 2.0, 0.0, 1.0))


def main(argv=None, printer=print):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim2real_dir", required=True)
    ap.add_argument("--tolerance_ms", type=float, default=15.0); ap.add_argument("--extrap_ms", type=float, default=12.0)
    ap.add_argument("--frames", type=int, default=900)
    a = ap.parse_args(argv)
    sys.path.insert(0, str(Path(a.sim2real_dir).expanduser()))
    stubbed = _stub_import_only_deps()
    from sim2real.config.robots import get_robot_cfg
    import sim2real.rl_policy.utils.motion_buffer as mb
    cfg = get_robot_cfg("g1")
    jn, bn = list(cfg.joint_names), list(cfg.body_names)
    rng = np.random.default_rng(0)
    vj = rng.uniform(-3, 3, len(jn))                                    # 关节速度 rad/s
    p0, vb = rng.uniform(-1, 1, (len(bn), 3)), rng.uniform(-1, 1, (len(bn), 3))
    q0 = rng.standard_normal((len(bn), 4)); q0 /= np.linalg.norm(q0, axis=-1, keepdims=True)
    w = rng.uniform(-2, 2, (len(bn), 3))                                # 连杆角速度 rad/s

    period, T0 = 11 * MS, 1_700_000_000_000_000_000
    raws = []
    for k in range(a.frames):
        t = k * period * 1e-9
        ang = np.linalg.norm(w, axis=-1, keepdims=True) * t
        dq = np.concatenate([np.cos(ang / 2), w / np.linalg.norm(w, axis=-1, keepdims=True) * np.sin(ang / 2)], axis=-1)
        ts = T0 + k * period
        raws.append(json.dumps({"publish_t_ns": ts, "smplx_t_ns": ts, "pico_recv_time_ns": ts, "paused": False, "motion_first_frame": k == 0,
                                "joint_names": jn, "body_names": bn, "joint_pos": (vj * t).tolist(), "body_pos_w": (p0 + vb * t).tolist(),
                                "body_quat_w": qmul(dq, q0).tolist(), "seq": k}))
    transit = np.full(a.frames, 5 * MS)
    late = transit.copy()
    for k in range(40, a.frames, 9):                                    # 每 9 帧里连续 2 帧多晚到 14 ms
        late[k:k + 2] += 14 * MS
    stamps = np.arange(a.frames) * period
    late = np.maximum.accumulate(stamps + late) - stamps                # 晚到的帧不会被后面的帧超车（到达顺序 = 发送顺序）

    now = [T0]
    real_time = time
    mb.time = types.SimpleNamespace(time_ns=lambda: now[0], sleep=real_time.sleep, monotonic=real_time.monotonic, perf_counter=real_time.perf_counter)
    try:
        fs = [-8, -4, -2, 0, 1, 2, 3]
        kw = dict(motion_zmq_connect=None, dt_s=0.02, tolerance_s=a.tolerance_ms * 1e-3)
        bufs = {"A": (mb.RealtimeMotionBuffer(cfg, fs, **kw), transit),
                "B": (mb.RealtimeMotionBuffer(cfg, fs, **kw), late),
                "C": (mb.RealtimeMotionBuffer(cfg, fs, late_extrap_s=a.extrap_ms * 1e-3, **kw), late)}
        idx = {n: 0 for n in bufs}
        res = {n: [] for n in bufs}
        is_late = []
        n_ticks = int(a.frames * period // (20 * MS)) - 40
        for j in range(n_ticks):
            T = T0 + 600 * MS + j * 20 * MS
            for n, (buf, arr) in bufs.items():
                append = getattr(buf, "_RealtimeMotionBuffer__append_payload")
                while idx[n] < a.frames:
                    k = idx[n]
                    r = T0 + k * period + int(arr[k])
                    if r > T:
                        break
                    now[0] = r; append(raws[k], recv_time_ns=r); idx[n] += 1
                now[0] = T
                o = buf.get_obs()
                res[n].append((o.joint_pos[0, -1].copy(), o.joint_vel[0, -1].copy(), o.body_pos_w[0, -1].copy(), o.body_quat_w[0, -1].copy(),
                               o.body_lin_vel_w[0, -1].copy(), o.body_ang_vel_w[0, -1].copy()))
            latest = bufs["B"][0].latest_timestamp_ns
            latest = latest() if callable(latest) else latest
            is_late.append(latest is not None and T - int(a.tolerance_ms * MS) >= latest)
    finally:
        mb.time = real_time
    is_late = np.array(is_late)
    stack = {n: [np.stack([r[i] for r in res[n]]) for i in range(6)] for n in res}
    out = {}
    printer(f"ticks {n_ticks}, late ticks {int(is_late.sum())} ({100 * is_late.mean():.1f}%), tolerance {a.tolerance_ms:.0f} ms, extrapolation limit {a.extrap_ms:.0f} ms")
    printer("furthest window frame on late ticks, difference from the no-lateness answer (max over ticks, joints and bodies):")
    for n, label in (("B", "patch off (hold) "), ("C", "patch on (extrap)")):
        s, ref = stack[n], stack["A"]
        m = is_late
        d = dict(joint_deg=float(np.degrees(np.abs(s[0][m] - ref[0][m]).max())), body_mm=float(1e3 * np.abs(s[2][m] - ref[2][m]).max()),
                 body_rot_deg=float(np.degrees(quat_angle(s[3][m], ref[3][m]).max())),
                 joint_vel=float(np.abs(s[1][m] - ref[1][m]).max()), on_time_joint_deg=float(np.degrees(np.abs(s[0][~m] - ref[0][~m]).max())))
        out[n] = d
        printer(f"  {label}: joint {d['joint_deg']:.4f} deg, body position {d['body_mm']:.3f} mm, body orientation {d['body_rot_deg']:.4f} deg, "
                f"joint velocity {d['joint_vel']:.4f} rad/s | on-time ticks: joint {d['on_time_joint_deg']:.5f} deg")
    if stubbed:
        printer(f"(import-only placeholders used for: {', '.join(stubbed)})")
    return out, float(is_late.mean())


if __name__ == "__main__":
    main()
