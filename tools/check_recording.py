"""录完一段 PICO 数据后马上检查：频率、丢帧、卡帧、跳变、动作覆盖。只依赖 numpy。

    python tools/check_recording.py rec/s01            # 可以给多个目录；inputs_*.npz 和 pairs_*.npz 都能读

每一项后面的 [ok] / [!!] 是按下面的经验阈值给的提示，不是硬性标准。
"""
import argparse
import glob
import os
import sys

import numpy as np

HANDS, FEET = ("Left_Wrist", "Right_Wrist"), ("Left_Ankle", "Right_Ankle")


def quat_yaw(q):
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def load(dirs):
    files = []
    for d in dirs:
        files += sorted(glob.glob(os.path.join(d, "inputs_*.npz"))) + sorted(glob.glob(os.path.join(d, "pairs_*.npz")))
    assert files, f"no inputs_*.npz or pairs_*.npz under {dirs}"
    D = [np.load(f, allow_pickle=True) for f in files]
    names = [str(n) for n in D[0]["names"]]
    t = np.concatenate([d["t_ns"] for d in D]).astype(np.int64)
    pos = np.concatenate([d["human_pos"] for d in D]).astype(np.float64)
    quat = np.concatenate([d["human_quat"] for d in D]).astype(np.float64)
    order = np.argsort(t, kind="stable")
    return names, t[order], pos[order], quat[order], len(files)


def analyze(names, t, pos, quat, gap_s=0.25, max_speed=15.0):
    """返回 dict。速度都是相对骨盆的（m/s），只在同一段内相邻帧之间计算。"""
    dt = np.diff(t) * 1e-9
    same = (dt > 0) & (dt < gap_s)                                   # 同一段内的相邻帧
    r = dict(frames=len(t), segments=int((~same).sum()) + 1, duration_s=float(dt[same].sum()))
    g = dt[same] * 1e3
    r.update(rate_hz=float(1000.0 / np.median(g)), gap_p50=float(np.median(g)), gap_p99=float(np.percentile(g, 99)),
             gap_max=float(g.max()), long_gap_pct=float(100 * np.mean(g > 1.8 * np.median(g))))
    step = np.linalg.norm(np.diff(pos, axis=0), axis=-1)             # (T−1, 24)
    r["frozen_pct"] = float(100 * np.mean(step[same].max(1) < 1e-7))  # 整个姿态和上一帧完全相同
    speed_all = step[same] / dt[same][:, None]
    bad = speed_all.max(1) > max_speed
    r["glitches"] = int(bad.sum())
    r["glitch_times_s"] = [float(x) for x in ((t[1:][same][bad] - t[0]) * 1e-9)[:10]]
    ip = names.index("Pelvis")
    rel = pos - pos[:, ip:ip + 1]
    def spd(group):
        idx = [names.index(n) for n in group]
        v = np.linalg.norm(np.diff(rel[:, idx], axis=0), axis=-1)[same] / dt[same][:, None]
        return v.max(1)
    hand, foot = spd(HANDS), spd(FEET)
    pel = np.linalg.norm(np.diff(pos[:, ip, :2], axis=0), axis=-1)[same] / dt[same]
    yaw = np.abs((np.diff(quat_yaw(quat[:, ip])) + np.pi) % (2 * np.pi) - np.pi)[same] / dt[same]
    ok = ~bad
    for k, v in (("hand", hand), ("foot", foot), ("pelvis", pel)):
        r[f"{k}_p50"], r[f"{k}_p95"], r[f"{k}_p99"] = (float(np.percentile(v[ok], q)) for q in (50, 95, 99))
    r["yaw_rate_p95_deg"] = float(np.degrees(np.percentile(yaw[ok], 95)))
    r["still_pct"] = float(100 * np.mean((hand < 0.05) & (foot < 0.05) & (pel < 0.05)))
    r["fast_hand_pct"] = float(100 * np.mean(hand[ok] > 2.0))
    r["fast_foot_pct"] = float(100 * np.mean(foot[ok] > 1.5))
    r["walk_pct"] = float(100 * np.mean(pel[ok] > 0.3))
    z = pos[:, ip, 2]
    r["pelvis_z_min"], r["pelvis_z_p50"], r["pelvis_z_max"] = float(z.min()), float(np.median(z)), float(z.max())
    return r


def report(r):
    def flag(ok):
        return "[ok]" if ok else "[!!]"
    lines = [
        f"frames {r['frames']}, {r['duration_s'] / 60:.1f} min, {r['segments']} segment(s)",
        f"{flag(r['rate_hz'] > 80)} rate {r['rate_hz']:.1f} Hz (gap p50 {r['gap_p50']:.1f} ms, p99 {r['gap_p99']:.1f}, max {r['gap_max']:.1f})",
        f"{flag(r['long_gap_pct'] < 3)} dropped samples: {r['long_gap_pct']:.2f}% of gaps are longer than 1.8x the median",
        f"{flag(r['frozen_pct'] < 0.5)} frozen frames (pose identical to previous): {r['frozen_pct']:.2f}%",
        f"{flag(r['glitches'] == 0)} jumps (a joint faster than 15 m/s): {r['glitches']}" + (f", first at {r['glitch_times_s']} s" if r["glitches"] else ""),
        f"     hand speed rel. pelvis  p50 {r['hand_p50']:.2f}  p95 {r['hand_p95']:.2f}  p99 {r['hand_p99']:.2f} m/s",
        f"     foot speed rel. pelvis  p50 {r['foot_p50']:.2f}  p95 {r['foot_p95']:.2f}  p99 {r['foot_p99']:.2f} m/s",
        f"     pelvis horizontal speed p95 {r['pelvis_p95']:.2f} m/s, yaw rate p95 {r['yaw_rate_p95_deg']:.0f} deg/s, "
        f"height {r['pelvis_z_min']:.2f}–{r['pelvis_z_max']:.2f} m (median {r['pelvis_z_p50']:.2f})",
        f"     time share: still {r['still_pct']:.1f}%, walking {r['walk_pct']:.1f}%, fast hands (>2 m/s) {r['fast_hand_pct']:.1f}%, "
        f"fast feet (>1.5 m/s) {r['fast_foot_pct']:.1f}%",
    ]
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    a = ap.parse_args(argv)
    names, t, pos, quat, nfiles = load(a.dirs)
    r = analyze(names, t, pos, quat)
    print(f"{nfiles} file(s) from {a.dirs}")
    print(report(r))
    return r


if __name__ == "__main__":
    main()
