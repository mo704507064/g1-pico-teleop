"""踩着的脚滑不滑：把一段录制按真机程序走两遍（不还原 / 还原，pico2g1/foot_hold.py），量参考动作里踩地那只脚的速度是身体的几成。只算，不接机器人。

    python -m g1_live.check_feet --models models --rec rec.npz [--start 6]          录制开头要站直不动几秒
"""
import argparse
import os
import time

import mujoco
import numpy as np

from .motion_core import MotionCore

ASSETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets"); SOLE = np.array([[x, y, -0.035] for x in (-0.05, 0.12) for y in (-0.03, 0.03)])


def replay(d, models, hold, start=6.0, points=False):
    """→ (T, 36) 每 20 毫秒一帧参考，每个样本、每拍用的毫秒；points=True 时再给每帧对应的人体点 (T, 17, 3) 和录制里的段号"""
    c = (d["device_ts_ns"].astype(np.int64) - int(d["device_ts_ns"][0])) * 1e-9 + 0.005; bp = d["body_pose"].astype(float); kw = dict(names=[str(x) for x in d["names"]]) if "names" in d else {}
    M = MotionCore(models, os.path.join(ASSETS, "g1_train_collision.xml"), os.path.join(ASSETS, "g1_hand_guard.xml"), cross=True, hold=hold, **kw); k, Q, ts, tt, H, G = 0, [], [], [], [], []
    for n in range(2, int(c[-1] / 0.02)):
        t = n * 0.02
        while k < len(c) and c[k] <= t - 0.004:
            x = time.perf_counter(); M.add(c[k], bp[k]); ts.append(1000 * (time.perf_counter() - x)); k += 1
        if M.cal is None and t > start and n % 25 == 0:
            ok, why = M.calibrate(force=t > start + 3)
            if ok:
                M.live(True)
        x = time.perf_counter(); F = M.tick(t); tt.append(1000 * (time.perf_counter() - x))
        if M.on:
            Q.append(F.q.copy())
            if points:
                i = max(int(np.searchsorted(np.array(M.s.t), t - 0.005, side="right")) - 1, 0); H.append(M.s.P[i].copy()); G.append(int(d["phase"][min(k, len(c)) - 1]) if "phase" in d else 0)
    if not Q:
        raise SystemExit("这段录制没能标定：开头要站直不动几秒")
    return (np.array(Q)[60:], ts, tt) + ((np.array(H)[60:], np.array(G)[60:]) if points else ())


def slide(Q):
    """身体走得快过 0.25 米/秒时，低的、贴着地的那只脚的速度 ÷ 身体速度（中位数）；这样的时间有几秒"""
    m = mujoco.MjModel.from_xml_path(os.path.join(ASSETS, "g1_train_collision.xml")); d = mujoco.MjData(m); A = [m.body(s + "_ankle_roll_link").id for s in ("left", "right")]; X = np.zeros((len(Q), 2, 3)); H = np.zeros((len(Q), 2))
    for i, q in enumerate(Q):
        d.qpos[:] = q; mujoco.mj_kinematics(m, d); X[i] = d.xpos[A]; H[i] = [(SOLE @ d.xmat[b].reshape(3, 3).T + d.xpos[b])[:, 2].min() for b in A]
    H -= np.percentile(H.min(1), 5); v = np.linalg.norm(np.gradient(X[..., :2], axis=0) * 50, axis=-1); b = np.linalg.norm(np.gradient(Q[:, :2], axis=0) * 50, axis=1); w = np.convolve(b, np.ones(25) / 25, "same") > 0.25; low = (H < 0.012) & (H == H.min(1, keepdims=True)) & w[:, None]
    return (float(np.median(v[low]) / b[w].mean()) if low.sum() > 50 else float("nan")), w.sum() * 0.02


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("--models", required=True); ap.add_argument("--rec", required=True); ap.add_argument("--start", type=float, default=6.0); a = ap.parse_args(); d = np.load(a.rec, allow_pickle=False)
    for hold in (False, True):
        Q, ts, tt = replay(d, a.models, hold, a.start); s, sec = slide(Q); print(f"{'还原之后' if hold else '还原之前'}：走动的 {sec:.0f} 秒里，踩着的脚以身体速度的 {100 * s:.0f}% 在滑；每个 PICO 样本处理 {np.mean(ts):.2f} 毫秒，每拍 {np.percentile(tt, 99):.1f} 毫秒（99%）", flush=True)
    print("训练用的动作，同样的量法是 8–16%。")
