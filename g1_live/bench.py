"""单独量每个环节在这台电脑上要多久（不接机器人）。    python -m g1_live.bench --models models/ --rec 录制.npz"""
import argparse
import os
import time

import numpy as np

from . import link
from .control_core import ControlCore, State
from .motion_core import MotionCore

ASSETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--models", required=True); ap.add_argument("--rec", required=True); ap.add_argument("--core", type=int, default=None); a = ap.parse_args()
    d = np.load(a.rec); c = d["device_ts_ns"].astype(np.int64); r = np.maximum.accumulate(d["recv_mono_ns"].astype(np.int64)); c = (c + (r - c).min() - r[0]) * 1e-9; r = (r - r[0]) * 1e-9; bp = d["body_pose"].astype(float); link.realtime(a.core)
    M = MotionCore(a.models, os.path.join(ASSETS, "g1_train_collision.xml"), os.path.join(ASSETS, "g1_hand_guard.xml")); C = ControlCore(a.models, 75); i = 0; k = 0; tm, tc = link.Times(), link.Times(); s = State(0.0, C.q0, np.zeros(29), [1, 0, 0, 0], np.zeros(3)); t_cal = 0
    for n in range(1, int(r[-1] / 0.02)):
        t = n * 0.02
        while k < len(c) and r[k] <= t:
            M.add(c[k], bp[k]); k += 1
        if M.cal is None and t > 6:
            x = time.perf_counter(); print("标定", M.calibrate()); t_cal = time.perf_counter() - x; M.live(True)
        x = time.perf_counter(); F = M.tick(t); y = time.perf_counter()
        if F.q is None:
            continue
        tm.add(1000 * (y - x)); s.t = t; C.ref.put(n, F.q, "paused" if i < 5 else F.state); i += 1
        if i == 6:
            C.mode = "stand"; C._begin(s, n); C.mode = "follow"
        if i > 6:
            x = time.perf_counter(); cmd, _ = C.step(t, n, s); tc.add(1000 * (time.perf_counter() - x)); assert cmd.mode == "follow", cmd.why
    print(f"标定用时 {t_cal:.1f} 秒\n动作（v7 + 全部保护） {tm.text()}\n控制（策略 + 组织数据 + 保护） {tc.text()}")
