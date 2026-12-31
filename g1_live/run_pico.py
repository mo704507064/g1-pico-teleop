"""进程 0：不停地读 PICO，把每个新样本发出去。单独占一个 CPU 核（放慢轮询会丢样本）。

    python -m g1_live.run_pico                         真的 PICO（要 xrobotoolkit_sdk 和 PC Service）
    python -m g1_live.run_pico --replay 录制.npz        按录制时的到达时刻重放
"""
import argparse
import time

import numpy as np

from . import link


def real(s, stop=lambda: False):
    import xrobotoolkit_sdk as xrt
    xrt.init(); print("等 PICO 的全身数据…", flush=True); last = None; seen = 0; t_btn = 0; btn = 0; n = 0; t0 = time.monotonic(); cost = link.Times(); stamp = lambda fn: int(getattr(xrt, fn)())
    zero = np.zeros((24, 7)); pend = None
    while not stop():
        now = time.monotonic_ns()
        if now - t_btn > 5_000_000:                                              # 按键每 5 ms 看一次，变了立刻发
            t_btn = now; b = sum(bit for f, bit in (("get_A_button", link.A), ("get_B_button", link.B), ("get_X_button", link.X), ("get_Y_button", link.Y)) if getattr(xrt, f)())
            if b != btn:
                btn = b; s.send(link.pack_sample(0, now, False, btn, zero))
        if not xrt.is_body_data_available():
            time.sleep(0.001); continue
        g = stamp("get_time_stamp_ns")
        if g == seen:
            continue
        t_read = time.perf_counter()
        for _ in range(4):                                                       # 位姿和时间戳分两次读：前后时间戳相同才算同一帧
            pose = np.asarray(xrt.get_body_joints_pose(), np.float64); g2 = stamp("get_time_stamp_ns")
            if g2 == g:
                break
            g = g2
        key = pose.tobytes(); cost.add(1000 * (time.perf_counter() - t_read))
        if key == last:                                                          # 包来了但全身数据还没更新：最多再等 1 ms
            pend = pend if pend and pend[0] == g else (g, now)
            if now - pend[1] > 1_000_000:
                seen = g
            continue
        last, seen = key, g; s.send(link.pack_sample(g, now, True, btn, pose)); n += 1
        if n % 900 == 0:                                                         # 约每 10 秒：最近这段的频率、读一次要多久
            t1 = time.monotonic(); print(f"PICO：{900 / (t1 - t0):.0f} 个样本/秒，读一次 {cost.text()}", flush=True); t0 = t1; cost = link.Times()


def replay(s, path, loop=False, speed=1.0, stop=lambda: False):
    d = np.load(path, allow_pickle=False); dev, arr, bp = d["device_ts_ns"].astype(np.int64), np.maximum.accumulate(d["recv_mono_ns"].astype(np.int64)), d["body_pose"].astype(np.float64); print(f"重放 {len(dev)} 个样本，{(arr[-1] - arr[0]) * 1e-9:.0f} 秒", flush=True)
    time.sleep(0.5); base = 0
    while True:
        t0 = time.monotonic_ns()
        for i in range(len(dev)):
            while (w := t0 + (arr[i] - arr[0]) / speed - time.monotonic_ns()) > 0:
                time.sleep(min(w * 1e-9, 0.002))
            s.send(link.pack_sample(int(dev[i]) + base, time.monotonic_ns(), True, 0, bp[i]))
            if stop():
                return
        if not loop:
            return
        base += int(dev[-1] - dev[0]) + 11_000_000


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("--replay"); ap.add_argument("--loop", action="store_true"); ap.add_argument("--core", type=int, default=None); a = ap.parse_args(); link.stoppable()
    out = link.pub("pico"); print(link.realtime(a.core, 20) if a.core is not None else "", flush=True)
    try:
        replay(out, a.replay, a.loop) if a.replay else real(out)
    except KeyboardInterrupt:
        pass
