#!/usr/bin/env python3
"""各数据集里，“输入坐标系的朝向”有多不稳。只读配对文件里的人体 17 点，不用网络。

    python3 tools/heading_stability.py --pairs ~/roto_pairs ~/roto_pairs_v2/roto_lafan1 ~/roto_pairs_v2/roto_100style ~/roto_pairs_v2/small [--per-dir 3000]

网络的输入、输出都放在一个跟着人转的坐标系里，它的朝向由“左右髋连线在水平面上的投影”决定（rotonet.heading）。
髋连线接近竖直时（侧躺、侧手翻、侧空翻的中途）这个投影几乎为零，朝向会在一两拍里转几十上百度，网络的输入跟着跳。
这里按 50 Hz 的拍子统计：髋连线接近竖直（水平程度 < 0.6）的时间占比；朝向一拍转了 10° 以上的次数；有这种情况的片段占比。
"""
import argparse
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def clip_stats(P, dt, step=0.02):
    import pico2g1.rotonet as RN
    t = np.arange(len(P)) * dt; tq = np.arange(0.0, t[-1], step)
    if len(tq) < 5:
        return None
    Pq = RN.interp_points(t, P, tq)
    lr = Pq[:, RN.A["l_hip"]] - Pq[:, RN.A["r_hip"]]
    h = np.linalg.norm(lr[:, :2], axis=1) / np.maximum(np.linalg.norm(lr, axis=1), 1e-9)
    dyaw = np.degrees(np.abs(np.diff(np.unwrap(RN.heading(Pq)))))
    return dict(ticks=len(tq), low=int((h < 0.6).sum()), swing=int((dyaw > 10).sum()), swing30=int((dyaw > 30).sum()),
                swing_upright=int(((dyaw > 10) & (h[1:] >= 0.9)).sum()), max_step=float(dyaw.max()))


def main(argv=None, printer=print):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", required=True, nargs="+"); ap.add_argument("--per-dir", type=int, default=3000, help="每个目录最多随机抽这么多段")
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--worst", type=int, default=3)
    a = ap.parse_args(argv)
    groups = {}
    for d in a.pairs:
        files = sorted(glob.glob(os.path.join(os.path.expanduser(d), "*.npz")))
        if len(files) > a.per_dir:
            files = [files[i] for i in sorted(np.random.default_rng(a.seed).permutation(len(files))[:a.per_dir])]
        for f in files:
            z = np.load(f); g = str(z["group"]) if "group" in z.files else "bones_seed"
            s = clip_stats(z["P"].astype(np.float64), float(z["dt_h"]) if "dt_h" in z.files else float(z["t_h"][1] - z["t_h"][0]))
            if s is not None:
                groups.setdefault(g, []).append((os.path.basename(f)[:-4], s))
    printer(f"{'数据集':<30}{'段数':>6}{'时长 分钟':>10}{'髋连线近竖直的时间':>12}{'朝向一拍转>10°：每分钟次数':>18}{'其中>30°':>10}{'有这种情况的片段':>12}{'站直时(>0.9)转>10°的次数':>18}")
    for g in sorted(groups):
        x = [s for _, s in groups[g]]; ticks = sum(s["ticks"] for s in x); mins = ticks * 0.02 / 60
        printer(f"{g:<32}{len(x):>6}{mins:>12.1f}{100 * sum(s['low'] for s in x) / ticks:>18.2f}%{sum(s['swing'] for s in x) / max(mins, 1e-9):>24.2f}"
                f"{sum(s['swing30'] for s in x) / max(mins, 1e-9):>14.2f}{100 * np.mean([s['swing'] > 0 for s in x]):>18.1f}%{sum(s['swing_upright'] for s in x):>20d}")
    printer("\n每个数据集里朝向转动次数最多的片段：")
    for g in sorted(groups):
        top = sorted(groups[g], key=lambda r: -r[1]["swing"])[:a.worst]
        printer(f"  {g}: " + "; ".join(f"{n}（{s['swing']} 次，最大一拍 {s['max_step']:.0f}°）" for n, s in top if s["swing"] > 0))
    return groups


if __name__ == "__main__":
    main()
