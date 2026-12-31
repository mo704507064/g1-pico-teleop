#!/usr/bin/env python3
"""在一段 PICO 原始录制上，把“直接算手腕”（pico2g1/wrist.py）和 GMR 在同一帧上解出的手腕关节角对比。

    python tools/check_wrist_solver.py rec/pico_raw_xxx.npz [--gmr /path/to/GMR] [--step 3]

两边用同一个手臂姿态（GMR 的解），所以差别只来自手腕的算法本身。需要装好 GMR（general_motion_retargeting）。
"""
import argparse
import os
import sys
import warnings

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("recording"); ap.add_argument("--gmr", default=None, help="GMR 仓库的路径（没装成包时给）")
    ap.add_argument("--step", type=int, default=3, help="每隔几个样本取一帧"); ap.add_argument("--height", type=float, default=1.7)
    a = ap.parse_args(argv)
    if a.gmr:
        sys.path.insert(0, os.path.expanduser(a.gmr))
    warnings.filterwarnings("ignore")
    from general_motion_retargeting import GeneralMotionRetargeting as GMR
    from pico_raw_recording import gmr_input_from_raw, load_raw
    from pico2g1.wrist import WristSolver, pico_hand_rotations
    d = load_raw(a.recording); names = d["names"]; phases = d["phases"]
    pos, quat = gmr_input_from_raw(d["body_pose"])
    gmr = GMR(src_human="xrobot", tgt_robot="unitree_g1", actual_human_height=a.height, verbose=False)
    S = WristSolver(gmr.model); adr = [x for s in ("left", "right") for x in S.side[s]["adr"]]
    rows = []
    for i in range(0, len(pos), a.step):
        q = np.asarray(gmr.retarget({n: (pos[i, j], quat[i, j]) for j, n in enumerate(names)}), float)
        R = pico_hand_rotations(d["body_pose"][i], names)
        blank = q.copy(); blank[adr] = 0.0
        out, hit = S.solve(blank, R["left"], R["right"])
        rows.append((int(d["phase"][i]), hit["left"] or hit["right"], np.degrees(out[adr] - q[adr]), np.degrees(out[adr])))
    ph = np.array([r[0] for r in rows]); hit = np.array([r[1] for r in rows]); D = np.array([r[2] for r in rows]); A = np.array([r[3] for r in rows])
    print(f"{len(rows)} 帧；碰到手腕限位的 {int(hit.sum())} 帧（{100 * hit.mean():.1f}%）")
    print("限位以内的帧，和 GMR 的差（度）：均方根 %.2f，中位数 %.3f，99%% 分位 %.2f，最大 %.1f" % (
        np.sqrt(np.mean(D[~hit] ** 2)), np.median(np.abs(D[~hit])), np.percentile(np.abs(D[~hit]), 99), np.abs(D[~hit]).max()))
    for pi, pn in enumerate(phases):
        k = (ph == pi) & ~hit
        if k.sum() >= 20:
            print(f"  {pn[:36]:36s} {int(k.sum()):5d} 帧  和 GMR 差 99% 分位 {np.percentile(np.abs(D[k]), 99):6.2f}°  碰限位 {int(((ph == pi) & hit).sum()):3d} 帧  手腕角度幅度(标准差) {A[ph == pi].std(0).mean():5.1f}°")
    j = np.abs(np.diff(A, axis=0))
    print("相邻两帧之间手腕角度的最大变化（度）：%.1f；99.9%% 分位 %.1f" % (j.max(), np.percentile(j, 99.9)))


if __name__ == "__main__":
    main()
