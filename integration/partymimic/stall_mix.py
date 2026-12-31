#!/usr/bin/env python3
"""给动作库补“PICO 数据断流”的片段：断流的频率和长短按真机参数表 robot/g1.json 里记录到的抽，断流时参考动作怎么走和实时程序完全相同（pico2g1/gap_hold.py：顺着原来的速度减速停住，恢复后平滑接回）。

    python integration/partymimic/stall_mix.py --lib <lib_t10> --out <lib_t14> --robot robot/g1.json [--n 500]

为什么：2026-12-29 真机 210 秒里断流 26 次，13 次超过 100 毫秒，最长 360 毫秒，75 毫秒缓冲盖不住。之前训练里从来没有这种“走着走着参考突然停住、再赶上来”的动作，只在考试里有。
片段取自库里在动的部分（走路、跑、转身都有），每段 6–12 秒，至少断一次。原来的片段一段不动，用链接放进新库。
同时数一遍库里抬腿高的动作有多少（参考的脚离地 20 厘米以上），写在输出里：2026-09-12 的录制里踢腿只抬到一半高，想知道库里够不够。
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."); sys.path.insert(0, R)
from pico2g1.gap_hold import GapHold, add, diff                                         # noqa: E402

XML = os.path.join(R, "assets", "g1_train_collision.xml"); FPS = 50


def pattern(stall, n, rng):
    """n 拍里哪些拍断流；至少一次"""
    q = np.array(stall["ms"], float); gap = 3000.0 / max(stall["per_min"], 1.0); out = np.zeros(n, bool); t = int(rng.integers(40, min(200, n - 60)))
    while True:
        k = max(int(round(np.interp(rng.random(), np.linspace(0, 1, len(q)), q) / 20)), 3)
        if t + k >= n - 20:
            return out
        out[t: t + k] = True; t += k + int(max(rng.exponential(gap), 25))


def apply(q, lost):
    """q (T, 36)：根位置、四元数、29 关节 → 策略实际看到的参考。断流的头 50 毫秒网络顺着原来的速度外推，之后交给 GapHold"""
    g, out, good, vel, age = GapHold(), [], None, None, 0.0
    for t in range(len(q)):
        if lost[t]:
            age += .02; x = add(x, vel)
        else:
            age = 0.0; vel = diff(q[t], good) if good is not None and t and not lost[t - 1] else np.zeros(35); x = good = q[t]
        out.append(g.step(x, .01 + age))
    return np.stack(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("--lib", required=True); ap.add_argument("--out", required=True); ap.add_argument("--robot", default=os.path.join(R, "robot", "g1.json")); ap.add_argument("--n", type=int, default=500); ap.add_argument("--seed", type=int, default=0); a = ap.parse_args()
    if os.path.exists(a.out):
        raise SystemExit(f"{a.out} 已经有了：换个名字或先挪走")
    import mujoco
    stall = json.load(open(a.robot, encoding="utf-8"))["stall"]; files = sorted(glob.glob(os.path.join(os.path.abspath(a.lib), "*.npz"))); assert files, f"{a.lib} 是空的"; rng = np.random.default_rng(a.seed); m = mujoco.MjModel.from_xml_path(XML); d = mujoco.MjData(m); feet = [m.body(s + "_ankle_roll_link").id for s in ("left", "right")]
    if os.path.exists(a.out + ".part"):
        os.rename(a.out + ".part", a.out + f".part_old_{int(time.time())}")
    os.makedirs(a.out + ".part"); high = total = 0
    for f in files[:: max(1, len(files) // 1500)]:                                      # 抽约 1500 段数高抬腿
        q = np.load(f)["joint_pos"][::5]; total += len(q)
        for x in q:
            d.qpos[:] = 0; d.qpos[3] = 1; d.qpos[7:36] = x; mujoco.mj_kinematics(m, d); high += abs(d.xpos[feet[0]][2] - d.xpos[feet[1]][2]) > .2
    pool = [f for f in files if not os.path.basename(f).startswith(("near", "stall"))]; n = drop = 0; sec = lost_s = 0.0; most = 0.0; info = []
    while n < a.n:
        f = pool[int(rng.integers(len(pool)))]; z = np.load(f); q = z["joint_pos"]; T = len(q); drop += 1
        if drop > 60 * a.n:
            raise SystemExit(f"!! 只找到 {n} 段在动的片段：先别训，把这行发给我")
        if T < 300:
            continue
        k = min(T, int(rng.integers(300, 601))); s = int(rng.integers(0, T - k + 1)); X = np.concatenate((z["body_pos_w"][s: s + k, 0], z["body_quat_w"][s: s + k, 0], q[s: s + k]), 1).astype(float)
        if np.sqrt((np.diff(X[:, 7:19], axis=0) ** 2).mean()) * FPS < .25:              # 腿基本不动的不要
            continue
        lost = pattern(stall, k, rng); Y = apply(X, lost); o = f"stall__{n:04d}__{os.path.basename(f)[:-4]}"[:180]; np.savez(os.path.join(a.out + ".part", o + ".npz"), fps=np.array([float(FPS)]), joint_pos=Y[:, 7:].astype(np.float32), body_pos_w=Y[:, None, :3].astype(np.float32), body_quat_w=Y[:, None, 3:7].astype(np.float32)); n += 1; sec += k / FPS; lost_s += lost.sum() / FPS; most = max(most, np.abs(np.diff(Y[:, 7:], axis=0)).max() * FPS); info.append(dict(name=o, start=s, frames=k, lost=int(lost.sum())))
    for f in files:
        os.symlink(os.path.realpath(f), os.path.join(a.out + ".part", os.path.basename(f)))
    json.dump(info, open(a.out + ".json", "w"), ensure_ascii=False, indent=0); os.rename(a.out + ".part", a.out)
    print(f"断流片段 {n} 段 {sec / 3600:.2f} 小时，其中断流 {lost_s:.0f} 秒，关节最快 {most:.0f} rad/s；新库 {len(files) + n} 段：{a.out}\n库里两脚高度差 20 厘米以上的拍占 {100 * high / total:.2f}%", flush=True)


if __name__ == "__main__":
    main()
