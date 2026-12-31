#!/usr/bin/env python3
"""某几个关节在一批片段里的角度分布（度）：中位数、5% 和 95% 分位。用来看一个数据集的姿态有没有系统性的偏。只读，只需要 numpy。

    python3 tools/joint_stats.py DATASET [DATASET ...] --joints waist_pitch_joint left_knee_joint [--match walk] [--sample 200]

--match：只看路径里含这个字样的片段（不分大小写）。
"""
import argparse, glob, json, os
import numpy as np


def main(argv=None, printer=print):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("datasets", nargs="+"); ap.add_argument("--joints", nargs="+", required=True); ap.add_argument("--match", default=None)
    ap.add_argument("--sample", type=int, default=200); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv); rows = []
    for d in a.datasets:
        d = os.path.expanduser(d); man = json.load(open(os.path.join(d, "manifest.json"), encoding="utf-8"))
        mroot = os.path.join(d, man.get("motions_subdir", "motions")); names = list(man["qpos_names"])
        files = sorted(glob.glob(os.path.join(mroot, "**", "*.npz"), recursive=True))
        if a.match:
            files = [f for f in files if a.match.lower() in os.path.relpath(f, mroot).lower()]
        if len(files) > a.sample:
            files = [files[i] for i in sorted(np.random.default_rng(a.seed).permutation(len(files))[:a.sample])]
        if not files:
            printer(f"{os.path.basename(d)}: 没有符合的片段"); continue
        q = np.concatenate([np.load(f)["qpos"] for f in files])
        for j in a.joints:
            if j not in names:
                printer(f"{os.path.basename(d)}: 没有关节 {j}"); continue
            v = np.degrees(q[:, names.index(j)].astype(float)); rows.append((os.path.basename(d), j, float(np.median(v))))
            printer(f"{os.path.basename(d):<24}{len(files):>5} 段 {len(q):>8} 帧  {j:<28} 中位数 {np.median(v):+7.1f}  5% {np.percentile(v, 5):+7.1f}  95% {np.percentile(v, 95):+7.1f}")
    return rows


if __name__ == "__main__":
    main()
