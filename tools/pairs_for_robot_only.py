#!/usr/bin/env python3
"""只有机器人动作的来源（武术、跪爬、地面、PICO、AMASS、极限、高动态、Xtreme）：把新解好的动作整理成数据集，好给它们反推人体点、做转换网络的配对。由 tools/retarget_all.sh 调用。

    python tools/pairs_for_robot_only.py --list ~/motion_set/lists/retarget.txt --clips ~/roto_full_v3/clips --out OUT
OUT/<来源>/{manifest.json, motions/<名字>.npz}（50 帧/秒，实际时间）。有真人数据的（BONES-SEED、LAFAN1、100STYLE）不在这里。最后打印一行目录名。
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from to_partymimic import G1_JOINTS, ROOT

HUMAN = ("roto_bones_seed_sym", "roto_lafan1", "roto_100style")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); [ap.add_argument("--" + n, required=True) for n in ("list", "clips", "out")]; a = ap.parse_args(argv); G = {}
    for k in (x.strip() for x in open(a.list, encoding="utf-8") if x.strip()):
        s, _, r = k.partition("__")
        if s not in HUMAN:
            G.setdefault(s, []).append((k, r))
    for s, ks in sorted(G.items()):
        d = os.path.join(a.out, s, "motions"); os.makedirs(d)
        for k, r in ks:
            z = np.load(os.path.join(a.clips, k + ".npz")); np.savez(os.path.join(d, r + ".npz"), qpos=np.concatenate((z["body_pos_w"][:, 0], z["body_quat_w"][:, 0], z["joint_pos"]), 1).astype(np.float32))
        json.dump(dict(name=s, timestep=0.02, fps=50.0, qpos_names=ROOT + G1_JOINTS, motions_subdir="motions", num_motions=len(ks)), open(os.path.join(a.out, s, "manifest.json"), "w", encoding="utf-8"))
    print(" ".join(sorted(G)))


if __name__ == "__main__":
    main()
