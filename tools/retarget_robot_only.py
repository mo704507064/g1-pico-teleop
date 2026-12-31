#!/usr/bin/env python3
"""给 tools/retarget_all.sh 准备“只有机器人动作”的来源：每个来源一个目录，里面是没修过的原始动作（只建链接），名字和以前的成品（roto_full_v2）一样。

    python tools/retarget_robot_only.py --datasets ~/mimiclite_g1_roto/datasets --raw <raw_kungfu 等所在目录> --old ~/roto_full_v2/clips --bvh <BONES 的 BVH> --out OUT [--limit N]

只取以前成品里有的片段（以前已经按各来源的训练清单、有没有悬空挑过）。极限动作里有一批就是 BONES-SEED 的动作：BONES 有真人数据，从真人数据解，这里不重复。
"""
import argparse
import json
import os

SIX = ("ground-motions", "real-pico", "extreme-demo", "extreme-motions", "high-dynamic-sequences", "amass-hard")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); [ap.add_argument("--" + n, required=True) for n in ("datasets", "raw", "old", "bvh", "out")]; ap.add_argument("--limit", type=int, default=0); a = ap.parse_args(argv)
    have = {f[:-4] for f in os.listdir(a.old) if f.endswith(".npz")}; S = [("roto_" + n.replace("-", "_"), os.path.join(a.datasets, n), n + "__") for n in SIX] + [("roto_" + n, os.path.join(a.raw, "raw_" + n), "") for n in ("kungfu", "kneel_crawl", "xtreme")]
    for name, d, pre in S:
        m = os.path.join(d, "manifest.json"); old = {k for k in have if k.startswith(name + "__")}
        if not os.path.exists(m):
            print(f"   {name}：没有 {m}，跳过（以前 {len(old)} 段）"); continue
        M = json.load(open(m, encoding="utf-8")); root = os.path.join(d, M.get("motions_subdir", "motions")); F, same, extra = {}, 0, 0
        for r, _, fs in os.walk(root, followlinks=True):
            for f in fs:
                if not f.endswith(".npz"):
                    continue
                p = os.path.relpath(os.path.join(r, f), root)[:-4].split(os.sep); k = pre + "__".join(p)
                if len(p) >= 2 and os.path.exists(os.path.join(a.bvh, p[-2], p[-1] + ".bvh")):
                    same += 1
                elif f"{name}__{k}" not in have:
                    extra += 1
                else:
                    F[k] = os.path.join(r, f)
        lost = len(old - {f"{name}__{k}" for k in F}) - same; ks = sorted(F)
        if a.limit:
            ks = ks[:: max(1, len(ks) // a.limit)][: a.limit]
        if ks:
            o = os.path.join(a.out, name, "motions"); os.makedirs(o); [os.symlink(os.path.realpath(F[k]), os.path.join(o, k + ".npz")) for k in ks]
            json.dump({**{k: v for k, v in M.items() if k in ("timestep", "fps", "qpos_names")}, "name": name, "motions_subdir": "motions"}, open(os.path.join(a.out, name, "manifest.json"), "w", encoding="utf-8"))
        print(f"   {name}：原始动作取 {len(ks)} 段" + (f"；{same} 段是 BONES-SEED 的，从真人数据解" if same else "") + (f"；{extra} 段以前就没有选用" if extra else "") + (f"；以前有、原始动作里找不到的 {lost} 段" if lost > 0 else ""))


if __name__ == "__main__":
    main()
