#!/usr/bin/env python3
"""手穿进身体（或陷地）的片段按橡胶手重解时用的两步。由 tools/hand_collision_fix.sh 调用。

    list  --csv roto_check.csv --out DIR DATASET...      按核对结果给每个数据集写一份要重解的清单 DIR/<数据集>.txt（motions 下的相对路径）
    pick  DATASET SOLVED LIST --out DIR                  验收重解的结果，合格的写成只含这些片段的小数据集 DIR/<数据集>（30 帧/秒，就是 roto 解出来的那些帧，不再插值）
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from rubber_hand_fix import interp
from to_partymimic import G1_JOINTS, ROOT

MM = 5.0                                                                       # 自碰撞、陷地超过这么多毫米就重解，和 check_roto_full.py 的界线一样
MAX = dict(leg=20.0, root=40.0, wrist=150.0)                                   # 重解后腿腰最多变多少度、根最多动多少 mm、手臂关节最多变多少度：再多就不是“把手挪开”了
ex = lambda p: os.path.abspath(os.path.expanduser(p))


def make_lists(a, printer=print):
    want = {}
    for r in csv.DictReader(open(ex(a.csv), encoding="utf-8")):
        if r["key"].startswith("原版") or not r["coll"]:
            continue
        if float(r["coll"]) > MM or float(r["pen"]) > MM:
            want[r["key"]] = float(r["sec"])
    os.makedirs(ex(a.out), exist_ok=True); n = 0
    for ds in a.dataset:
        ds = ex(ds); g = os.path.basename(ds); m = json.load(open(os.path.join(ds, "manifest.json"), encoding="utf-8")); root = os.path.join(ds, m.get("motions_subdir", "motions")); L = []
        for d, _, fs in os.walk(root, followlinks=True):
            for f in fs:
                k = os.path.normpath(os.path.join(os.path.relpath(d, root), f))[:-4]
                if f.endswith(".npz") and f"{g}__{k.replace('/', '__')}" in want:
                    L.append(k)
        with open(os.path.join(ex(a.out), g + ".txt"), "w", encoding="utf-8") as fo:
            fo.write("".join(k + "\n" for k in sorted(L)))
        n += len(L); printer(f"  {g}: {len(L)} 段")
    printer(f"要重解 {n} 段，共 {sum(want.values()) / 3600:.1f} 小时动作")
    if n != len(want):
        raise SystemExit(f"!! 核对结果里有 {len(want)} 段，只找到 {n} 段的来源")


def judge(old, new):
    """(T, 36) × 2 → 不合格的原因；"" 表示合格"""
    leg, arm, root = float(np.degrees(np.abs(new[:, 7:22] - old[:, 7:22])).max()), float(np.degrees(np.abs(new[:, 22:] - old[:, 22:])).max()), float(1000 * np.abs(new[:, :3] - old[:, :3]).max())
    if not np.isfinite(new).all():
        return "有坏值", (leg, arm, root)
    return ("" if leg <= MAX["leg"] and root <= MAX["root"] and arm <= MAX["wrist"] else f"变化太大：腿腰 {leg:.0f}°，手臂 {arm:.0f}°，根 {root:.0f} mm"), (leg, arm, root)


def pick(a, printer=print):
    ds = ex(a.dataset); g = os.path.basename(ds); out = os.path.join(ex(a.out), g); m = json.load(open(os.path.join(ds, "manifest.json"), encoding="utf-8")); names = list(m["qpos_names"]); order = [names.index(n) for n in ROOT + G1_JOINTS]; dt = float(m["timestep"]); sub = m.get("motions_subdir", "motions")
    if os.path.exists(out):
        raise SystemExit(f"{out} 已经存在：把它改名后重跑")
    log = {}
    for ln in open(os.path.join(ex(a.solved), g + "_clean.jsonl"), encoding="utf-8"):
        r = json.loads(ln); log[r["name"]] = r
    os.makedirs(os.path.join(out, "motions")); json.dump(dict(timestep=1 / 30, qpos_names=list(ROOT + G1_JOINTS), motions_subdir="motions"), open(os.path.join(out, "manifest.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1); bad, S = [], []
    for k in (x.strip() for x in open(ex(a.list), encoding="utf-8")):
        if not k:
            continue
        flat = k.replace("/", "__"); r = log.get(f"{g}__{flat}", {}); f = os.path.join(ex(a.solved), g, flat + ".npz")
        if r.get("status", "ok") != "ok" or not os.path.exists(f):
            bad.append((k, "没解出来：" + str(r.get("error", r.get("status", "没有记录"))))); continue
        z = np.load(f, allow_pickle=True); jn = [str(x) for x in z["joint_names"]][-29:]; q = z["qpos"].astype(float)[:, list(range(7)) + [7 + jn.index(n) for n in G1_JOINTS]]; o = np.load(os.path.join(ds, sub, k + ".npz"))["qpos"].astype(float)[:, order]
        if abs(float(z["fps"]) - 30) > 1e-6 or abs((len(o) - 1) * dt - (len(q) - 1) / 30) > 0.06:
            bad.append((k, "帧率或时长不对")); continue
        t = np.arange(len(q)) / 30; w, s = judge(interp(o, np.arange(len(o)) * dt, np.minimum(t, (len(o) - 1) * dt)), q)
        if w:
            bad.append((k, w)); continue
        S.append(s); p = os.path.join(out, "motions", k + ".npz"); os.makedirs(os.path.dirname(p), exist_ok=True); np.savez(p, qpos=q.astype(np.float32))
    with open(out + "_rejected.txt", "w", encoding="utf-8") as fo:
        fo.write("".join(f"{g}__{k.replace('/', '__')}\t{w}\n" for k, w in bad))
    printer(f"  {g}: 合格 {len(S)} 段，不合格、保持原样 {len(bad)} 段" + ("；每段最大变化（中位 / 最大）：腿腰 {:.1f} / {:.1f}°，手臂 {:.1f} / {:.1f}°，根 {:.1f} / {:.1f} mm".format(*(f(np.array(S)[:, i]) for i in range(3) for f in (np.median, np.max))) if S else ""))
    return len(S), bad


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); sp = ap.add_subparsers(dest="cmd", required=True)
    a = sp.add_parser("list"); a.add_argument("dataset", nargs="+"); a.add_argument("--csv", required=True); a.add_argument("--out", required=True)
    a = sp.add_parser("pick"); a.add_argument("dataset"); a.add_argument("solved"); a.add_argument("list"); a.add_argument("--out", required=True)
    a = ap.parse_args(argv); return make_lists(a) if a.cmd == "list" else pick(a)


if __name__ == "__main__":
    main()
