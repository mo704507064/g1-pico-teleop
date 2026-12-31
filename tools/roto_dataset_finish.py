#!/usr/bin/env python3
"""完整 roto 数据集的收尾：逐段体检、分清单、写说明。由 tools/build_roto_dataset.sh 调用；只写 --out 里的 lists/、clips.csv、README.md，不改动作文件。

    python3 tools/roto_dataset_finish.py --out ~/roto_full --bones-list bones_seed_div10k.txt --holdout integration/partymimic/holdout.txt [--unsolved unsolved.txt]

体检（每段）：有没有坏值、四元数是否归一、关节超限、碰撞体陷地超过 2 cm 的时间、关节速度和电机上限的比、骨盆低于 0.55 m 的时间占比。
清单（每行一个 clips/ 里的名字，不带 .npz）：
    all.txt       体检通过的全部片段
    t3.txt        和 PartyMimic 官方库同样的构成：BONES 的一万段清单 + LAFAN1 + 跪爬 + 武术 + 极限动作
    t4.txt        t3 + 其余的低姿态片段（骨盆低于 0.55 m 的时间不少于 30%）+ 地面、真实 PICO、AMASS 难动作
    low.txt       全部低姿态片段
    holdout.txt   留着考试的片段（连同镜像），不在 t3、t4 里
    excluded.txt  体检没通过或 roto 没解好的，和原因；不在任何训练清单里
"""
import argparse
import csv
import os
import sys
from collections import OrderedDict
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import check_party_motions as CP
from to_partymimic import read_list

OFFICIAL = ("roto_lafan1", "roto_kneel_crawl", "roto_kungfu", "roto_xtreme"); EXTRA = ("roto_ground_motions", "roto_real_pico", "roto_amass_hard")
TITLES = dict(roto_bones_seed_sym="BONES-SEED", roto_100style="100STYLE", roto_lafan1="LAFAN1", roto_kneel_crawl="PartyMimic 跪爬", roto_kungfu="KungfuAthlete", roto_xtreme="XtremeMotion", roto_ground_motions="ground-motions",
              roto_real_pico="real-pico", roto_amass_hard="AMASS 难动作", roto_extreme_demo="extreme-demo", roto_extreme_motions="extreme-motions", roto_high_dynamic_sequences="high-dynamic-sequences")


def one(f):
    r = CP.one((f, os.path.basename(f)[:-4], None, None))
    if "err" in r:
        return r
    z = np.load(f); q = z["body_quat_w"][:, 0]; h = z["body_pos_w"][:, 0, 2]; ok = all(np.isfinite(z[k]).all() for k in ("joint_pos", "body_pos_w", "body_quat_w"))
    r.update(low=float((h < 0.55).mean()), frames=len(h), finite=bool(ok), quat=float(np.abs(np.linalg.norm(q, axis=1) - 1).max()), fps=float(np.ravel(z["fps"])[0]), jump=float(np.abs(np.diff(z["joint_pos"], axis=0)).max()) if len(h) > 1 else 0.0)
    return r


def reason(r, unsolved):
    """不能用于训练的原因；"" 表示通过"""
    if "err" in r:
        return "读不了：" + r["err"]
    if not r["finite"] or r["quat"] > 1e-3 or abs(r["fps"] - 50) > 1e-6:
        return "坏值、四元数或帧率不对"
    if r["key"] in unsolved:
        return "roto 没解好"
    if r["frames"] < 25:
        return "不到 0.5 秒"
    if r["deep"] > 0.03:
        return f"陷地超过 2 cm 的时间 {100 * r['deep']:.0f}%（{r['part']}）"
    if r["over"] > 1.0:
        return f"关节超限 {r['over']:.1f}°"
    return f"关节速度是电机上限的 {100 * r['speed']:.0f}%" if r["speed"] > 1.5 else ""


def main(argv=None, printer=print):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("--out", required=True); ap.add_argument("--bones-list", required=True); ap.add_argument("--holdout", required=True); ap.add_argument("--unsolved", default=None)
    ap.add_argument("--workers", type=int, default=32); ap.add_argument("--xml", default=os.path.join(HERE, "..", "assets", "g1_train_collision.xml")); ap.add_argument("--commit", default=""); a = ap.parse_args(argv); ex = lambda x: os.path.abspath(os.path.expanduser(x)); out = ex(a.out)
    clips = os.path.join(out, "clips"); fs = sorted(os.path.join(clips, f) for f in os.listdir(clips) if f.endswith(".npz")); lines = lambda p: {x.split("\t")[0].strip() for x in open(ex(p), encoding="utf-8") if x.strip() and not x.startswith("#")}
    ten = {"roto_bones_seed_sym__" + k.replace("/", "__") for k in read_list(a.bones_list)}; hold = lines(a.holdout); unsolved = lines(a.unsolved) if a.unsolved and os.path.exists(ex(a.unsolved)) else set()
    if a.workers > 1:
        with Pool(a.workers, CP.init, (ex(a.xml),)) as p:
            R = p.map(one, fs, chunksize=16)
    else:
        CP.init(ex(a.xml)); R = [one(f) for f in fs]
    L = OrderedDict((k, []) for k in ("all", "t3", "t4", "low", "holdout", "excluded")); G = OrderedDict()
    for r in R:
        k = r["key"]; g = k.split("__")[0]; w = reason(r, unsolved); r["why"] = w; h = (k[:-2] if k.endswith("_M") else k) in hold; s = G.setdefault(g, dict(n=0, sec=0.0, bad=0, low=0, t3=0, t4=0)); s["n"] += 1
        if w:
            s["bad"] += 1; L["excluded"].append(f"{k}\t{w}"); continue
        s["sec"] += r["sec"]; L["all"].append(k); low = r["low"] >= 0.30
        if low:
            L["low"].append(k); s["low"] += 1
        if h:
            L["holdout"].append(k); continue
        t3 = g in OFFICIAL or k in ten; t4 = t3 or low or g in EXTRA
        if t3:
            L["t3"].append(k); s["t3"] += 1
        if t4:
            L["t4"].append(k); s["t4"] += 1
    os.makedirs(os.path.join(out, "lists"), exist_ok=True)
    for k, v in L.items():
        with open(os.path.join(out, "lists", k + ".txt"), "w", encoding="utf-8") as fo:
            fo.write("".join(x + "\n" for x in v))
    with open(os.path.join(out, "clips.csv"), "w", newline="", encoding="utf-8") as fo:
        c = csv.writer(fo); c.writerow("名字 数据集 秒 低姿态占比 最低点mm 陷地占比 最快占电机上限 没用的原因".split())
        for r in R:
            c.writerow([r["key"], r["key"].split("__")[0]] + (["", "", "", "", "", r["why"]] if "err" in r else [f"{r['sec']:.2f}", f"{r['low']:.3f}", f"{1000 * r['worst']:.0f}", f"{r['deep']:.4f}", f"{r['speed']:.2f}", r["why"]]))
    T = ["| 来源 | 段数 | 可用 | 可用时长（小时） | 低姿态段 | T3 用 | T4 用 |", "|---|---|---|---|---|---|---|"]
    row = lambda t, s: f"| {t} | {s['n']} | {s['n'] - s['bad']} | {s['sec'] / 3600:.2f} | {s['low']} | {s['t3']} | {s['t4']} |"
    T += [row(TITLES.get(g, g), s) for g, s in sorted(G.items(), key=lambda x: -x[1]["n"])] + [row("合计", {k: sum(s[k] for s in G.values()) for k in ("n", "bad", "sec", "low", "t3", "t4")})]
    miss = [TITLES[g] for g in TITLES if g not in G]; why = {}
    for x in L["excluded"]:
        w = x.split("\t")[1].split("（")[0].split("：")[0].rstrip("0123456789.%° "); why[w] = why.get(w, 0) + 1
    with open(os.path.join(out, "README.md"), "w", encoding="utf-8") as fo:
        fo.write("# G1 完整 roto 动作集\n\n全部片段都经过 roto（几何约束：关节范围、速度、地面、自碰撞），手按 G1 橡胶手，手臂的错误解已修。50 Hz，可直接给 PartyMimic 用。\n\n"
                 "`clips/<数据集>__<名字>.npz`：fps、joint_pos (T, 29)、body_pos_w (T, 1, 3)、body_quat_w (T, 1, 4，wxyz)，刚体是骨盆。\n`lists/`：all、t3、t4、low、holdout、excluded（见 tools/roto_dataset_finish.py 开头）。`lib_t3/`、`lib_t4/`：按清单做的链接目录，直接给 `--motion_dir`。\n\n"
                 + "\n".join(T) + "\n\n" + (f"没有找到、这次没并入：{'、'.join(miss)}\n\n" if miss else "") + f"没用的 {len(L['excluded'])} 段：" + ("；".join(f"{k} {v}" for k, v in sorted(why.items(), key=lambda x: -x[1])) or "没有") + f"\n\n生成代码版本：{a.commit}\n\n"
                 "roto 只保证几何约束，不保证动力学可行；六个小数据集和跪爬、武术、极限动作是从已有的 G1 动作重解的，不是从真人动作重定向的。各来源有各自的许可，本数据集只供自己训练，不要再分发。\n")
    printer("\n".join(T)); printer(f"留着考试的 {len(L['holdout'])} 段；没用的 {len(L['excluded'])} 段：" + ("；".join(f"{k} {v}" for k, v in sorted(why.items(), key=lambda x: -x[1])) or "没有"))
    if miss:
        printer("没有找到、这次没并入：" + "、".join(miss))
    return L, G


if __name__ == "__main__":
    main()
