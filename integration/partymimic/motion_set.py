#!/usr/bin/env python3
"""统一动作集：所有来源同一份 roto 结果、同一套挑选规则、同一份考题，出一张总表；策略和动作转换网络（v7 的后续）都从这张表里取。

    python integration/partymimic/motion_set.py --roto ~/roto_full_v2 --base <有拼接片段的库> [--fixed <拼接片段过完 roto 的目录>] [--pairs ~/roto_pairs_v7] --out ~/motion_set
在下载服务器上跑（tools/build_motion_set.sh），只要 numpy、scipy、mujoco：用 roto 自己的 Python 就行。

输入  roto_full_v2：BONES-SEED、100STYLE、LAFAN1、武术、跪爬、地面、PICO、AMASS、极限动作……，已经全部由 roto 修正（关节范围、速度、不进地、不自碰撞、手按橡胶手）。
      base 里我们自己拼的片段：换手臂（arms_*）、一字步和交叉步（line、cross）要再过一遍 roto（tools/roto_mix.sh → --fixed）；断流（stall）是照实时程序的样子做的，原样保留；
      “跑步”“两脚很近”是从原片段里再切一遍，大集合里原片段都在，不重复放。
规则（每段都一样）
    考题      留着考试的，它的镜像，同一个人同一动作的其他次，同一段动作在别的数据集里的拷贝：两边都不用
    太短      不到 0.6 秒：都不用
    镜像      _M 结尾的：策略不用（不是新动作，训练里另有左右翻转，留着时间和显存翻倍）；转换网络可以用
    要道具    坐椅子、上台阶、靠墙扶桌子（terrain_infer.py，取自 PartyMimic，只看几何，不跑仿真）：策略不用（平地上没有东西托着，做不出来）；转换网络可以用
              只查 BONES、100STYLE、LAFAN1；名字是跪、爬、蹲、倒地的不判“坐”（单膝跪会被误当成坐）
    只有机器人动作的（武术、跪爬、地面、PICO、AMASS……）：两边都用；转换网络要的人体点由反推网络补（tools/retarget_all.sh 第 8 步）。我们自己拼的片段是从同一批动作里拼出来的，只给策略
输出  <out>/policy/ 链接目录，直接给 --motion_dir；<out>/table.csv 总表；<out>/lists/{policy,retarget,exam}.txt；<out>/README.md 前后对比
只建链接，不改、不删任何原文件；<out> 已经存在就停下。
"""
import argparse
import collections
import csv
import os
import re
import sys
from multiprocessing import Pool

import numpy as np

TITLES = dict(roto_bones_seed_sym="BONES-SEED", roto_100style="100STYLE", roto_lafan1="LAFAN1", roto_kungfu="KungfuAthlete", roto_kneel_crawl="跪爬", roto_ground_motions="地面动作", roto_real_pico="PICO 录制", roto_amass_hard="AMASS 难动作",
              roto_xtreme="XtremeMotion", roto_extreme_demo="极限动作", roto_extreme_motions="极限动作 2", roto_high_dynamic_sequences="高动态", arms_up="拼：举手走", arms_mix="拼：手臂做别的", line="拼：一字步", cross="拼：交叉步", stall="拼：断流")
PROPS = {"roto_bones_seed_sym", "roto_100style", "roto_lafan1"}
PASTED = ("arms_up", "arms_mix", "line", "cross"); SAME = ("near", "run"); LOW = re.compile("kneel|crawl|prone|all_fours|crouch|squat|ground|fall", re.I); SHORT = 0.6


def tails(k):
    """一段动作在不同数据集里的共同名字：去掉“剪过”和镜像的标记，取末尾两节以上的各种后缀；BONES 的“第几次”去掉（同一个人同一动作的其他次算同一个）"""
    k = re.sub(r"__cut\d+$", "", k); k = k[:-2] if k.endswith("_M") else k; p = k.split("__")[1:]; out = {"__".join(p[i:]) for i in range(max(1, len(p) - 1))}
    if len(p) >= 2 and re.fullmatch(r"A\d+", p[-1]) and re.search(r"_\d{3}$", p[-2]):
        out |= {"__".join(p[i:-2] + [p[-2][:-4], p[-1]]) for i in range(len(p) - 1)}
    return out


def stat(f):
    """时长；快走和跑、跑、腾空各多少秒；腾空几次；最高抬脚用不到，不算（和 2026-12-30 数库时同一套算法）"""
    try:
        z = np.load(f, allow_pickle=False); p = z["body_pos_w"]; p = (p[:, 0] if p.ndim == 3 else p).astype(float); fps = float(np.ravel(z["fps"])[0]); n = len(p)
        if n < 5 or not np.isfinite(p).all() or not np.isfinite(z["joint_pos"]).all():
            return f, None, "坏值" if n >= 5 else "不到 0.6 秒"
        k = np.ones(3) / 3; v = np.gradient(p, axis=0) * fps; w = min(25, n); sp = np.convolve(np.linalg.norm(v[:, :2], axis=1), np.ones(w) / w, "same"); vz = np.convolve(v[:, 2], k, "same"); az = np.convolve(np.gradient(vz) * fps, k, "same")
        fall = (az < -6) & (p[:, 2] > 0.55); e = np.flatnonzero(np.diff(np.r_[0, fall, 0])); r = [b - a for a, b in zip(e[::2], e[1::2]) if b - a >= 5]
        return f, n / fps, (sp > 1.5).sum() / fps, (sp > 2.5).sum() / fps, sum(r) / fps, len(r)
    except Exception as x:
        return f, None, "读不了：" + repr(x)[:80]


def init_prop(d):
    import terrain_infer as T
    T._init("g1mj", d); T._LOAD = T.load_npz


def prop(f):
    import terrain_infer as T
    try:
        r = T.one(f)[1]; k = os.path.basename(f)[:-4]
        if r is None:
            return f, ""
        w = r["kinds"] or ["没有东西托着"]
        if r["seat_s"] > 0 and LOW.search(k):
            return f, ""
        return f, "/".join(w)
    except Exception as x:
        return f, "查不了：" + repr(x)[:80]


def summary(R):
    t = sum(r["秒"] for r in R); return dict(n=len(R), h=t / 3600, fast=sum(r["快走和跑"] for r in R) / 60, run=sum(r["跑"] for r in R) / 60, air=sum(r["腾空"] for r in R) / 60, jumps=sum(r["腾空次数"] for r in R))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("--roto", required=True); ap.add_argument("--base", required=True); ap.add_argument("--fixed", default=None); ap.add_argument("--pairs", default=None, help="v7 的配对目录：顺便对一下两边差多少"); ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) // 3)); ap.add_argument("--max_hours", type=float, default=230.0, help="策略用的超过这么多小时就把平缓的动作均匀地少取（显存）"); a = ap.parse_args(argv)
    ex = lambda x: os.path.abspath(os.path.expanduser(x)); roto, base, out = ex(a.roto), ex(a.base), ex(a.out); say = lambda *x: print(*x, flush=True)
    names = lambda d: {f[:-4] for f in os.listdir(d) if f.endswith(".npz")}; lines = lambda n: [x.split("\t")[0].strip() for x in open(os.path.join(roto, "lists", n + ".txt"), encoding="utf-8") if x.strip()]
    if os.path.exists(out) or os.path.exists(out + ".part"):
        raise SystemExit(f"!! {out} 或 {out}.part 已经存在：不覆盖。要重做就先把它改名")
    every, hold, have = lines("all"), set(lines("holdout")) | {x.split("\t")[0].strip() for x in open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "holdout.txt"), encoding="utf-8") if x.strip()}, names(os.path.join(roto, "clips")); miss = [k for k in every if k not in have]; say(f"过完 roto 的动作：清单 {len(every)} 段，这台机器上有 {len(every) - len(miss)} 段")
    if len(miss) > 0.01 * len(every):
        raise SystemExit(f"!! 少了 {len(miss)} 段（例如 {miss[0]}）：这台机器上没有完整的动作。先别训，把上面这几行发给我")
    ban = set().union(*(tails(h) for h in hold)) if hold else set(); old = names(base); T = collections.OrderedDict()
    for k in every:
        if k in have:
            T[k] = dict(名字=k, 来源=k.split("__")[0], 文件=os.path.join(roto, "clips", k + ".npz"), 考题=k in hold or bool(tails(k) & ban), 镜像=k.endswith("_M"), 要道具="", 不用="")
    fixed = names(ex(a.fixed)) if a.fixed else None; lost = 0
    for k in sorted(old):
        s = k.split("__")[0]
        if s == "stall" or (s in PASTED and (fixed is None or k in fixed)):
            T[k] = dict(名字=k, 来源=s, 文件=os.path.join(ex(a.fixed) if s in PASTED and fixed is not None else base, k + ".npz"), 考题=False, 镜像=False, 要道具="", 不用="")
        elif s in PASTED:
            lost += 1
        elif s not in SAME and k not in T:                                     # 库里有、整理好的动作里没有：不丢，照样收
            T[k] = dict(名字=k, 来源=s, 文件=os.path.join(base, k + ".npz"), 考题=False, 镜像=k.endswith("_M"), 要道具="", 不用="")
    if fixed is None and any(r["来源"] in PASTED for r in T.values()):
        say("注意：拼接的片段没有过 roto（没有给 --fixed），这次先按原样放进来")
    rows = list(T.values()); say(f"查时长、跑、跳……（{len(T)} 段，{a.workers} 个进程）")
    with Pool(a.workers) as p:
        for t, r in zip(rows, p.imap(stat, [r["文件"] for r in rows], chunksize=64)):
            if r[1] is None:
                t.update(秒=0.0, 快走和跑=0.0, 跑=0.0, 腾空=0.0, 腾空次数=0, 不用=r[2])
            else:
                t.update(秒=r[1], 快走和跑=r[2], 跑=r[3], 腾空=r[4], 腾空次数=r[5], 不用="不到 0.6 秒" if r[1] < SHORT else "")
    ask = [r for r in rows if not r["不用"] and not r["考题"] and not r["镜像"] and r["来源"] in PROPS]; say(f"查要不要道具……（{len(ask)} 段）")
    init_prop(os.path.join(roto, "clips"))                                       # 先在这里试一次：环境不对就直接报错，不让子进程反复重启
    with Pool(a.workers, init_prop, (os.path.join(roto, "clips"),)) as p:
        for r, (_, w) in zip(ask, p.imap(prop, [r["文件"] for r in ask], chunksize=32)):
            r["要道具"] = w
    for r in rows:                                                             # 镜像跟着原片段走
        if r["镜像"] and r["名字"][:-2] in T:
            r["要道具"] = T[r["名字"][:-2]]["要道具"]
        ok = not r["不用"] and not r["考题"]; r["转换网络用"] = ok and r["来源"].startswith("roto_"); r["策略用"] = ok and not r["镜像"] and not r["要道具"]
    P = [r for r in rows if r["策略用"]]; t = sum(r["秒"] for r in P); room = a.max_hours * 3600
    if t > room:                                                               # 有腾空、有跑的、拼接的、量少的来源全留，其余均匀地少取
        rest = [r for r in P if r["来源"] in ("roto_bones_seed_sym", "roto_100style") and not (r["腾空"] > 0 or r["跑"] > 0.5)]; share = max(0.0, 1 - (t - room) / max(sum(r["秒"] for r in rest), 1e-9))
        for i, r in enumerate(rest):
            if int((i + 1) * share) == int(i * share):
                r["策略用"] = False; r["不用"] = "策略：超过时长上限，均匀少取"
        P = [r for r in rows if r["策略用"]]
    os.makedirs(os.path.join(out + ".part", "policy")); os.makedirs(os.path.join(out + ".part", "lists"))
    for r in P:
        os.symlink(os.path.realpath(r["文件"]), os.path.join(out + ".part", "policy", r["名字"] + ".npz"))
    for n, R in (("policy", P), ("retarget", [r for r in rows if r["转换网络用"]]), ("exam", [r for r in rows if r["考题"]])):
        open(os.path.join(out + ".part", "lists", n + ".txt"), "w", encoding="utf-8").write("".join(r["名字"] + "\n" for r in R))
    C = ["名字", "来源", "秒", "快走和跑", "跑", "腾空", "腾空次数", "考题", "镜像", "要道具", "策略用", "转换网络用", "不用"]
    with open(os.path.join(out + ".part", "table.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(C); w.writerows([[f"{r[c]:.2f}" if isinstance(r[c], float) else int(r[c]) if isinstance(r[c], bool) else r[c] for c in C] for r in rows])
    if a.pairs and os.path.isdir(ex(a.pairs)):
        q = set().union(*(names(os.path.join(ex(a.pairs), d)) for d in os.listdir(ex(a.pairs)) if os.path.isdir(os.path.join(ex(a.pairs), d))), set()); R = {r["名字"].split("__", 1)[1] for r in rows if r["转换网络用"]}; E = {r["名字"].split("__", 1)[1] for r in rows if r["考题"]}
        say(f"和 v7 的配对比：v7 用了 {len(q)} 段；名单里转换网络用的 {len(R)} 段，其中 v7 已经用过 {len(R & q)} 段、没用过 {len(R - q)} 段；考题在 v7 的配对里 {len(E & q)} 段（下一版转换网络要拿掉）")
    say("数现在的库，好做对比……")
    with Pool(a.workers) as p:
        A = [dict(秒=r[1], 快走和跑=r[2], 跑=r[3], 腾空=r[4], 腾空次数=r[5]) for r in p.imap_unordered(stat, [os.path.join(base, k + ".npz") for k in sorted(old)], chunksize=64) if r[1]]
    s, u, v = summary(A), summary(P), summary([r for r in rows if r["转换网络用"]]); L = ["| | 现在策略的库 | 统一动作集：策略用 | 倍数 | 统一动作集：转换网络用 |", "|---|---|---|---|---|"]
    for n, k, d in (("段数", "n", 0), ("小时", "h", 1), ("快走和跑（>1.5 m/s）分钟", "fast", 1), ("跑（>2.5 m/s）分钟", "run", 1), ("双脚腾空 分钟", "air", 1), ("腾空次数", "jumps", 0)):
        L.append(f"| {n} | {s[k]:.{d}f} | {u[k]:.{d}f} | {u[k] / max(s[k], 1e-9):.1f} | {v[k]:.{d}f} |")
    c0, c1, c2 = collections.Counter(k.split("__")[0] for k in old), collections.Counter(r["来源"] for r in P), collections.Counter(r["来源"] for r in rows if r["转换网络用"]); al = sorted(set(c0) | set(c1) | set(c2), key=lambda k: -(c1[k] + c2[k]))
    L += ["", "| 来源 | 现在策略的库 | 策略用 | 转换网络用 |", "|---|---|---|---|"] + [f"| {TITLES.get(k, {'near': '再切：两脚很近', 'run': '再切：跑步'}.get(k, k))} | {c0[k]} | {c1[k]} | {c2[k]} |" for k in al]
    why = collections.Counter("考题" if r["考题"] else r["不用"].split("：")[0] if r["不用"] and not r["不用"].startswith("策略") else "镜像" if r["镜像"] else "要道具" if r["要道具"] else "超过时长上限" for r in rows if not r["策略用"])
    L += ["", "策略没用的：" + "，".join(f"{k} {n}" for k, n in why.most_common()) + (f"，拼接的 roto 没解好 {lost}" if lost else ""), f"策略用的约 {u['h'] * 0.18:.1f} 百万帧，显存里大约 {u['h'] * 180000 * 450 / 2**30:.0f} GB" + ("（超过 20 百万帧，训练程序自动用省显存的存法）" if u["h"] * 0.18 > 20 else "")]
    open(os.path.join(out + ".part", "README.md"), "w", encoding="utf-8").write("# 统一动作集\n\n" + "\n".join(L) + "\n\n各来源有各自的许可：只供自己训练，不要再分发。\n"); os.rename(out + ".part", out); say("\n".join(L)); say(f"总表 {out}/table.csv")


if __name__ == "__main__":
    main()
