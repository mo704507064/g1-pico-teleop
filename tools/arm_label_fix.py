#!/usr/bin/env python3
"""修 roto 数据集里手臂停在错误解上的标签（见 pico2g1/arm_fix.py）。由 tools/arm_label_fix.sh 依次调用；原数据集和原配对只读。

    fit   --pairs 目录... --mjcf X --out map.npz                         用没坏的帧学 roto 的手臂习惯，并在没参加学习的动作上核对
    fix   --dataset DS --pairs 目录... --map map.npz --mjcf X --out IN     找出坏的片段，修手臂，写成只含这些片段的数据集 IN（之后交给 roto_clean --warm-input 过一遍碰撞和地面约束），清单 IN_list.txt
    merge --dataset DS --solved DIR --list IN_list.txt --dest DEST        没改的片段用符号链接指向原文件，改过的写新文件
"""
import argparse
import glob
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(HERE, "..")]
import pico2g1.arm_fix as AF
import pico2g1.rotonet as RN
from to_partymimic import G1_JOINTS, ROOT

ex = lambda x: os.path.abspath(os.path.expanduser(x)); _G = {}


def init(mjcf, map_file=None, arms_may_differ=False):
    import pico2g1.train_rotonet as TR
    _G["am"] = AF.ArmModel(TR.load_kinematic_model(mjcf))
    _G["arms_may_differ"] = arms_may_differ                                   # 只用配对里的人体点，手臂以数据集的为准
    if map_file:
        _G["map"] = AF.ArmMap(np.load(map_file)["W"])


def human_at(z, n):
    """配对文件 → 机器人每一帧那个时刻的人体点；机器人比人多出来的末尾几帧用最后的人体点。"""
    P = z["P"].astype(float); th = np.arange(len(P)) * float(z["dt_h"]); return RN.interp_points(th, P, np.clip(np.arange(n) * float(z["dt_r"]), 0, th[-1] - 1e-6))


def real_human(z):
    """人体点是真人的（有脚踝核对值）；从机器人姿态反推出来的不能当依据"""
    return "ankle_check_mm" not in z.files or bool(np.isfinite(float(z["ankle_check_mm"])))


def pair_files(dirs):
    return {os.path.basename(f)[:-4]: f for d in dirs for f in sorted(glob.glob(os.path.join(ex(d), "*.npz")))}


def motion_name(stem):
    """同一个动作的不同遍、镜像、切段算一个，核对时整个留出"""
    s = stem[:-2] if stem.endswith("_M") else stem
    return s.split("__")[1].rsplit("_", 1)[0] if "__A" in s and len(s.split("__")) > 2 else s.rsplit("_p", 1)[0]


def _fit_one(f):
    z = np.load(f); q = z["qpos"].astype(float); k = np.arange(0, len(q), 4); am = _G["am"]
    if len(q) < 10 or not real_human(z):
        return None
    H = human_at(z, len(q))[k]; q = q[k]; R = am.torso(q); o = []
    for s in (0, 1):
        q4 = q[:, am.js[s]] * (AF.SGN if s else 1.0); X = am.human(H, R, s); u, v, _ = am.frames(q4); g = q4[:, 1] < np.radians(90); o.append(np.concatenate((X, u, v), 1)[g])
    return motion_name(os.path.basename(f)[:-4]), np.concatenate(o).astype(np.float32)


def fit(a):
    F = list(pair_files(a.pairs).values()); F = [F[i] for i in np.random.default_rng(0).permutation(len(F))[:a.max_clips]]; names, D = [], []
    with ProcessPoolExecutor(a.workers, initializer=init, initargs=(ex(a.mjcf),)) as pool:
        for r in pool.map(_fit_one, F, chunksize=32):
            if r is not None and len(r[1]):
                names.append(r[0]); D.append(r[1])
    u = sorted(set(names)); hold = set(np.random.default_rng(1).permutation(u)[: max(1, len(u) // 20)]); mp = AF.ArmMap(); H = [d for n, d in zip(names, D) if n in hold]
    for n, d in zip(names, D):
        if n not in hold:
            mp.add(d[:, :12].astype(float), d[:, 12:15], d[:, 15:])
    mp.solve(); X = np.concatenate(H).astype(float); U, V = mp(X[:, :12]); e, g = AF.angle(U, X[:, 12:15]), AF.angle(V, X[:, 15:]); hi = X[:, 2] > -0.1; r = lambda x: "{:.1f}° / {:.1f}°".format(*np.percentile(x, (50, 90))) if len(x) else "没有"
    print(f"学习用 {len(D) - len(H)} 段 {mp.count} 帧，留出 {len(hold)} 个动作 {len(X)} 帧核对（中位 / 90%）：上臂 {r(e)}，前臂 {r(g)}；手举高时 上臂 {r(e[hi])}，前臂 {r(g[hi])}")
    if len(e[hi]) and np.percentile(e[hi], 90) > a.max_p90:
        raise SystemExit("!! 手举高时推得不够准，不往下做：把这行发给我看")
    np.savez(ex(a.out), W=mp.W)


def _fix_one(job):
    k, src, pf, order, dt, dst = job
    try:
        z = np.load(pf)
        if not real_human(z):
            return k, "没有真人数据，不修", 0, 0, 0
        q = np.load(src)["qpos"]; p = z["qpos"]; q0 = q[:, order].astype(float)
        d = np.abs(np.delete(q0 - p, [3, 4, 5, 6], 1)) if len(p) == len(q0) else None      # 去掉四元数后：0–2 根位置，3–17 腿和腰，18–31 两条手臂
        if d is None or (d[:, :18] if _G.get("arms_may_differ") else d).max() > 2e-3:
            return k, "对不上", 0, 0, 0
        rj = {}; o, rep = AF.fix_clip(_G["am"], _G["map"], q0, human_at(z, len(q0)), dt, rj); bad = sum(int(b.sum()) for b in rep.values()); left = [s for s in rep if s in rj]
        if len(left) == len(rep):
            return k, ("没修好" if rep else "没坏"), bad, len(q0), 0
        os.makedirs(os.path.dirname(dst), exist_ok=True); w = np.empty_like(q); w[:, order] = o.astype(q.dtype); d = dict(np.load(src)); d["qpos"] = w; np.savez(dst, **d)
        return k, "修了", bad, len(q0), len(left)
    except Exception as e:
        return k, f"出错 {type(e).__name__}: {e}", 0, 0, 0


def fix(a):
    ds, out = ex(a.dataset), ex(a.out); m = json.load(open(os.path.join(ds, "manifest.json"), encoding="utf-8")); names = list(m["qpos_names"]); order = [names.index(n) for n in ROOT + G1_JOINTS]
    sub = m.get("motions_subdir", "motions"); g = os.path.basename(ds); P = pair_files(a.pairs); root = os.path.join(ds, sub); jobs, no = [], 0
    only = {x.split("\t")[0].strip() for x in open(ex(a.only_list), encoding="utf-8") if x.strip()} if a.only_list else None
    if os.path.exists(out):
        raise SystemExit(f"{out} 已经存在：换一个目录")
    for d, _, fs in os.walk(root, followlinks=True):
        for f in sorted(fs):
            if f.endswith(".npz"):
                k = os.path.normpath(os.path.join(os.path.relpath(d, root), f))[:-4]
                if only is not None and k not in only:
                    continue
                flat = k.replace("/", "__"); pf = P.get(f"{g}__{flat}") or P.get(flat); no += pf is None
                if pf:
                    jobs.append((k, os.path.join(d, f), pf, order, float(m["timestep"]), os.path.join(out, sub, k + ".npz")))
    os.makedirs(os.path.join(out, sub))
    with ProcessPoolExecutor(a.workers, initializer=init, initargs=(ex(a.mjcf), ex(a.map), a.arms_may_differ)) as pool:
        R = list(pool.map(_fix_one, jobs, chunksize=8))
    json.dump(m, open(os.path.join(out, "manifest.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1); done = [r for r in R if r[1] == "修了"]; c = {}
    for r in R:
        key = r[1].split(":")[0]; c[key] = c.get(key, 0) + 1
    with open(out + "_list.txt", "w", encoding="utf-8") as fo:
        fo.write("".join(r[0] + "\n" for r in done))
    with open(out + "_notfixed.txt", "w", encoding="utf-8") as fo:
        fo.write("".join(f"{r[0]}\t{r[1]}\n" for r in R if r[1] not in ("修了", "没坏", "没有真人数据，不修")))
    print(f"{g}: {len(R)} 段（没有配对的 {no} 段没看）：" + "，".join(f"{k} {v}" for k, v in sorted(c.items())) + f"；坏的时刻 {sum(r[2] for r in done)} 帧，其中只修好一条手臂的 {sum(r[4] > 0 for r in done)} 段")


def merge(a):
    import rubber_hand_fix as RB
    if not os.path.getsize(ex(a.list)):                                        # 没有要改的：也写一个全是链接的数据集，后面的步骤不用分情况
        os.makedirs(ex(a.solved), exist_ok=True)
    init(ex(a.mjcf)); am = _G["am"]; src = ex(a.list)[: -len("_list.txt")]; m = json.load(open(os.path.join(src, "manifest.json"), encoding="utf-8")); names = list(m["qpos_names"]); order = [names.index(n) for n in ROOT + G1_JOINTS]; why = {}; stat = []

    def check(k, old, new):
        """过完 roto 的约束后，腿、腰、根要和原来一样，改过的手臂还在修好的方向附近；不符合的这一段保持原样"""
        want = np.load(os.path.join(src, m.get("motions_subdir", "motions"), k + ".npz"))["qpos"][:, order].astype(float); old, new = old.astype(float), new.astype(float); e = [0.0]
        for s in (0, 1):
            x = [q[:, am.js[s]] * (AF.SGN if s else 1.0) for q in (old, want, new)]; ch = np.abs(x[0] - x[1]).max(1) > np.radians(5)
            if ch.any():
                e.append(float(np.percentile(AF.angle(am.frames(x[1])[0], am.frames(x[2])[0])[ch], 95)))
        leg, root, arm = float(np.degrees(np.abs(new[:, 7:22] - old[:, 7:22])).max()), float(1000 * np.abs(new[:, :3] - old[:, :3]).max()), max(e); stat.append((leg, root, arm))
        if leg > 15 or root > 40 or arm > 30:
            why[k] = f"腿腰最多变 {leg:.1f}°，根 {root:.0f} mm，手臂离修好的方向 {arm:.0f}°"; return False
        return True
    RB.merge(a.dataset, a.solved, a.list, a.dest, reasons=("stationary", "trust_region_collapsed", "max_iter"), check=check)
    if stat:
        print("验收（中位 / 99% / 最大）：腿腰变化 {:.1f} / {:.1f} / {:.1f}°，根 {:.0f} / {:.0f} / {:.0f} mm，手臂离修好的方向 {:.1f} / {:.1f} / {:.1f}°；没通过、保持原样的 {} 段".format(*(f(np.array(stat)[:, i]) for i in range(3) for f in (np.median, lambda v: np.percentile(v, 99), np.max)), len(why)))
        with open(src + "_rejected.txt", "w", encoding="utf-8") as fo:
            fo.write("".join(f"{k}\t{v}\n" for k, v in why.items()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); sp = ap.add_subparsers(dest="cmd", required=True); W = max(1, (os.cpu_count() or 2) - 2)
    p = sp.add_parser("fit"); p.add_argument("--pairs", nargs="+", required=True); p.add_argument("--mjcf", required=True); p.add_argument("--out", required=True); p.add_argument("--max-clips", type=int, default=40000); p.add_argument("--max-p90", type=float, default=18.0); p.add_argument("--workers", type=int, default=W)
    p = sp.add_parser("fix"); p.add_argument("--dataset", required=True); p.add_argument("--pairs", nargs="+", required=True); p.add_argument("--map", required=True); p.add_argument("--mjcf", required=True); p.add_argument("--out", required=True); p.add_argument("--workers", type=int, default=W); p.add_argument("--only-list", default=None); p.add_argument("--arms-may-differ", action="store_true")
    p = sp.add_parser("merge"); [p.add_argument(x, required=True) for x in ("--dataset", "--solved", "--list", "--dest", "--mjcf")]
    a = ap.parse_args(); {"fit": fit, "fix": fix, "merge": merge}[a.cmd](a)
