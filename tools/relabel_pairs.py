#!/usr/bin/env python3
"""把重定向网络的配对标签换成“手不穿身体”的重解结果（tools/hand_collision_fix.sh 的 solved/）：只换机器人姿态，人体点、片段名、帧数都不变。由 tools/train_v7.sh 调用。

    python3 tools/relabel_pairs.py --pairs V4/bones --labels DS/roto_bones_seed_sym --base WORK/merged/roto_bones_seed_sym --solved V2WORK/solved --lists V2WORK/lists --out V7/bones
  --labels  配对里现在的标签所在的数据集；--base 是重解时的输入（多数和 --labels 相同；BONES 有几十段后来又修过），两个都可以给多个，一一对应
换之前核对：配对里的姿态必须和 --labels 里的一样（允许只差一只手臂，见 aligned）。对不上、没解出来、变化太大的保持原标签，并报数。原文件只读；没改的片段用符号链接。
"""
import argparse
import json
import os
from collections import Counter
from multiprocessing import Pool

import numpy as np

from hand_collision_fix import judge
from rubber_hand_fix import interp
from to_partymimic import G1_JOINTS, ROOT

ex = lambda p: os.path.abspath(os.path.expanduser(p))


def aligned(a, q):
    """同一段、同一时间轴：根、腿、腰完全一样，两只手臂里至少一只也一样。BONES 里有一批片段的配对和数据集只差一只手臂（早先发现的 2522 段），时间是对齐的，可以换。"""
    if len(a) != len(q) or np.abs(np.abs(a[:, 3:7]) - np.abs(q[:, 3:7])).max() > 2e-3 or np.abs(np.delete(a - q, [3, 4, 5, 6], 1)[:, :18]).max() > 2e-3:
        return False
    return min(np.abs(a[:, 22:29] - q[:, 22:29]).max(), np.abs(a[:, 29:36] - q[:, 29:36]).max()) < 2e-3


def _smooth(b):
    """四元数前后帧符号一致"""
    b = b.copy(); s = np.sign((b[1:, 3:7] * b[:-1, 3:7]).sum(1)); b[1:, 3:7] *= np.cumprod(np.where(s == 0, 1, s))[:, None]; return b


def carry(b, t, x, t0):
    """重解结果 x（t0 时刻）放回原来的时间点 t：原动作 b 加上重解的改动量。这样原动作的细节不会因为 26 → 30 → 26 帧来回插值变钝，最后不到一帧的尾巴也不会停住不动。"""
    b = _smooth(b); o = interp(b, t, np.minimum(t0, t[-1])); x = x.copy(); s = np.sign((o[:, 3:7] * x[:, 3:7]).sum(1, keepdims=True)); x[:, 3:7] *= np.where(s == 0, 1, s); d = x - o; u = np.minimum(t, t0[-1])
    v = b + np.stack([np.interp(u, t0, d[:, i]) for i in range(b.shape[1])], 1); v[:, 3:7] /= np.linalg.norm(v[:, 3:7], axis=1, keepdims=True); return v


def one(j):
    src, dst, lab, base, sol, order, dt = j
    try:
        z = dict(np.load(src)); q = z["qpos"]; a = np.load(lab)["qpos"][:, order].astype(float)
        if not aligned(a, q):
            r = "和原标签对不上"
        else:
            b = a if base == lab else np.load(base)["qpos"][:, order].astype(float)
            if sol is None:
                v = b
            else:
                s = np.load(sol, allow_pickle=True); jn = [str(x) for x in s["joint_names"]][-29:]; x = s["qpos"].astype(float)[:, list(range(7)) + [7 + jn.index(n) for n in G1_JOINTS]]; t, t0 = np.arange(len(b)) * dt, np.arange(len(x)) / float(s["fps"])
                if t[-1] - t0[-1] > 0.06 or len(b) != len(q):
                    raise ValueError("时长不对")
                v = carry(b, t, x, t0)
                if judge(b, v)[0]:
                    raise ValueError("变化太大")
            if len(v) != len(q):
                raise ValueError("帧数不对")
            z["qpos"] = v.astype(np.float32); np.savez_compressed(dst, **z); return "换了", os.path.basename(src)
    except Exception as e:
        r = str(e)[:60] or type(e).__name__
    os.symlink(os.path.realpath(src), dst); return r, os.path.basename(src)


def main(argv=None, printer=print):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("--pairs", required=True); ap.add_argument("--labels", nargs="+", required=True); ap.add_argument("--base", nargs="+", required=True); ap.add_argument("--solved", required=True); ap.add_argument("--lists", required=True); ap.add_argument("--out", required=True); ap.add_argument("--workers", type=int, default=32); a = ap.parse_args(argv)
    pairs, out = ex(a.pairs), ex(a.out)
    if os.path.exists(out):
        raise SystemExit(f"{out} 已经存在：把它改名后重跑")
    if len(a.labels) != len(a.base):
        raise SystemExit("--labels 和 --base 要一一对应")
    files = {f[:-4]: os.path.join(pairs, f) for f in os.listdir(pairs) if f.endswith(".npz")}; jobs, used, nopair = [], set(), 0; os.makedirs(out)
    for L, B in zip(map(ex, a.labels), map(ex, a.base)):
        g = os.path.basename(L); m = json.load(open(os.path.join(L, "manifest.json"), encoding="utf-8")); names = list(m["qpos_names"]); order = [names.index(n) for n in ROOT + G1_JOINTS]; sub = m.get("motions_subdir", "motions"); root = os.path.join(L, sub); lf = os.path.join(ex(a.lists), g + ".txt")
        want = {x.strip() for x in open(lf, encoding="utf-8") if x.strip()} if os.path.exists(lf) else set(); log = {}
        if want:
            for ln in open(os.path.join(ex(a.solved), g + "_clean.jsonl"), encoding="utf-8"):
                r = json.loads(ln); log[r["name"]] = r.get("status")
        for d, _, fs in os.walk(root, followlinks=True):
            for f in fs:
                if not f.endswith(".npz"):
                    continue
                k = os.path.normpath(os.path.join(os.path.relpath(d, root), f))[:-4]; lab, base = os.path.join(root, k + ".npz"), os.path.join(B, sub, k + ".npz"); flat = k.replace("/", "__"); sol = os.path.join(ex(a.solved), g, flat + ".npz") if k in want and log.get(f"{g}__{flat}", "ok") == "ok" else None
                if sol is not None and not os.path.exists(sol):
                    sol = None
                if sol is None and os.path.realpath(lab) == os.path.realpath(base):
                    continue
                stem = next((s for s in (f"{g}__{flat}", flat) if s in files), None)
                if stem is None:
                    nopair += 1; continue
                used.add(stem); jobs.append((files[stem], os.path.join(out, stem + ".npz"), lab, base, sol, order, float(m["timestep"])))
    for s, f in files.items():
        if s not in used:
            os.symlink(os.path.realpath(f), os.path.join(out, s + ".npz"))
    if a.workers > 1 and len(jobs) > 1:
        with Pool(a.workers) as p:
            R = list(p.imap_unordered(one, jobs, chunksize=16))
    else:
        R = [one(j) for j in jobs]
    c = Counter(r for r, _ in R); printer(f"{out}：共 {len(files)} 段，换了 {c.pop('换了', 0)} 段；重解过但没有配对的 {nopair} 段；没换成的 {sum(c.values())} 段{'：' + str(dict(c)) if c else ''}")
    if len(os.listdir(out)) != len(files):
        raise SystemExit("!! 段数和原来不同")
    if sum(c.values()) > 0.02 * max(len(jobs), 1) + 5:
        raise SystemExit("!! 没换成的太多：先别训练，把上面这行发出来")
    return R


if __name__ == "__main__":
    main()
