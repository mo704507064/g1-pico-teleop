#!/usr/bin/env python3
"""把 roto 数据里“手撑地时手陷进地里”的片段换成按橡胶手重解的结果，写成新的数据集。原数据集只读。由 tools/rubber_hand_fix.sh 调用。

    list  DATASET --out LIST        列出手（或任何部位）陷进地面超过 2 cm、累计 0.1 秒以上的片段（motions 下的相对路径）
    merge DATASET SOLVED_DIR LIST DEST    DEST：片段名、帧数、每帧时间、清单都和 DATASET 一样；LIST 里的换成重解的结果，其余用符号链接指向原文件
"""
import argparse
import json
import os
import shutil
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def interp(q, t0, t):
    """(T, 36)：root xyz、wxyz、关节，在时刻 t 上插值。"""
    i = np.clip(np.searchsorted(t0, t, side="right") - 1, 0, len(t0) - 2); a = np.clip((t - t0[i]) / (t0[i + 1] - t0[i]), 0, 1)[:, None]
    q1 = q[i + 1].copy(); s = np.sign((q[i, 3:7] * q1[:, 3:7]).sum(1, keepdims=True)); q1[:, 3:7] *= np.where(s == 0, 1, s)
    o = (1 - a) * q[i] + a * q1; o[:, 3:7] /= np.linalg.norm(o[:, 3:7], axis=1, keepdims=True)
    return o


def merge(ds, solved, lst, dest, printer=print, reasons=("stationary",), check=None):
    from to_partymimic import G1_JOINTS, ROOT
    ds, solved, dest = (os.path.abspath(os.path.expanduser(x)) for x in (ds, solved, dest)); name = os.path.basename(ds)
    if os.path.exists(dest):
        raise SystemExit(f"{dest} 已经存在：换一个目录")
    m = json.load(open(os.path.join(ds, "manifest.json"), encoding="utf-8")); dt = float(m["timestep"]); names = list(m["qpos_names"]); order = [names.index(n) for n in ROOT + G1_JOINTS]
    sub = m.get("motions_subdir", "motions"); want = [x.strip() for x in open(os.path.expanduser(lst), encoding="utf-8") if x.strip()]
    log = {}
    for ln in open(os.path.join(solved, name + "_clean.jsonl"), encoding="utf-8") if want else ():
        r = json.loads(ln); log[r["name"]] = r
    bad, new = [], {}
    for k in want:
        flat = k.replace("/", "__"); r = log.get(f"{name}__{flat}", {}); f = os.path.join(solved, name, flat + ".npz")
        if r.get("status") != "ok" or r.get("reason") not in reasons or not os.path.exists(f):
            bad.append(k); continue
        z = np.load(f, allow_pickle=True); jn = [str(x) for x in z["joint_names"]]; jn = jn[-29:]
        q = z["qpos"].astype(np.float64)[:, list(range(7)) + [7 + jn.index(n) for n in G1_JOINTS]]
        o = np.load(os.path.join(ds, sub, k + ".npz"))["qpos"]; t = np.arange(len(o)) * dt; t0 = np.arange(len(q)) / float(z["fps"])
        if t[-1] - t0[-1] > 0.06:                                                 # 重解的结果短了一截：不可信
            bad.append(k); continue
        v = np.empty_like(o); v[:, order] = interp(q, t0, np.minimum(t, t0[-1])).astype(o.dtype)
        if check is not None and not check(k, o[:, order], v[:, order]):
            bad.append(k); continue
        new[k] = v
    os.makedirs(dest)
    for x in os.listdir(ds):                                                        # manifest、views 等照抄；动作目录单独处理
        if x != sub:
            (shutil.copytree if os.path.isdir(os.path.join(ds, x)) else shutil.copy2)(os.path.join(ds, x), os.path.join(dest, x))
    n = 0
    for d, _, fs in os.walk(os.path.join(ds, sub)):
        rel = os.path.relpath(d, os.path.join(ds, sub)); out = os.path.normpath(os.path.join(dest, sub, rel)); os.makedirs(out, exist_ok=True)
        for f in fs:
            k = os.path.normpath(os.path.join(rel, f))[:-4] if f.endswith(".npz") else None; dst = os.path.join(out, f)
            if k in new:
                z = dict(np.load(os.path.join(d, f))); z["qpos"] = new[k]; np.savez(dst, **z); n += 1
            else:
                os.symlink(os.path.realpath(os.path.join(d, f)), dst)
    with open(os.path.join(dest, "rubber_hand_unfixed.txt"), "w", encoding="utf-8") as fo:
        fo.write("".join(k + "\n" for k in bad))
    printer(f"{name}: 要改 {len(want)} 段，换好 {n} 段，没解好、仍是原样的 {len(bad)} 段 → {dest}")
    return n, bad


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); sp = ap.add_subparsers(dest="cmd", required=True)
    a = sp.add_parser("list"); a.add_argument("dataset"); a.add_argument("--out", required=True); a.add_argument("--workers", type=int, default=32)
    a = sp.add_parser("merge"); a.add_argument("dataset"); a.add_argument("solved"); a.add_argument("list"); a.add_argument("dest")
    a = ap.parse_args(argv)
    if a.cmd == "merge":
        return merge(a.dataset, a.solved, a.list, a.dest)
    import check_party_motions as C
    out, _ = C.main([a.dataset, "--workers", str(a.workers), "--worst", "0"]); R = [r for x in out.values() for r in x if r["deep"] * r["sec"] >= 0.1]
    with open(os.path.expanduser(a.out), "w", encoding="utf-8") as fo:
        fo.write("".join(r["key"] + "\n" for r in R))
    print(f"要重解的 {len(R)} 段，共 {sum(r['sec'] for r in R) / 3600:.2f} 小时 → {a.out}")


if __name__ == "__main__":
    main()
