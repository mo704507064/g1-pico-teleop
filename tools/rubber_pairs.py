#!/usr/bin/env python3
"""把重定向网络的配对数据换成橡胶手的标签：只换“手撑地时手陷进地里”、已经重解好的片段的机器人姿态，人体点不动。

    python3 tools/rubber_pairs.py --pairs ~/roto_pairs --old DS/roto_bones_seed_sym --new DS_NEW/roto_bones_seed_sym --out ~/roto_pairs_v3/bones
    （--old / --new 可以给多个数据集，一一对应；六个小数据集的配对在同一个目录里）

片段名、数量都和原来一样，所以训练时留出的动作也和以前各版完全一样。没改的片段用符号链接指向原文件；没解好的保持原标签。
替换前核对：配对里的机器人姿态必须和 --old 里的一样，对不上就不换并报出来。原文件只读；--out 必须不存在。
"""
import argparse
import glob
import json
import os

import numpy as np


def replaced_keys(new):
    """新数据集里真正换过的片段（不是符号链接的那些），motions 下的相对路径，不带 .npz。"""
    m = json.load(open(os.path.join(new, "manifest.json"), encoding="utf-8")); root = os.path.join(new, m.get("motions_subdir", "motions"))
    return {os.path.relpath(f, root)[:-4]: f for f in glob.glob(os.path.join(root, "**", "*.npz"), recursive=True) if not os.path.islink(f)}, m


def build(pairs, olds, news, out, printer=print):
    from to_partymimic import G1_JOINTS, ROOT
    ex = lambda x: os.path.abspath(os.path.expanduser(x)); pairs, out = ex(pairs), ex(out)
    if os.path.exists(out):
        raise SystemExit(f"{out} 已经存在：换一个目录")
    if len(olds) != len(news):
        raise SystemExit("--old 和 --new 要一一对应")
    files = {os.path.basename(f)[:-4]: f for f in glob.glob(os.path.join(pairs, "*.npz"))}; done, nopair, bad = {}, [], []
    for old, new in zip(map(ex, olds), map(ex, news)):
        R, m = replaced_keys(new); g = os.path.basename(old); names = list(m["qpos_names"]); order = [names.index(n) for n in ROOT + G1_JOINTS]; sub = m.get("motions_subdir", "motions"); n = 0
        for k, f in sorted(R.items()):
            flat = k.replace("/", "__"); stem = next((s for s in (f"{g}__{flat}", flat) if s in files), None)
            if stem is None:
                nopair.append(k); continue                                            # 太短等原因本来就没有配对
            z = dict(np.load(files[stem])); a = np.load(os.path.join(old, sub, k + ".npz"))["qpos"][:, order]; b = np.load(f)["qpos"][:, order]; q = z["qpos"]
            if len(a) != len(q) or len(b) != len(q) or np.abs(np.abs(a[:, 3:7]) - np.abs(q[:, 3:7])).max() > 2e-3 or np.abs(np.delete(a - q, [3, 4, 5, 6], 1)).max() > 2e-3:
                bad.append(k); continue
            z["qpos"] = b.astype(np.float32); done[stem] = z; n += 1
        printer(f"{g}: 重解过 {len(R)} 段，换进配对 {n} 段")
    os.makedirs(out)
    for s, f in files.items():
        dst = os.path.join(out, s + ".npz")
        np.savez_compressed(dst, **done[s]) if s in done else os.symlink(os.path.realpath(f), dst)
    printer(f"共 {len(files)} 段，换了 {len(done)} 段；没有配对的 {len(nopair)} 段；和原数据集对不上、没换的 {len(bad)} 段{'，例如 ' + bad[0] if bad else ''} → {out}")
    return len(done), bad


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", required=True); ap.add_argument("--old", nargs="+", required=True); ap.add_argument("--new", nargs="+", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(); build(a.pairs, a.old, a.new, a.out)
