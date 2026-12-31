#!/usr/bin/env python3
"""PartyMimic 格式的动作（一层目录的 npz：fps、joint_pos、body_pos_w、body_quat_w，第 0 个刚体是骨盆）→ any4hdmi 数据集，好交给 roto_clean 过一遍约束。

    python3 tools/party_to_any4hdmi.py --out OUT/roto_kneel_crawl DIR [--skip 名字里含的字 ...]

帧率必须都一样（写进 manifest 的 timestep）；关节顺序是 G1 的标准 29 个。只读原文件，--out 必须不存在。
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from to_partymimic import G1_JOINTS, ROOT


def main(argv=None, printer=print):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("dir"); ap.add_argument("--out", required=True); ap.add_argument("--skip", nargs="*", default=[]); a = ap.parse_args(argv)
    src, out = os.path.abspath(os.path.expanduser(a.dir)), os.path.abspath(os.path.expanduser(a.out)); fs = sorted(glob.glob(os.path.join(src, "*.npz"))); fps = None; n = frames = 0; no = []
    if os.path.exists(out):
        raise SystemExit(f"{out} 已经存在：换一个目录")
    if not fs:
        raise SystemExit(f"{src} 里没有 npz")
    os.makedirs(os.path.join(out, "motions"))
    for f in fs:
        k = os.path.basename(f)[:-4]; z = np.load(f)
        if any(x in k for x in a.skip):
            continue
        if not {"fps", "joint_pos", "body_pos_w", "body_quat_w"} <= set(z.files) or z["joint_pos"].ndim != 2 or z["joint_pos"].shape[1] != 29:
            no.append(k); continue
        q = np.concatenate((z["body_pos_w"][:, 0], z["body_quat_w"][:, 0], z["joint_pos"]), 1).astype(np.float32); r = float(np.ravel(z["fps"])[0]); fps = fps or r
        if abs(r - fps) > 1e-6:
            raise SystemExit(f"{k} 是 {r} 帧/秒，前面的是 {fps}：分开转")
        if len(q) < 10 or not np.isfinite(q).all() or np.abs(np.linalg.norm(q[:, 3:7], axis=1) - 1).max() > 0.01:
            no.append(k); continue
        np.savez(os.path.join(out, "motions", k.replace("__", "_") + ".npz"), qpos=q); n += 1; frames += len(q)
    json.dump(dict(name=os.path.basename(out), timestep=1 / fps, fps=fps, qpos_names=ROOT + G1_JOINTS, motions_subdir="motions", num_motions=n, total_hours=frames / fps / 3600), open(os.path.join(out, "manifest.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    printer(f"{os.path.basename(out)}: {n} 段，{frames / fps / 60:.1f} 分钟；格式不对、没转的 {len(no)} 段{'：' + '、'.join(no[:5]) if no else ''}")
    return n


if __name__ == "__main__":
    main()
