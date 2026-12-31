#!/usr/bin/env python3
"""把 any4hdmi 格式的机器人数据集转成 PartyMimic 的动作库（每段一个小 npz：fps、joint_pos、骨盆的位置和朝向）。

    python3 tools/to_partymimic.py --out ~/party_motions/roto_all DATASET [DATASET ...] [--list bones_seed_div10k.txt] [--drop drop.txt] [--workers 16]

- 时间：每个数据集按自己 manifest 里的 timestep（roto 的三个大数据集是标过实际时间的 38.249 ms，不是 30 帧/秒）重采样到 50 Hz。
  PartyMimic 自带的 prep_motions.py --fps-in 只能给一个固定帧率，直接用它转 roto 数据会把动作加快 15%。
- 文件名：PartyMimic 只读一层目录、用文件名当片段名，所以写成 <数据集>__<子目录>__<名字>.npz，不同数据集或日期里的同名片段不会互相覆盖。
- --list：PartyMimic 的 BONES-SEED 片段清单（每行 g1/csv/<日期>/<名字>.csv）。只对名字里带 bones_seed 的数据集起作用，只转清单里有的；其余数据集全转。
- --drop：不要的片段，每行 <子目录>/<名字> 或 <名字>，# 开头是注释。
只读原数据集；--out 必须是空目录或不存在。
"""
import argparse
import glob
import json
import os
from multiprocessing import Pool

import numpy as np

G1_JOINTS = [f"{s}_{j}_joint" for s in ("left", "right") for j in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")] + \
            [f"waist_{j}_joint" for j in ("yaw", "roll", "pitch")] + \
            [f"{s}_{j}_joint" for s in ("left", "right") for j in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")]
ROOT = ["root_tx", "root_ty", "root_tz", "root_qw", "root_qx", "root_qy", "root_qz"]
FPS = 50.0


def resample(q, dt, fps=FPS):
    """(T, 36) 从间隔 dt 到 fps：位置、关节线性插值，四元数球面插值。"""
    q = np.asarray(q, np.float64); n = int(np.floor((len(q) - 1) * dt * fps + 1e-9)) + 1
    x = np.arange(n) / fps / dt; i = np.minimum(np.floor(x).astype(int), len(q) - 2); a = np.clip(x - i, 0, 1)[:, None]
    out = (1 - a) * q[i] + a * q[i + 1]
    q0, q1 = q[i, 3:7], q[i + 1, 3:7]; d = (q0 * q1).sum(1, keepdims=True); q1 = np.where(d < 0, -q1, q1)
    th = np.arccos(np.clip(np.abs(d), 0, 1)); s = np.sin(th); small = s < 1e-6; s1 = np.where(small, 1, s)
    r = np.where(small, 1 - a, np.sin((1 - a) * th) / s1) * q0 + np.where(small, a, np.sin(a * th) / s1) * q1
    out[:, 3:7] = r / np.linalg.norm(r, axis=1, keepdims=True)
    return out


def _job(j):
    src, dst, dt, order = j
    q = np.load(src)["qpos"]
    if len(q) < 3 or not np.isfinite(q).all():
        return 0
    q = resample(q[:, order], dt)
    if len(q) < 2:
        return 0
    np.savez(dst, fps=np.array([FPS]), joint_pos=q[:, 7:].astype(np.float32), body_pos_w=q[:, None, :3].astype(np.float32), body_quat_w=q[:, None, 3:7].astype(np.float32))
    return len(q)


def read_list(path):
    out = set()
    for ln in open(os.path.expanduser(path), encoding="utf-8"):
        ln = ln.split("#")[0].strip()
        if ln:
            out.add(os.path.splitext(ln[len("g1/csv/"):] if ln.startswith("g1/csv/") else ln)[0])
    return out


def main(argv=None, printer=print):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("datasets", nargs="+"); ap.add_argument("--out", required=True); ap.add_argument("--list", default=None); ap.add_argument("--drop", default=None)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args(argv); out = os.path.abspath(os.path.expanduser(a.out))
    if os.path.isdir(out) and os.listdir(out):
        raise SystemExit(f"{out} 不是空目录：换一个目录名，或自己先清掉")
    os.makedirs(out, exist_ok=True)
    want = read_list(a.list) if a.list else None; drop = read_list(a.drop) if a.drop else set(); total = 0.0
    for ds in a.datasets:
        ds = os.path.abspath(os.path.expanduser(ds)); m = json.load(open(os.path.join(ds, "manifest.json"))); name = os.path.basename(ds)
        names, dt = list(m["qpos_names"]), float(m["timestep"]); miss = [n for n in ROOT + G1_JOINTS if n not in names]
        if miss or len(names) != 36:
            raise SystemExit(f"{name}: 列名和 G1 的 29 个关节对不上：缺 {miss[:4]}")
        order = [names.index(n) for n in ROOT + G1_JOINTS]
        root = os.path.join(ds, m.get("motions_subdir", "motions")); files = sorted(glob.glob(os.path.join(root, "**", "*.npz"), recursive=True))
        keys = [os.path.splitext(os.path.relpath(f, root))[0] for f in files]; use = want is not None and "bones_seed" in name; jobs, dropped = [], 0
        for f, k in zip(files, keys):
            if use and k not in want:
                continue
            if k in drop or os.path.basename(k) in drop:
                dropped += 1; continue
            jobs.append((f, os.path.join(out, name + "__" + k.replace(os.sep, "__") + ".npz"), dt, order))
        if a.workers > 1:
            with Pool(a.workers) as p:
                n = p.map(_job, jobs, chunksize=32)
        else:
            n = [_job(j) for j in jobs]
        h = sum(n) / FPS / 3600; total += h
        printer(f"{name:<32} {1 / dt:6.2f} 帧/秒 → 50；写了 {sum(x > 0 for x in n)} 段（共 {len(files)} 段），{h:.2f} 小时；去掉 {dropped} 段，太短或有坏值 {sum(x == 0 for x in n)} 段"
                + (f"；清单里有 {len(want - set(keys))} 段这个数据集没有" if use else ""))
    c = len(glob.glob(os.path.join(out, "*.npz"))); printer(f"合计 {c} 段，{total:.2f} 小时，{total * 180000 / 1e6:.1f} 百万帧 → {out}")
    return c, total


if __name__ == "__main__":
    main()
