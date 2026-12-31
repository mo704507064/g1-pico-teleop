#!/usr/bin/env python3
"""用 PartyMimic 训练时真正用的碰撞模型（mjlab 的 G1：手是约 18.5 cm 长的橡胶手，脚、膝是胶囊）检查动作库。只读动作，不改。

    python tools/check_party_motions.py DIR [DIR ...] [--xml g1.xml] [--drop-out drop.txt] [--workers 32]

为什么要单独查：roto 求解用的手是约 9 cm 长的小球，按它贴地的“手撑地”动作，放进这个碰撞模型，手会陷进地里几厘米；
训练从参考动作的某一帧开始，陷在地里的那些帧一开始就会被地面弹开。
DIR：PartyMimic 格式的 npz 目录（fps、joint_pos、body_pos_w、body_quat_w 的第 0 个是骨盆），或 any4hdmi 数据集目录（有 manifest.json）。
碰撞模型默认用本仓库的 assets/g1_train_collision.xml（从 mjlab 的 G1 去掉网格得到，几何完全一样），不需要装 PartyMimic。
每个目录一行汇总，再列最差的几段。--drop-out：写出“陷进地里超过 2 cm 的时间占比 > --max-share”的片段名，每行一个
（在 PartyMimic 的库目录里把这些文件移到别处，或者以后转换时跳过）。
"""
import argparse
import glob
import json
import os
from multiprocessing import Pool

import numpy as np

W = {}
SPEED = (("knee", 20.0), ("hip_roll", 20.0), ("hip_pitch", 20.0), ("hip_yaw", 32.0), ("waist_yaw", 32.0), ("waist", 26.9), ("ankle", 30.0), ("wrist_pitch", 22.0), ("wrist_yaw", 22.0))   # rad/s，见 docs/g1_motor_limits.md


def init(xml):
    import mujoco
    m = mujoco.MjModel.from_xml_path(xml); nm = lambda t, i: mujoco.mj_id2name(m, t, i) or ""
    gs = np.array([g for g in range(m.ngeom) if "collision" in nm(mujoco.mjtObj.mjOBJ_GEOM, g) and m.geom_type[g] in (2, 3, 5, 6)])
    if not len(gs):
        raise SystemExit("这个模型里没有以 collision 命名的球、胶囊、圆柱、方块：--xml 要给 mjlab 的 g1.xml")
    jn = [nm(mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(1, m.njnt)]
    W.update(mj=mujoco, m=m, d=mujoco.MjData(m), gs=gs, part=[nm(mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g]) for g in gs], lo=m.jnt_range[1:, 0], hi=m.jnt_range[1:, 1],
             v=np.array([next((v for k, v in SPEED if k in n), 37.0) for n in jn]))


def lowest(q):
    """(T, 36) → 每帧每个碰撞体最低点的高度 (T, G)。"""
    m, d, gs = W["m"], W["d"], W["gs"]; T = len(q); X = np.zeros((T, len(gs))); R = np.zeros((T, len(gs), 3))
    for i in range(T):
        d.qpos[:] = q[i]; W["mj"].mj_kinematics(m, d); X[i] = d.geom_xpos[gs, 2]; R[i] = d.geom_xmat[gs, 6:9]
    s, t = m.geom_size[gs], m.geom_type[gs]; r = np.abs(R)
    e = np.where(t == 2, s[:, 0], np.where(t == 3, s[:, 0] + r[..., 2] * s[:, 1], np.where(t == 5, s[:, 0] * np.hypot(r[..., 0], r[..., 1]) + r[..., 2] * s[:, 1], (r * s).sum(-1))))
    return X - e


def jobs_of(d):
    """一个目录里的 [(文件, 片段名, 每帧秒数, 列的顺序)]。any4hdmi 的片段名是 motions 下的相对路径（不带 .npz）。"""
    d = os.path.abspath(os.path.expanduser(d)); mf = os.path.join(d, "manifest.json")
    if not os.path.exists(mf):
        return [(f, os.path.basename(f)[:-4], None, None) for f in sorted(glob.glob(os.path.join(d, "*.npz")))]
    from to_partymimic import G1_JOINTS, ROOT
    m = json.load(open(mf, encoding="utf-8")); names = list(m["qpos_names"]); order = [names.index(n) for n in ROOT + G1_JOINTS]; root = os.path.join(d, m.get("motions_subdir", "motions"))
    return [(f, os.path.relpath(f, root)[:-4], float(m["timestep"]), order) for f in sorted(glob.glob(os.path.join(root, "**", "*.npz"), recursive=True))]


def one(job):
    f, key, dt, order = job
    try:
        z = np.load(f)
        if dt is None:
            q = np.concatenate([z["body_pos_w"][:, 0], z["body_quat_w"][:, 0], z["joint_pos"]], 1).astype(np.float64); dt = 1.0 / float(np.ravel(z["fps"])[0])
        else:
            q = z["qpos"].astype(np.float64)[:, order]
        Z = lowest(q); lo = Z.min(1); deep = lo < -0.02; w = np.bincount(Z.argmin(1)[deep], minlength=Z.shape[1])
        over = float(np.degrees(max(0.0, np.maximum(W["lo"] - q[:, 7:], q[:, 7:] - W["hi"]).max()))); sp = float((np.abs(np.diff(q[:, 7:], axis=0)) / dt / W["v"]).max())
        return dict(f=f, key=key, sec=len(q) * dt, worst=float(lo.min()), med=float(np.median(lo)), deep=float(deep.mean()), up=float(np.mean(lo > 0.05)), part=W["part"][int(w.argmax())] if deep.any() else "", over=over, speed=sp)
    except Exception as e:                                                      # 坏文件：报出来，不中断
        return dict(f=f, key=key, err=str(e)[:80])


def main(argv=None, printer=print):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dirs", nargs="+"); ap.add_argument("--xml", default=None); ap.add_argument("--drop-out", default=None); ap.add_argument("--max-share", type=float, default=0.03)
    ap.add_argument("--workers", type=int, default=32); ap.add_argument("--worst", type=int, default=15)
    a = ap.parse_args(argv); xml = a.xml or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets", "g1_train_collision.xml")
    xml = os.path.expanduser(xml); init(xml); drop, out = [], {}
    if a.workers > 1:
        W.clear()                                                               # 子进程各自读模型
    printer(f"{'目录 / 数据集':<34}{'段数':>7}{'小时':>7}{'陷地>2cm 时间占比':>15}{'有陷地的段':>9}{'要去掉的段':>9}{'最深 mm':>8}{'离地中位 mm':>10}{'超限段':>6}{'最快/电机上限':>11}")
    for d in a.dirs:
        fs = jobs_of(d)
        if not fs:
            printer(f"{d}: 没有 npz"); continue
        if a.workers > 1:
            with Pool(a.workers, init, (xml,)) as p:
                R = p.map(one, fs, chunksize=8)
        else:
            R = [one(f) for f in fs]
        bad = [r for r in R if "err" in r]; R = [r for r in R if "err" not in r]; G = {}
        for r in R:
            n = os.path.basename(r["f"]); G.setdefault(n.split("__")[0] if n.startswith("roto_") else os.path.basename(os.path.normpath(d)), []).append(r)
        for g, x in sorted(G.items()):
            s = np.array([r["sec"] for r in x]); dp = np.array([r["deep"] for r in x]); k = [r for r in x if r["deep"] > a.max_share]; drop += k
            printer(f"{g:<36}{len(x):>9}{s.sum() / 3600:>9.2f}{100 * (s * dp).sum() / s.sum():>18.2f}%{int((dp > 0).sum()):>14}{len(k):>14}{1000 * min(r['worst'] for r in x):>10.0f}{1000 * np.median([r['med'] for r in x]):>12.0f}{sum(r['over'] > 0.1 for r in x):>10}{100 * max(r['speed'] for r in x):>13.0f}%")
            out[g] = x
        for r in bad[:5]:
            printer(f"  读不了：{r['f']}（{r['err']}）")
    drop.sort(key=lambda r: -r["deep"])
    if drop and a.worst > 0:
        printer(f"\n陷地最久的 {min(a.worst, len(drop))} 段（占比、最深、主要是哪个部位）：")
        for r in drop[:a.worst]:
            printer(f"  {r['key'][-74:]:<76}{100 * r['deep']:>5.0f}%{1000 * r['worst']:>7.0f} mm  {r['part']}")
    if a.drop_out:
        with open(os.path.expanduser(a.drop_out), "w", encoding="utf-8") as fo:
            fo.write("".join(r["key"] + "\n" for r in drop))
        printer(f"\n要去掉的 {len(drop)} 段写进了 {a.drop_out}（只写名单，没有动任何文件）")
    return out, drop


if __name__ == "__main__":
    main()
