#!/usr/bin/env python3
"""找出机器人“站在半空”的片段：原来的人站在箱子、台阶上，重定向到平地上的机器人就悬在空中站着。只读。

    python3 tools/elevated_clips.py DATASET --mjcf g1.xml [--height-mm 50] [--max-seconds 0.4] > elevated.txt

DATASET 是 any4hdmi 数据集目录。站姿帧的判断和 fix_any4hdmi.py 一样（脚不动、脚底朝下、骨盆在这只脚上方）；
站姿帧里脚的连杆比踩在地面时高出 --height-mm 以上，累计达到 --max-seconds，这一段就列出来（标准输出，一行一个，
motions 目录下的相对路径，可以直接交给 roto 的 drop_from_any4hdmi.py）。统计打到标准错误。
"""
import argparse, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def elevated_seconds(pos, tilt, root, dt, nominal, height):
    v = np.diff(pos, axis=0, prepend=pos[:1]) / dt
    stance = ((np.linalg.norm(v[..., :2], axis=-1) < 0.05) & (np.abs(v[..., 2]) < 0.05) & (tilt < np.radians(8.0))
              & (root[:, None, 2] - pos[..., 2] > 0.55) & (np.linalg.norm(root[:, None, :2] - pos[..., :2], axis=-1) < 0.40))
    up = stance & (pos[..., 2] > nominal + height)
    return float(up.any(1).sum() * dt), (float(pos[..., 2][up].max() - nominal) if up.any() else 0.0)


def main(argv=None, out=sys.stdout, err=sys.stderr):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset"); ap.add_argument("--mjcf", required=True); ap.add_argument("--height-mm", type=float, default=50.0)
    ap.add_argument("--max-seconds", type=float, default=0.4); ap.add_argument("--nominal-mm", type=float, default=36.7)
    a = ap.parse_args(argv)
    import mujoco
    from fix_any4hdmi import foot_tracks
    from pico2g1.inverse import list_motions, qpos_order
    model = mujoco.MjModel.from_xml_path(os.path.expanduser(a.mjcf))
    man, mroot, rel = list_motions(os.path.expanduser(a.dataset), None)
    dt = float(man["timestep"]) if float(man.get("timestep", 0) or 0) > 0 else 1.0 / float(man["fps"])
    jn = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(1, model.njnt)]
    feet = [b for b in range(model.nbody) if "ankle_roll" in mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b)]
    order = qpos_order(man["qpos_names"], jn); rows = []
    for r in rel:
        q = np.load(os.path.join(mroot, r))["qpos"].astype(np.float64)[:, order]
        pos, tilt, root, _ = foot_tracks(model, q, feet)
        sec, top = elevated_seconds(pos, tilt, root, dt, a.nominal_mm / 1000.0, a.height_mm / 1000.0)
        if sec >= a.max_seconds:
            rows.append((r, sec, top, len(q) * dt)); print(r, file=out)
    tot = sum(x[3] for x in rows)
    print(f"{len(rel)} 段里有 {len(rows)} 段站在离地 {a.height_mm:.0f} mm 以上累计 {a.max_seconds} 秒或更久（共 {tot / 3600:.2f} 小时）", file=err)
    for r, sec, top, _ in sorted(rows, key=lambda x: -x[2])[:12]:
        print(f"  {r}: {sec:.1f} 秒，最高 {1000 * top:.0f} mm", file=err)
    return rows


if __name__ == "__main__":
    main()
