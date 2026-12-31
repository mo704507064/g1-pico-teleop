#!/usr/bin/env python3
"""配对数据里“原片段”和它的镜像片段（名字以 _M 结尾）：机器人标签是不是互为镜像？只读。

    python3 tools/mirror_label_check.py --pairs ~/roto_pairs --mjcf <g1_retarget.xml> [--n 300]

训练时的左右镜像（--mirror）假定：把一段动作左右对调，标签也跟着对调，仍然是这段动作“应有的”标签。
如果重定向（roto）对左右的处理本身不对称——同一个手臂位置，左臂和右臂用了不同的一组关节角——那么镜像出来的标签和数据里真实的标签就互相矛盾，
网络只能学到两者的平均：位置变化不大，关节角误差变大。这里直接量：原片段的标签镜像之后，和数据里镜像片段的标签差多少。
"""
import argparse
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def main(argv=None, printer=print):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", required=True); ap.add_argument("--mjcf", required=True); ap.add_argument("--n", type=int, default=300); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    import mujoco
    import pico2g1.rotonet as RN, pico2g1.train_rotonet as TR
    files = {os.path.basename(f)[:-4]: f for f in glob.glob(os.path.join(os.path.expanduser(a.pairs), "*.npz"))}
    both = sorted(n for n in files if n + "_M" in files)
    printer(f"{len(files)} 个配对文件，其中 {len(both)} 段同时有原片段和镜像片段")
    if not both:
        return None
    pick = [both[i] for i in np.random.default_rng(a.seed).permutation(len(both))[:a.n]]
    spec = TR.mirror_spec(os.path.expanduser(a.mjcf)); printer(f"模型核对：镜像姿态的连杆位置差 {1e6 * spec['error']:.0f} 微米")
    mm = mujoco.MjModel.from_xml_path(os.path.expanduser(a.mjcf)); m = TR.load_kinematic_model(os.path.expanduser(a.mjcf))
    jn = [mujoco.mj_id2name(mm, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(1, mm.njnt)]; bn = [mujoco.mj_id2name(mm, mujoco.mjtObj.mjOBJ_BODY, b) for b in range(1, mm.nbody)]
    groups = {"髋": "hip", "膝": "knee", "踝": "ankle", "腰": "waist", "肩俯仰": "shoulder_pitch", "肩横滚": "shoulder_roll", "肩偏航": "shoulder_yaw", "肘": "elbow", "腕": "wrist"}
    gi = {k: [i for i, n in enumerate(jn) if v in n] for k, v in groups.items()}
    links = {"脚踝": [i for i, n in enumerate(bn) if "ankle_roll" in n], "肘": [i for i, n in enumerate(bn) if "elbow_link" in n], "前臂末端": [i for i, n in enumerate(bn) if "wrist_roll_link" in n]}
    ej = {k: [] for k in gi}; ep = {k: [] for k in links}; eh, eroot, used, lens = [], [], 0, 0
    signed = {k: [] for k in ("肩偏航", "肩横滚", "肩俯仰", "肘")}
    for n in pick:
        z0, z1 = np.load(files[n]), np.load(files[n + "_M"])
        q0, q1 = z0["qpos"].astype(np.float64), z1["qpos"].astype(np.float64); T = min(len(q0), len(q1))
        if T < 10:
            continue
        lens += int(len(q0) != len(q1)); q0, q1 = q0[:T:3], q1[:T:3]
        qm = RN.mirror_qpos(q0, spec["perm"], spec["sign"])
        d = np.degrees(qm[:, 7:] - q1[:, 7:])
        for k, idx in gi.items():
            ej[k].append(d[:, idx].ravel())
        for k in signed:                                                 # 带符号的差：只看左侧关节（镜像后的原片段 − 镜像片段），偏向一边就说明两种解法有系统差别
            signed[k].append(d[:, [i for i in gi[k] if jn[i].startswith("left")]].ravel())
        bm, b1 = TR.body_positions(m, qm), TR.body_positions(m, q1)
        for k, idx in links.items():
            ep[k].append(np.linalg.norm((bm[:, idx] - qm[:, None, :3]) - (b1[:, idx] - q1[:, None, :3]), axis=-1).ravel())
        eroot.append(np.linalg.norm(qm[:, :3] - q1[:, :3], axis=1))
        P0, P1 = z0["P"].astype(np.float64), z1["P"].astype(np.float64); Tp = min(len(P0), len(P1))
        eh.append(np.linalg.norm(RN.mirror_points(P0[:Tp:6]) - P1[:Tp:6], axis=-1).ravel()); used += 1
    rms = lambda x: float(np.sqrt(np.mean(np.concatenate(x) ** 2)))
    printer(f"用了 {used} 对（其中 {lens} 对两段的帧数不同）")
    printer(f"人体点：原片段镜像后 和 镜像片段 相差 rms {1000 * rms(eh):.1f} mm（接近 0 说明人体动作确实是互为镜像的）")
    printer(f"机器人根位置相差 rms {1000 * rms(eroot):.1f} mm")
    printer("机器人关节角：原片段的标签镜像后 和 镜像片段的标签 相差（度，rms）：" + "  ".join(f"{k} {rms(v):.1f}" for k, v in ej.items()))
    printer("连杆位置（相对根，毫米，rms）：" + "  ".join(f"{k} {1000 * rms(v):.1f}" for k, v in ep.items()))
    printer("左臂关节带符号的平均差（度）：" + "  ".join(f"{k} {float(np.mean(np.concatenate(v))):+.1f}" for k, v in signed.items()))
    return dict(joints={k: rms(v) for k, v in ej.items()}, links={k: 1000 * rms(v) for k, v in ep.items()}, human_mm=1000 * rms(eh))


if __name__ == "__main__":
    main()
