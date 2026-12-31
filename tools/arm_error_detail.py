#!/usr/bin/env python3
"""留出片段上手臂误差的明细：关节角差得多，是手真的放错了位置，还是同一个手臂姿态的另一组关节角？

    python3 tools/arm_error_detail.py --ckpt A.pt B.pt --pairs ~/roto_pairs_v2/small --groups roto_amass_hard roto_high_dynamic_sequences --mjcf <g1_retarget.xml>

肩有三个关节，手臂举过头或贴着身体时，差别很大的几组关节角可以给出几乎相同的手臂位置。只看关节角的误差会把这种情况算成大误差。
这里每段、每个网络给出：肩三个关节和肘的角度误差；肘、前臂末端相对躯干的位置误差（躯干自己的坐标系里，毫米）；
以及这些误差在“朝向不可信”（髋连线接近竖直）的时刻和其余时刻分别是多少。留出片段的选法和训练脚本相同；只读这几个数据集所在的目录，很快。
"""
import argparse
import importlib.util
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))


def main(argv=None, printer=print):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True, nargs="+"); ap.add_argument("--pairs", required=True, nargs="+"); ap.add_argument("--mjcf", required=True)
    ap.add_argument("--groups", nargs="*", default=None); ap.add_argument("--val-frac", type=float, default=0.02); ap.add_argument("--max-check-mm", type=float, default=35.0)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--all", action="store_true", help="不按留出筛选（只为试工具）")
    a = ap.parse_args(argv)
    import mujoco, torch
    import pico2g1.rotonet as RN, pico2g1.train_rotonet as TR
    from pico2g1.model import make_net
    spec = importlib.util.spec_from_file_location("cmp_lafan1", os.path.join(HERE, "compare_gmr_vs_net_lafan1.py")); C = importlib.util.module_from_spec(spec); spec.loader.exec_module(C)
    torch.set_num_threads(1)
    pairs = TR.load_pairs([os.path.expanduser(d) for d in a.pairs], max_check_mm=a.max_check_mm)
    mm = mujoco.MjModel.from_xml_path(os.path.expanduser(a.mjcf)); data = mujoco.MjData(mm); m = TR.load_kinematic_model(os.path.expanduser(a.mjcf))
    jn = [mujoco.mj_id2name(mm, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(1, mm.njnt)]; bid = lambda n: mujoco.mj_name2id(mm, mujoco.mjtObj.mjOBJ_BODY, n)
    torso = bid("torso_link"); links = {s: (bid(f"{s}_elbow_link"), bid(f"{s}_wrist_roll_link")) for s in ("left", "right")}
    jgrp = {k: [i for i, n in enumerate(jn) if k in n] for k in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow")}
    legs = [i for i, n in enumerate(jn) if any(k in n for k in ("hip", "knee", "ankle"))]; wrist = [i for i, n in enumerate(jn) if "wrist" in n]

    def arm_points(q):
        """各拍：肘、前臂末端相对躯干的位置（躯干坐标系），(N, 4, 3)；以及肘是否高过肩 (N,)。"""
        out = np.zeros((len(q), 4, 3)); up = np.zeros(len(q), bool)
        for i, qq in enumerate(q):
            data.qpos[:] = qq; data.qpos[7 + np.array(wrist)] = 0.0; mujoco.mj_kinematics(mm, data)
            R, o = data.xmat[torso].reshape(3, 3), data.xpos[torso]
            out[i] = [R.T @ (data.xpos[b] - o) for s in ("left", "right") for b in links[s]]
            up[i] = max(out[i, 0, 2], out[i, 2, 2]) > 0.25                    # 肘比躯干原点高 25 cm 以上：手臂举过肩
        return out, up

    nets = {}
    for path in a.ckpt:
        ck = torch.load(os.path.expanduser(path), map_location="cpu", weights_only=False)
        net = make_net(int(ck["K"]) * RN.F_DIMS[ck["feat"]] + int(ck.get("n_prev", RN.N_PREV)) * RN.N_OUT + 1, RN.N_OUT, ck["d"], ck["layers"], ck.get("arch")); net.load_state_dict(ck["state"]); net.eval()
        nets[os.path.basename(os.path.dirname(os.path.abspath(os.path.expanduser(path))))] = (ck, net)
    rms = lambda x: float(np.sqrt(np.mean(np.square(x)))) if np.size(x) else float("nan")
    for g in sorted({p["group"] for p in pairs}):
        if a.groups and g not in a.groups:
            continue
        ps = [p for p in pairs if p["group"] == g]
        val = ps if a.all else TR.split_by_motion(ps, max(a.val_frac, min(0.2, 20.0 / max(len(ps), 1))), a.seed)[1]
        printer(f"\n{g}：{len(ps)} 段里留出 {len(val)} 段")
        printer(f"{'片段 / 网络':<58}{'肩俯仰':>7}{'肩横滚':>7}{'肩偏航':>7}{'肘':>6} ° |{'肘位置':>7}{'前臂末端':>8} mm |{'举过肩时':>8}{'其余':>6} mm |{'朝向不可信时':>10}{'其余':>6} mm |{'腿':>5} °")
        for p in val:
            printer(f"  {p['name'][-56:]}  （{min(p['t_h'][-1], p['t_r'][-1]):.0f} 秒）")
            for k, (ck, net) in nets.items():
                tc, q, _, aux = C.run_network(ck, net, p, m, np.random.default_rng(a.seed))
                lead = 20; tc, q = tc[lead:], q[lead:]; hip = aux["hip"][lead:]
                ref = RN.interp_qpos(p["t_r"], p["qpos"], tc)
                e = np.degrees(q[:, 7:] - ref[:, 7:]); pa, _ = arm_points(q); pr, up = arm_points(ref)
                d = 1000 * np.linalg.norm(pa - pr, axis=-1); low = hip < 0.6
                printer(f"    {k:<54}" + "".join(f"{rms(e[:, jgrp[x]]):>8.1f}" for x in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw")) + f"{rms(e[:, jgrp['elbow']]):>7.1f}   |"
                        f"{rms(d[:, [0, 2]]):>8.0f}{rms(d[:, [1, 3]]):>10.0f}    |{rms(d[up][:, [1, 3]]):>9.0f}{rms(d[~up][:, [1, 3]]):>8.0f}    |{rms(d[low][:, [1, 3]]):>11.0f}{rms(d[~low][:, [1, 3]]):>8.0f}    |{rms(e[:, legs]):>6.1f}"
                        f"   （举过肩 {100 * up.mean():.0f}% 的时间，朝向不可信 {100 * low.mean():.0f}%）")


if __name__ == "__main__":
    main()
