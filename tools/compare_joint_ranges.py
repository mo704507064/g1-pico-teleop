#!/usr/bin/env python3
"""把几个机器人模型文件（MJCF .xml 或 .urdf）的关节活动范围并排列出来，标出和第一个不一样的。只读。

    python3 tools/compare_joint_ranges.py 参考模型.xml 另一个.xml [再一个.urdf ...]

第一个当参考。roto 自带的 assets/unitree_g1/g1_retarget.xml 的范围和宇树公开的 g1_29dof 各版本 URDF（unitree_ros，2026-12 核对）完全一致，可以拿它当参考。
"""
import os, sys
import numpy as np


def ranges(path):
    path = os.path.expanduser(path)
    if path.endswith(".urdf"):
        import xml.etree.ElementTree as ET
        out = {}
        for j in ET.parse(path).getroot().iter("joint"):
            l = j.find("limit")
            if j.get("type") == "revolute" and l is not None:
                out[j.get("name")] = (float(l.get("lower")), float(l.get("upper")))
        return out
    import mujoco
    m = mujoco.MjModel.from_xml_path(path)
    return {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j): (float(m.jnt_range[j, 0]), float(m.jnt_range[j, 1])) for j in range(m.njnt) if m.jnt_type[j] == 3 and m.jnt_limited[j]}


def main(argv=None, printer=print):
    paths = (argv if argv is not None else sys.argv[1:])
    if len(paths) < 2:
        raise SystemExit(__doc__)
    R = [ranges(p) for p in paths]; n_diff = 0
    printer("参考：" + paths[0]); [printer(f"  [{i}] {p}") for i, p in enumerate(paths[1:], 1)]
    printer(f"{'关节（度）':<30}{'参考':<20}" + "".join(f"[{i}]".ljust(22) for i in range(1, len(paths))))
    for n, r in R[0].items():
        row = f"{n:<30}{np.degrees(r[0]):7.1f}..{np.degrees(r[1]):<7.1f}    "
        for o in R[1:]:
            if n not in o:
                row += "（没有这个关节）".ljust(18); n_diff += 1
            else:
                same = np.allclose(o[n], r, atol=2e-3); n_diff += not same
                row += f"{np.degrees(o[n][0]):7.1f}..{np.degrees(o[n][1]):<7.1f} {'  ' if same else '≠ '}   "
        printer(row)
    extra = [(i, sorted(set(o) - set(R[0]))) for i, o in enumerate(R[1:], 1) if set(o) - set(R[0])]
    for i, e in extra:
        printer(f"  [{i}] 多出的关节：{e[:8]}{'…' if len(e) > 8 else ''}")
    printer(f"和参考不一样的共 {n_diff} 处" if n_diff else "所有模型的关节范围和参考一致")
    return n_diff


if __name__ == "__main__":
    main()
