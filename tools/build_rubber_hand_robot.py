#!/usr/bin/env python3
"""从一个 roto 的 G1 机器人目录（手是 9 cm 长的小球）做一个“橡胶手”版：手换成 PartyMimic / mjlab 训练时用的手部胶囊。

    cd <roto 仓库> && uv run python <本仓库>/tools/build_rubber_hand_robot.py assets/g1_lower assets/g1_lower_rubber

- 胶囊：半径 3.5 cm，手腕坐标系里从 (7, 0, 0) 到 (15, ∓2, 0) cm，也就是手伸到手腕前 18.5 cm；实物橡胶手的网格伸到 17.3 cm。
- 只复制、不改原目录；OUT 必须不存在。其他部位、关节范围、身高比例都和原目录一样。
- 手上的对应点：先按“小球的前后”拉伸到“胶囊的前后”，再由 roto 自己的 build_hand_hull.py 贴到表面，最后 build_colliders.py 重建碰撞体。
"""
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

HANDS = ("left_wrist_yaw_link", "right_wrist_yaw_link"); HULLS = ("left_hand", "right_hand")
A0, A1, RAD = np.array([0.07, 0.0, 0.0]), np.array([0.15, -0.02, 0.0]), 0.035


def capsule(side, n=16, rings=5):
    """胶囊表面的点（两个半球各 rings 圈）。side：0 左、1 右（y 取反）。"""
    a = (A1 - A0) / np.linalg.norm(A1 - A0); u = np.cross(a, [0, 0, 1.0]); u /= np.linalg.norm(u); v = np.cross(a, u); out = []
    for c, s in ((A0, -1.0), (A1, 1.0)):
        for i in range(rings):
            th = 0.5 * np.pi * i / rings
            for k in range(n):
                ph = 2 * np.pi * k / n
                out.append(c + RAD * (np.cos(th) * (np.cos(ph) * u + np.sin(ph) * v) + s * np.sin(th) * a))
        out.append(c + s * RAD * a)
    P = np.array(out)
    return P * [1, -1, 1] if side else P


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    src, dst = Path(sys.argv[1]), Path(sys.argv[2]); tools = Path.cwd() / "tools"
    if not (tools / "build_hand_hull.py").is_file():
        raise SystemExit("要在 roto 仓库的目录下运行")
    if dst.exists():
        raise SystemExit(f"{dst} 已经存在：换一个名字")
    shutil.copytree(src, dst); sys.path.insert(0, str(tools))
    from build_hand_hull import fmt
    from build_retarget_slots import read_mjcf
    z = dict(np.load(dst / "retarget_slots.npz")); xml = dst / str(z["model_file"]); head, root = read_mjcf(xml)
    meshes = {e.get("name"): e for e in root.find("asset").iter("mesh")}
    for k, h in enumerate(HULLS):
        meshes[h].set("vertex", fmt(capsule(k)))
    head = head.replace("Each hand is one sphere on its wrist_yaw link, radius 0.04 m at (0.05, 0, 0)", "Each hand is the hand capsule of public mjlab (rubber hand), radius 0.035 m from (0.07, 0, 0) to (0.15, -/+0.02, 0)")
    xml.write_text(head + ET.tostring(root, encoding="unicode") + "\n")
    if "local_pos" in z:                                                   # 小球 x ∈ [1, 9] cm → 胶囊 x ∈ [3.5, 18.5] cm；y 跟着胶囊的斜度走
        bn = np.array([str(b) for b in z["body_names"]]); lp = np.array(z["local_pos"], float)
        for k, b in enumerate(HANDS):
            m = bn == b; x = 0.035 + (np.clip(lp[m, 0], 0.01, 0.09) - 0.01) / 0.08 * 0.15
            slope = np.clip((x - A0[0]) / (A1[0] - A0[0]), 0, 1) * A1[1] * (-1 if k else 1)
            lp[m, 0], lp[m, 1] = x, lp[m, 1] * RAD / 0.04 + slope; lp[m, 2] *= RAD / 0.04
            print(f"{b}：{int(m.sum())} 个对应点移到长手上")
        z["local_pos"] = lp; np.savez(dst / "retarget_slots.npz", **z)
    subprocess.run([sys.executable, str(tools / "build_hand_hull.py"), str(dst), *HANDS], check=True)
    subprocess.run([sys.executable, str(tools / "build_colliders.py"), str(xml)], check=True)
    print("完成：", dst)


if __name__ == "__main__":
    main()
