"""合成配对数据，只用来测试训练和部署流程是否跑通，不代表真实的 PICO → GMR 映射。

做法：随机生成平滑的 G1 关节轨迹和根运动，用正运动学得到各连杆位姿，再按固定规则造出 24 个“人体点”
（位置按比例放缩、朝向乘一个固定偏置）。网络要学的是它的逆映射。
"""
import argparse
import os

import numpy as np

from .features import PICO_NAMES
from .robot_fk import load_kinematic_model


def make_session(model, T, rng, s_root=0.8, k_body=1.25):
    import mujoco
    nj = model.njnt - 1
    t = np.cumsum(rng.uniform(1 / 95, 1 / 85, T))
    lo, hi = model.jnt_range[1:, 0], model.jnt_range[1:, 1]
    mid, half = (lo + hi) / 2, (hi - lo) / 2
    q = np.zeros((T, nj))
    for _ in range(3):
        f = rng.uniform(0.2, 2.5, nj); ph = rng.uniform(0, 2 * np.pi, nj)
        q += rng.uniform(0.05, 0.14, nj) * np.sin(2 * np.pi * f * t[:, None] + ph)
    q = mid + np.clip(q, -0.9, 0.9) * half
    yaw = np.cumsum(rng.normal(0, 0.01, T)) + rng.uniform(-3, 3)
    speed = 0.6 * (1 + np.sin(2 * np.pi * 0.1 * t + rng.uniform(0, 6)))
    xy = np.cumsum(np.stack([np.cos(yaw), np.sin(yaw)], 1) * speed[:, None] * np.gradient(t)[:, None], 0)
    z = 0.75 + 0.04 * np.sin(2 * np.pi * 0.7 * t)
    rp = 0.08 * np.sin(2 * np.pi * rng.uniform(0.3, 1.2, 2) * t[:, None] + rng.uniform(0, 6, 2))
    from scipy.spatial.transform import Rotation
    Rr = Rotation.from_euler("ZYX", np.stack([yaw, rp[:, 0], rp[:, 1]], 1))
    quat = Rr.as_quat()[:, [3, 0, 1, 2]]
    qpos = np.concatenate([xy, z[:, None], quat, q], 1)
    data = mujoco.MjData(model)
    bodies = list(range(1, model.nbody))
    names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) for b in bodies]
    root = int(model.jnt_bodyid[0])
    lh = bodies[[i for i, n in enumerate(names) if "left_hip" in n][0]]
    rh = bodies[[i for i, n in enumerate(names) if "right_hip" in n][0]]
    # 30 个连杆里选 24 个作“人体点”。去掉的 6 个是链条中间的连杆（髋横滚、踝俯仰、腕俯仰），
    # 它们的关节角可以由相邻两个被观测连杆的相对朝向确定；末端连杆全部保留，保证所有关节都可观测。
    skip = ("hip_roll", "ankle_pitch", "wrist_pitch")
    rest = [b for b, n in zip(bodies, names) if b not in (root, lh, rh) and not any(k in n for k in skip)]
    assert len(rest) == 21, f"expected 21 remaining bodies, got {len(rest)}"
    pick = [root, lh, rh] + rest
    off = Rotation.random(24, random_state=7)
    hp, hq = np.zeros((T, 24, 3)), np.zeros((T, 24, 4))
    for i in range(T):
        data.qpos[:] = qpos[i]
        mujoco.mj_kinematics(model, data)
        pel = np.array([xy[i, 0] / s_root, xy[i, 1] / s_root, z[i] * 1.2])
        hp[i] = pel + k_body * (data.xpos[pick] - data.xpos[root])
        hq[i] = (Rotation.from_quat(data.xquat[pick][:, [1, 2, 3, 0]]) * off).as_quat()[:, [3, 0, 1, 2]]
    return dict(t_ns=(t * 1e9).astype(np.int64), human_pos=hp.astype(np.float32), human_quat=hq.astype(np.float32),
                qpos=qpos, names=np.array(PICO_NAMES))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mjcf", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=8); ap.add_argument("--seconds", type=float, default=60)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    m = load_kinematic_model(a.mjcf)
    rng = np.random.default_rng(a.seed)
    for k in range(a.n):
        s = make_session(m, int(a.seconds * 90), rng)
        s["t_ns"] = s["t_ns"] + int(k * 1e12)                 # 各段之间留出时间间隔
        np.savez_compressed(f"{a.out}/synth_{k:03d}.npz", **s)
    print("wrote", a.n, "sessions to", a.out)
