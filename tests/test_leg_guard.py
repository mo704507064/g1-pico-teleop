"""腿的保护修正：平时不动；偏得多时拉回来；不引入突变；不用还没到的样本。"""
import os

import mujoco
import numpy as np
import pytest

import pico2g1.rotonet as RN
from pico2g1 import leg_guard as LG

XML = os.path.join(os.path.dirname(__file__), "..", "assets", "g1_train_collision.xml"); C = 0.76


@pytest.fixture(scope="module")
def model():
    return mujoco.MjModel.from_xml_path(XML)


def pose(model, knee, hip=-0.6):
    q = np.zeros(36); q[:7] = [0.3, -0.2, 0.7, 1, 0, 0, 0]; q[3:7] = [0.9, 0.1, 0.3, 0.2]; q[3:7] /= np.linalg.norm(q[3:7])
    for s in ("left", "right"):
        for n, v in (("knee", knee), ("hip_pitch", hip)):
            q[model.joint(f"{s}_{n}_joint").qposadr[0]] = v
    return q


def person(model, q):
    """和这个机器人姿态完全对应的人体 17 点（只有髋、膝、踝有意义）。"""
    d = mujoco.MjData(model); d.qpos[:] = q; mujoco.mj_kinematics(model, d); R = np.zeros(9); mujoco.mju_quat2Mat(R, q[3:7]); R = R.reshape(3, 3); H = np.zeros((17, 3)); A = RN.A; o = q[:3] / C
    off = np.stack([LG.OFFSET, LG.OFFSET * [1, -1, 1]])
    for i, (s, n) in enumerate((("l", "left"), ("r", "right"))):
        H[A[s + "_hip"]] = o + R @ [0, 0.09 * (1 - 2 * i), 0]
        for j, (k, b) in enumerate((("_ankle", "_ankle_roll_link"), ("_knee", "_knee_link"))):
            H[A[s + k]] = o + (d.body(n + b).xpos - q[:3] - R @ off[i, j]) / C
    H += o - RN.body_origin(H)
    return H


def test_silent_when_the_network_is_right(model):
    q = pose(model, 1.0); H = person(model, q); g = LG.LegGuard(model); q2 = q.copy(); q2[model.joint("left_knee_joint").qposadr[0]] += np.radians(6)          # 差 6°（脚踝约 3 cm）：正常误差，不管
    assert np.array_equal(g.step(q, H, C), q) and g.active == 0 and np.array_equal(g.step(q2, H, C), q2)


def test_under_bent_knees_are_pulled_back_without_jumps(model):
    q = pose(model, 1.9, -1.2); H = person(model, q); bad = pose(model, 1.2, -1.2); g = LG.LegGuard(model); d = mujoco.MjData(model); Y = [g.step(bad, H, C) for _ in range(60)]; ank = [model.body(s + "_ankle_roll_link").id for s in ("left", "right")]

    def err(x):
        d.qpos[:] = x; mujoco.mj_kinematics(model, d); a = d.xpos[ank].copy(); d.qpos[:] = q; mujoco.mj_kinematics(model, d); return np.linalg.norm(a - d.xpos[ank], axis=1).max()
    assert err(bad) > 0.12 and err(Y[-1]) < 0.09
    dq = np.abs(np.diff(np.array([bad] + Y), axis=0)); assert np.degrees(dq.max()) <= 4.0 + 1e-6 and dq[-1].max() < 1e-3                                    # 每拍不超过 4°，最后停住
    ch = {j for j in range(36) if abs(Y[-1][j] - bad[j]) > 1e-9}; ok = {int(model.joint(f"{s}_{n}_joint").qposadr[0]) for s in ("left", "right") for n in LG.LEGS}
    assert ch and ch <= ok
    good = [g.step(q, H, C) for _ in range(60)]; assert np.abs(good[-1] - q).max() < 1e-4                                                                    # 网络恢复正常后，修正退回到零
    g.reset(); assert np.array_equal(g.step(q, H, C), q)


def test_points_at_uses_only_arrived_samples():
    c = np.array([0.0, 0.011, 0.025, 0.034]); P = np.arange(4.0)[:, None, None] * np.ones((4, 17, 3))
    assert np.allclose(LG.points_at(c, P, np.array([0.018]))[0], 1.5) and np.allclose(LG.points_at(c, P, 0.018, last=1), 1.0) and np.allclose(LG.points_at(c, P, 0.018, last=2), 1.5)
