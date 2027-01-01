"""标签里补抬脚高度（pico2g1/lift.py）：低的补上，踩着的、够高的、躺着的不动；只动这条腿，脚的水平位置和朝向不变"""
import os

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")
from pico2g1 import lift as L
from pico2g1.rotonet import A, FLAT_FOOT_DOWN

XML = os.path.join(os.path.dirname(__file__), "..", "assets", "g1_train_collision.xml")


def made(top=0.05, n=200, flat=True):
    """机器人原地抬左脚，最高 top 米；→ 标签、机器人左脚底高度、脚的位置和朝向"""
    u = np.sin(np.pi * np.clip((np.arange(n) - 60) / 40, 0, 1)) ** 2; k = 0.3 + 2.0 * np.sqrt(top) * u; q = np.zeros((n, 36)); q[:, 3] = 1
    for j, x in ((7, -k / 2), (10, k), (11, -k / 2), (13, -0.15), (16, 0.3), (17, -0.15)):
        q[:, j] = x
    m = mujoco.MjModel.from_xml_path(XML); d = mujoco.MjData(m); q[:, 2] = 0.8; h = feet(m, d, q)[0]; q[:, 2] -= h[:, 1]; return q, m, d


def feet(m, d, q):
    H, X, R = [], [], []
    for x in q:
        d.qpos[:] = x; mujoco.mj_kinematics(m, d); b = [m.body(s + "_ankle_roll_link").id for s in ("left", "right")]; X.append(d.xpos[b].copy()); R.append(d.xmat[b].copy()); H.append([(L.SOLE @ d.xmat[i].reshape(3, 3).T + d.xpos[i])[:, 2].min() for i in b])
    return np.array(H), np.array(X), np.array(R)


def human(h, leg=0.8, low=0.08):
    """真人：左脚离地 h（机器人尺寸）"""
    P = np.zeros((len(h), 17, 3)); P[:, L.ANK, 2] = low; P[:, L.TOE, 0] = 0.13; P[:, L.TOE, 2] = low - np.hypot(0.13, 0.0) / np.cos(FLAT_FOOT_DOWN) * np.sin(FLAT_FOOT_DOWN); up = h * leg / L.LEG; P[:, A["l_ankle"], 2] += up; P[:, A["l_toe"], 2] += up; return P, low, leg


def test_low_steps_are_raised_and_nothing_else_moves():
    q, m, d = made(0.05); H, X, R = feet(m, d, q); t = np.arange(len(q)) * 0.02; want = 1.35 * H[:, 0]; P, low, leg = human(want); o = L.lift(t, q, t, P, low, leg, XML); H2, X2, R2 = feet(m, d, o)
    assert H[:, 0].max() > 0.03 and H[:, 0].max() / want.max() < 0.76 and H2[:, 0].max() / want.max() > 0.93                                # 补到九成三以上
    assert np.array_equal(o[:, :7], q[:, :7]) and np.array_equal(o[:, 13:], q[:, 13:]) and np.abs(X2[:, 0, :2] - X[:, 0, :2]).max() < 3e-3 and np.abs(R2 - R).max() < 0.02       # 骨盆、另一条腿、上身一点不动，脚的水平位置和朝向不变
    still = H[:, 0] < 1e-4; assert np.abs(o[still] - q[still]).max() < 0.03 and np.abs(np.diff(o[:, 7:13], 2, axis=0)).max() < 1.5 * np.abs(np.diff(q[:, 7:13], 2, axis=0)).max() + 0.01


def test_high_low_enough_and_lying_are_left_alone():
    q, m, d = made(0.05); H = feet(m, d, q)[0]; t = np.arange(len(q)) * 0.02; P, low, leg = human(0.9 * H[:, 0]); assert np.array_equal(L.lift(t, q, t, P, low, leg, XML), q)                # 已经比人高
    P, low, leg = human(1.35 * H[:, 0]); x = q.copy(); x[:, 2] = 0.3; assert np.array_equal(L.lift(t, x, t, P, low, leg, XML), x)                                              # 骨盆很低：不是在走
    P, low, leg = human(0.25 * (H[:, 0] > 0.03)); o = L.lift(t, q, t, P, low, leg, XML); k = H[:, 0] > 0.03; assert np.abs(o[k] - q[k]).max() < 0.12                                          # 人抬到 25 厘米：不归这里管
