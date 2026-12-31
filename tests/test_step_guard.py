"""最小步宽保护：脚分开时一点不动、太近时张开、躺/跪时不管、不跳变、不影响支撑脚高度"""
import os
import sys

import mujoco
import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from pico2g1.step_guard import MAX, SLOW, WIDTH, StepGuard, run  # noqa: E402

M = mujoco.MjModel.from_xml_path(os.path.join(ROOT, "assets", "g1_train_collision.xml")); A = {M.joint(i).name: int(M.jnt_qposadr[i]) for i in range(1, M.njnt)}


def pose(roll=0.0, z=0.78, quat=(1, 0, 0, 0)):
    """roll：两条腿往里收多少（弧度）"""
    q = np.zeros(36); q[2] = z; q[3:7] = quat
    for s, k in (("left", 1), ("right", -1)):
        q[A[s + "_hip_pitch_joint"]] = -0.2; q[A[s + "_knee_joint"]] = 0.4; q[A[s + "_ankle_pitch_joint"]] = -0.2; q[A[s + "_hip_roll_joint"]] = -k * roll; q[A[s + "_ankle_roll_joint"]] = k * roll
    return q


def gap(q):
    d = mujoco.MjData(M); d.qpos[:] = q; mujoco.mj_kinematics(M, d); f = d.xpos[[M.body(s + "_ankle_roll_link").id for s in ("left", "right")]]; w, x, y, z = q[3:7]; c, s = 1 - 2 * (y * y + z * z), 2 * (w * z + x * y); n = np.hypot(c, s); return float((f[0] - f[1]) @ [-s / n, c / n, 0]), f[:, 2].min()


def test_wide_stance_untouched():
    Q = np.repeat(pose()[None], 50, 0); o, a = run(M, Q); assert gap(Q[0])[0] > 0.15 and np.array_equal(o, Q) and a.max() == 0


@pytest.mark.parametrize("yaw", [0.0, 1.0, 2.5, -2.0])
def test_narrow_is_opened_whatever_the_heading(yaw):
    Q = np.repeat(pose(0.16, quat=(np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)))[None], 80, 0); o, a = run(M, Q); g0, z0 = gap(Q[0]); g1, z1 = gap(o[-1])
    assert g0 < 0.07 and abs(g1 - SLOW) < 0.01 and abs(z1 - z0) < 2e-3 and a.max() <= MAX
    same = [i for i in range(36) if i != 2 and i not in [A[s + j] for s in ("left", "right") for j in ("_hip_roll_joint", "_ankle_roll_joint")]]; assert np.array_equal(o[:, same], Q[:, same])


def test_no_jump_and_slow_release():
    Q = np.r_[np.repeat(pose()[None], 30, 0), np.repeat(pose(0.16)[None], 60, 0), np.repeat(pose()[None], 400, 0)]; o, a = run(M, Q); da = np.diff(a); assert da.max() < np.radians(2.0) and da.min() > -np.radians(0.2) and a[-1] < 1e-3


@pytest.mark.parametrize("q", [pose(0.16, z=0.2, quat=(np.sqrt(.5), 0, np.sqrt(.5), 0)), pose(0.16, z=0.2, quat=(np.sqrt(.5), 0, -np.sqrt(.5), 0)), pose(0.16, z=0.2, quat=(np.sqrt(.5), np.sqrt(.5), 0, 0))])
def test_lying_down_is_left_alone(q):
    o, a = run(M, np.repeat(q[None], 40, 0)); assert a.max() == 0 and np.array_equal(o[-1], q)


def test_reset_forgets():
    g = StepGuard(M); [g.step(pose(0.16)) for _ in range(50)]; assert g.active > 0.01; g.reset(); assert g.active == 0; assert np.array_equal(g.step(pose()), pose())


def test_running_gets_the_wider_stance():
    """两腿前后快速交替（相对速度约 4 m/s）、脚距只有 5.5 cm：张到接近 WIDTH"""
    Q = np.repeat(pose(0.16)[None], 150, 0); w = 0.45 * np.sin(np.arange(150) * 2 * np.pi / 35)
    for s, k in (("left", 1), ("right", -1)):
        Q[:, A[s + "_hip_pitch_joint"]] += k * w
    o, a = run(M, Q); g = np.array([gap(q)[0] for q in o[60:]]); assert np.array([gap(q)[0] for q in Q[60:]]).min() < 0.07 and g.min() > WIDTH - 0.025
