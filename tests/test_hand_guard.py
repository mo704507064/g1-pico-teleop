import os

import mujoco
import numpy as np

from pico2g1.hand_guard import ARM, HandGuard, run

M = mujoco.MjModel.from_xml_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets", "g1_hand_guard.xml"))
J = {M.joint(i).name: M.jnt_qposadr[i] for i in range(1, M.njnt)}


def _q(**k):
    q = np.zeros(36); q[2] = 0.79; q[3] = 1
    for n, v in k.items():
        q[J[n + "_joint"]] = v
    return q


def _depth(q):
    d = mujoco.MjData(M); d.qpos[:] = q; mujoco.mj_kinematics(M, d); g = HandGuard(M); return max(0.0, -min([r for a in g.arm for r, _, _ in _find(d, a[2])], default=0.0))


def _find(d, P):
    return [(mujoco.mj_geomDistance(M, d, a, b, 0.05, np.zeros(6)), a, b) for a, b in P]


IN = dict(left_shoulder_roll=-0.10, left_elbow=1.3, right_shoulder_roll=0.10, right_elbow=1.3)      # 手垂着、压在大腿里


def test_pushes_hand_out_and_only_moves_arms():
    q = _q(**IN); assert _depth(q) > 0.02
    o, act = run(M, np.repeat(q[None], 60, 0)); assert _depth(o[-1]) < 0.002 and act[-1] > 0
    other = [i for i in range(36) if i not in {J[f"{s}_{a}_joint"] for s in ("left", "right") for a in ARM}]; assert np.array_equal(o[:, other], np.repeat(q[None], 60, 0)[:, other])
    assert np.degrees(np.abs(np.diff(o, axis=0))).max() <= 8.0 + 1e-6 and np.abs(o[-1] - o[-2]).max() < 0.01


def test_untouched_when_clear_and_recovers():
    c = _q(left_shoulder_roll=0.8, right_shoulder_roll=-0.8); Q = np.repeat(c[None], 20, 0); o, act = run(M, Q); assert np.array_equal(o, Q) and act.max() == 0
    g = HandGuard(M); [g.step(_q(**IN)) for _ in range(30)]
    Y = [g.step(c) for _ in range(400)]; e = np.abs(np.array(Y) - c).max(1); assert e[60] < 0.15 * e[0] and np.array_equal(Y[-1], c)      # 约 0.4 秒退掉 63%，最后完全退回
    g.step(_q(**IN)); g.reset(); assert np.array_equal(g.step(c), c)
