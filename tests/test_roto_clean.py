import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")
from pico2g1 import roto_clean as RC

XML = """<mujoco><compiler angle="radian"/><worldbody><body name="pelvis" pos="0 0 0.8"><freejoint/><geom size="0.05"/>
  <body name="foot" pos="0 0.1 -0.76"><joint name="j" axis="0 1 0"/><geom size="0.02"/></body></body></worldbody></mujoco>"""


def test_resample_keeps_endpoints_and_unit_quaternions():
    T = 51; q = np.zeros((T, 8)); q[:, 0] = np.linspace(0, 1, T); q[:, 3] = np.cos(np.linspace(0, 0.5, T)); q[:, 6] = np.sin(np.linspace(0, 0.5, T)); q[:, 7] = np.linspace(0, 1, T)
    q[25:, 3:7] *= -1                                                        # 四元数中途变号（同一个朝向）：插值不能因此绕远路
    r = RC.resample_qpos(q, 50.0, 30.0)
    assert len(r) == 31 and abs(r[-1, 0] - 1.0) < 1e-9 and np.allclose(np.linalg.norm(r[:, 3:7], axis=1), 1.0)
    assert np.allclose(r[:, 0], np.linspace(0, 1, 31)) and np.all(np.abs(np.diff(np.arctan2(np.abs(r[:, 6]), np.abs(r[:, 3])))) < 0.03)


def test_slot_tracks_follow_the_bodies():
    m = mujoco.MjModel.from_xml_string(XML)
    slots = dict(body_names=np.array(["pelvis", "foot", "foot"]), local_pos=np.array([[0, 0, 0.1], [0.1, 0, 0], [0, 0, -0.02]]), local_normals=np.array([[0, 0, 1.0], [1.0, 0, 0], [0, 0, -1.0]]))
    q = np.zeros((2, 8)); q[:, 2] = 0.8; q[:, 3] = 1.0; q[1, 7] = np.pi / 2                 # 第二帧脚绕 y 轴转 90°
    P, N = RC.slot_tracks(m, q, slots)
    assert np.allclose(P[0], [[0, 0, 0.9], [0.1, 0.1, 0.04], [0, 0.1, 0.02]]) and np.allclose(N[0], slots["local_normals"])
    assert np.allclose(P[1, 1], [0, 0.1, 0.04 - 0.1], atol=1e-9) and np.allclose(N[1, 1], [0, 0, -1.0], atol=1e-9)
    with pytest.raises(ValueError):
        RC.slot_tracks(m, q, dict(slots, body_names=np.array(["pelvis", "nope", "foot"])))
