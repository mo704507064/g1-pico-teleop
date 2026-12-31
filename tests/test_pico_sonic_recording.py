import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as Rot

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import pico_sonic_recording as S  # noqa: E402


def test_inverse_of_sonic_conversion_recovers_what_gmr_would_get():
    """随机的 PICO 原始朝向 → 按 SONIC 的做法变成记录格式 → 反推：应等于 GMR 对同一份原始数据做坐标变换后的朝向。"""
    rng = np.random.default_rng(0)
    T = 20
    raw = np.stack([Rot.random(T, random_state=int(rng.integers(1 << 30))).as_quat(scalar_first=True) for _ in range(24)], 1)   # (T, 24, 4)
    pose, root = S.sonic_from_raw(raw)
    joints = rng.normal(0, 0.3, (T, 24, 3))
    pos, quat = S.gmr_input_from_sonic(pose, joints, root)
    rx = Rot.from_euler("x", 90, degrees=True)                           # GMR 的 coordinate_transform_unity_data：左乘 Rx(90°)
    for j in range(S.N_USED):
        want = rx * Rot.from_quat(raw[:, j], scalar_first=True)
        got = Rot.from_quat(quat[:, j], scalar_first=True)
        assert (want.inv() * got).magnitude().max() < 1e-9, j
    assert pos.shape == (T, 22, 3) and np.allclose(pos[:, 0, :2], 0.0)   # 根在原点上方
    assert np.allclose(np.minimum(pos[:, 10, 2], pos[:, 11, 2]), 0.0)    # 较低的脚在地面
    q_rec = Rot.from_quat(root, scalar_first=True)
    rel = joints - joints[:, :1]
    assert np.allclose(pos[:, 5] - pos[:, 0], q_rec.apply(rel[:, 5]))    # 相对位置只是转回世界系


def test_rest_pose_orientation():
    """记录里根朝向为单位四元数、各关节不转时：GMR 拿到的根朝向 = B · Ry(180°)，所有关节相同。"""
    pose = np.zeros((1, 21, 3)); root = np.array([[1.0, 0, 0, 0]])
    _, quat = S.gmr_input_from_sonic(pose, np.zeros((1, 24, 3)), root)
    want = Rot.from_quat([0.5, 0.5, 0.5, 0.5], scalar_first=True) * Rot.from_euler("y", 180, degrees=True)
    for j in range(S.N_USED):
        assert (want.inv() * Rot.from_quat(quat[0, j], scalar_first=True)).magnitude() < 1e-12
    assert len(S.PICO_BODY_NAMES) == 24 and len(S.SMPL_PARENTS) == 24
