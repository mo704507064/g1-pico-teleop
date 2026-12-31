"""重定向网络（pico2g1）的基础检查，用玩具机器人。"""
import mujoco
import numpy as np
import torch

from pico2g1.robot_fk import TorchFK


def test_torch_fk_matches_mujoco(toy_model):
    fk = TorchFK(toy_model)
    rng = np.random.default_rng(0)
    d = mujoco.MjData(toy_model)
    for _ in range(5):
        q = np.zeros(toy_model.nq)
        q[:3] = rng.normal(0, 1, 3)
        quat = rng.normal(0, 1, 4); q[3:7] = quat / np.linalg.norm(quat)
        q[7:] = rng.uniform(toy_model.jnt_range[1:, 0], toy_model.jnt_range[1:, 1])
        d.qpos[:] = q; mujoco.mj_kinematics(toy_model, d)
        R = torch.tensor(d.xmat[fk.root].reshape(1, 3, 3), dtype=torch.float32)
        P, Rb = fk(torch.tensor(q[None, :3], dtype=torch.float32), R, torch.tensor(q[None, 7:], dtype=torch.float32), return_rot=True)
        assert np.abs(P[0].numpy() - d.xpos[1:]).max() < 1e-5
        assert np.abs(Rb[0].numpy() - d.xmat[1:].reshape(-1, 3, 3)).max() < 1e-5
    assert fk.joint_names[0] == "waist_yaw_joint" and len(fk.joint_names) == 9


def test_pico_feature_roundtrip():
    from pico2g1.features import decode_output, encode_target_batch
    rng = np.random.default_rng(0)
    q = np.zeros((4, 16)); q[:, :3] = rng.normal(0, 1, (4, 3))
    quat = rng.normal(0, 1, (4, 4)); q[:, 3:7] = quat / np.linalg.norm(quat, axis=1, keepdims=True)
    q[:, 7:] = rng.normal(0, 0.5, (4, 9))
    origin, yaw, s = rng.normal(0, 1, (4, 2)), rng.uniform(-3, 3, 4), 0.8
    y = encode_target_batch(q, origin, yaw, s)
    for i in range(4):
        back = decode_output(y[i], (origin[i], yaw[i]), s)
        sgn = np.sign(back[3:7] @ q[i, 3:7])
        assert np.abs(back[:3] - q[i, :3]).max() < 1e-5 and np.abs(sgn * back[3:7] - q[i, 3:7]).max() < 1e-5
        assert np.abs(back[7:] - q[i, 7:]).max() < 1e-5
