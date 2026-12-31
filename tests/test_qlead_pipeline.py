"""训练 → 推理 → 生成预测版动作库 的整条流程（玩具机器人，几百步训练）。"""
import numpy as np
import torch

from qlead.dataset import AugConfig
from qlead.features import DT, HIST
from qlead.make_library import lead_motion
from qlead.motionlib import MotionLib
from qlead.runtime import LeadPredictor

from conftest import TOY


def test_training_beats_hold(toy_ckpt, toy_data):
    """训练几百步后，提前 40 ms 的预测误差应明显小于“不预测”（把 40 ms 前的姿态当作现在）。"""
    pred = LeadPredictor.load(toy_ckpt)
    lib = MotionLib.from_any4hdmi(toy_data / "val")
    e_model, e_hold = [], []
    for i in range(len(lib.len)):
        truth = lib.motion(i)
        out = lead_motion(pred, lib, i, 0.04)
        hold = lib.at(np.full(lib.len[i], i), (np.arange(lib.len[i]) * lib.dt - 0.04)[:, None])[:, 0]
        e_model.append(np.abs(out[20:, 7:] - truth[20:, 7:]).mean()); e_hold.append(np.abs(hold[20:, 7:] - truth[20:, 7:]).mean())
    assert np.mean(e_model) < 0.8 * np.mean(e_hold), (np.mean(e_model), np.mean(e_hold))


def test_lead_library_shape_and_zero_lead(toy_ckpt, toy_data, tmp_path):
    from qlead import make_library
    import sys
    pred = LeadPredictor.load(toy_ckpt)
    lib = MotionLib.from_any4hdmi(toy_data / "val")
    out = lead_motion(pred, lib, 0, 0.0)                                # 提前量为 0、不加噪声 → 与原动作相同
    assert out.shape == lib.motion(0).shape and np.abs(out - lib.motion(0)).max() < 1e-6
    argv = sys.argv
    sys.argv = ["x", "--ckpt", toy_ckpt, "--data", str(toy_data / "val"), "--out", str(tmp_path / "lead"), "--lead", "0.02"]
    try:
        make_library.main()
    finally:
        sys.argv = argv
    lib2 = MotionLib.from_any4hdmi(tmp_path / "lead")
    assert lib2.names == lib.names and np.array_equal(lib2.len, lib.len) and lib2.dt == lib.dt
    assert np.allclose(np.linalg.norm(lib2.q[:, 3:7], axis=1), 1.0, atol=1e-5)
    d = np.abs(lib2.q[:, 7:] - lib.q[:, 7:]).mean()
    assert 1e-4 < d < 0.2                                               # 与真值不同（没有泄漏），但也不离谱


def test_lead_library_is_causal(toy_ckpt, toy_data):
    """预测版第 n 帧只依赖 t_n − lead 及以前的数据：改动之后的数据，前面的输出不变。"""
    pred = LeadPredictor.load(toy_ckpt)
    lib = MotionLib.from_any4hdmi(toy_data / "val")
    m = lib.motion(0).copy()
    cut, lead = 200, 0.04
    m2 = m.copy()
    m2[cut + 1:, 7:] += 0.5                                             # 改动第 cut 帧之后的全部数据
    a = lead_motion(pred, MotionLib([m], lib.dt), 0, lead)
    b = lead_motion(pred, MotionLib([m2], lib.dt), 0, lead)
    k = int(round(lead / lib.dt))
    assert np.abs(a[: cut + k + 1] - b[: cut + k + 1]).max() < 1e-9      # 第 cut + k 帧的历史终点正好是第 cut 帧
    assert np.abs(a[cut + k + 1:] - b[cut + k + 1:]).max() > 1e-3


def test_online_matches_batch(toy_ckpt, toy_data):
    """在线逐帧 push（50 Hz，正好落在 20 ms 网格上）与批量推理结果一致。"""
    pred = LeadPredictor.load(toy_ckpt)
    lib = MotionLib.from_any4hdmi(toy_data / "val")
    m = lib.motion(1)
    batch = lead_motion(pred, lib, 1, 0.02)
    k = 1
    for n in range(120):
        pred.push(n * DT, m[n])
        if n >= HIST:
            q = pred.predict(0.02)
            assert np.abs(q - batch[n + k]).max() < 1e-5, n               # 在第 n 帧做的预测 = 预测版的第 n + 1 帧


def test_online_irregular_rate_and_gaps(toy_ckpt, toy_data):
    """90 Hz 带抖动的输入：输出有限、接近真值；中断超过 0.25 s 后历史清空。"""
    pred = LeadPredictor.load(toy_ckpt)
    lib = MotionLib.from_any4hdmi(toy_data / "val")
    rng = np.random.default_rng(0)
    t = np.cumsum(rng.uniform(0.008, 0.014, 400)) + 1.0
    obs = lib.at(np.zeros(len(t), int), t[:, None])[:, 0]
    truth = lib.at(np.zeros(len(t), int), (t + 0.02)[:, None])[:, 0]
    err = []
    for i in range(len(t)):
        pred.push(t[i], obs[i])
        q = pred.predict(0.02)
        assert np.all(np.isfinite(q))
        if i > 40:
            err.append(np.abs(q[7:] - truth[i, 7:]).mean())
    hold = np.abs(obs[41:, 7:] - truth[41:, 7:]).mean()
    assert np.mean(err) < hold
    assert pred.predict(0.0) is not None and np.allclose(pred.predict(0.0), obs[-1])
    n_before = len(pred.buf)
    pred.push(t[-1] + 1.0, obs[-1])                                      # 中断 1 s
    assert n_before > 5 and len(pred.buf) == 1


def test_torch_lead_matches_numpy(toy_ckpt, toy_data):
    from qlead.torch_lead import TorchLead, quat_to_mat
    from qlead.features import quat_to_mat as np_q2m
    pred = LeadPredictor.load(toy_ckpt)
    tl = TorchLead(toy_ckpt, TOY)
    lib = MotionLib.from_any4hdmi(toy_data / "val")
    mid = np.array([0, 1, 2, 3]); t = np.array([3.0, 4.0, 5.0, 6.0])
    hist = lib.at(mid, t[:, None] - DT * np.arange(HIST - 1, -1, -1)[None])
    T = lambda a: torch.tensor(a, dtype=torch.float32)
    for lead, tol in ((0.02, 2e-5), (0.04, 2e-5), (0.03, 2e-4), (0.0, 1e-6)):
        ref = pred.predict_batch(hist, lead) if lead > 0 else hist[:, -1]
        p, R, q = tl(T(hist[..., :3]), quat_to_mat(T(hist[..., 3:7])), T(hist[..., 7:]), lead)
        assert np.abs(p.numpy() - ref[:, :3]).max() < tol + 2e-6
        assert np.abs(q.numpy() - ref[:, 7:]).max() < tol + 2e-6
        assert np.abs(R.numpy() - np_q2m(ref[:, 3:7])).max() < 10 * tol + 1e-5


def test_torch_lead_body_pose_matches_mujoco(toy_ckpt, toy_data, toy_model):
    import mujoco
    from qlead.torch_lead import TorchLead, quat_to_mat
    tl = TorchLead(toy_ckpt, TOY)
    lib = MotionLib.from_any4hdmi(toy_data / "val")
    q = lib.motion(0)[[50, 150, 300]]
    T = lambda a: torch.tensor(a, dtype=torch.float32)
    pos, R = tl.body_pose(T(q[:, :3]), quat_to_mat(T(q[:, 3:7])), T(q[:, 7:]), "torso_link")
    d = mujoco.MjData(toy_model)
    bid = mujoco.mj_name2id(toy_model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
    for i in range(3):
        d.qpos[:] = q[i]; mujoco.mj_kinematics(toy_model, d)
        assert np.abs(pos[i].numpy() - d.xpos[bid]).max() < 1e-5
        assert np.abs(R[i].numpy() - d.xmat[bid].reshape(3, 3)).max() < 1e-5


def test_noise_helper_magnitudes():
    from qlead.torch_lead import TorchLead
    torch.manual_seed(0)
    p, R, q = torch.zeros(2000, 3), torch.eye(3).expand(2000, 3, 3), torch.zeros(2000, 9)
    p2, R2, q2 = TorchLead.add_noise(p, R, q, 0.005, 0.0015, 0.004)
    assert abs(q2.std().item() - 0.005) < 5e-4 and abs(p2.std().item() - 0.0015) < 2e-4
    ang = torch.acos(((R2.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1, 1))
    assert abs(ang.mean().item() - 0.004 * 1.596) < 6e-4               # 三维高斯向量模长的均值 = 1.596 σ
    assert torch.allclose(R2 @ R2.transpose(1, 2), torch.eye(3).expand(2000, 3, 3), atol=1e-5)
