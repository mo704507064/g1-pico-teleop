import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation as Rot, Slerp

from integration.mimiclite.late_ref import late_frame, lerp_at, quat_at, sample_lateness
from integration.sim2real.late_extrap import late_extrapolate

DT = 0.02
F64 = torch.float64                                             # 不改全局默认精度：那会影响同一进程里的其他测试


def _grid(n, k=3, j=6, seed=0):
    """随机的相邻格点帧：位置、朝向（相邻帧相差不大）、关节角。"""
    rng = np.random.default_rng(seed)
    pos = np.cumsum(rng.normal(0, 0.02, (n, k, 3)), axis=1)
    joint = np.cumsum(rng.normal(0, 0.05, (n, k, j)), axis=1)
    quat = np.zeros((n, k, 4))
    for i in range(n):
        r = Rot.random(random_state=rng.integers(1 << 30))
        for t in range(k):
            r = Rot.from_rotvec(rng.normal(0, 0.05, 3)) * r
            quat[i, t] = r.as_quat(scalar_first=True)
    return pos, quat, joint


def _angle(a, b):
    return (Rot.from_quat(np.asarray(a), scalar_first=True).inv() * Rot.from_quat(np.asarray(b), scalar_first=True)).magnitude()


def test_interpolation_between_grid_frames_matches_scipy():
    pos, quat, joint = _grid(50)
    u = np.random.default_rng(1).uniform(-2, 0, 50)
    got_p = lerp_at(torch.tensor(pos), torch.tensor(u)).numpy()
    got_q = quat_at(torch.tensor(quat), torch.tensor(u)).numpy()
    for i in range(50):
        t = u[i] + 2.0                                           # 在 [0, 2] 里的位置
        k = min(int(np.floor(t)), 1); a = t - k
        assert np.allclose(got_p[i], pos[i, k] + a * (pos[i, k + 1] - pos[i, k]), atol=1e-12)
        ref = Slerp([0, 1, 2], Rot.from_quat(quat[i], scalar_first=True))(t)
        assert _angle(got_q[i], ref.as_quat(scalar_first=True)) < 1e-9
    for k, uu in enumerate((-2.0, -1.0, 0.0)):                   # 格点上取回原帧
        assert np.allclose(lerp_at(torch.tensor(joint), torch.full((50,), uu, dtype=F64)).numpy(), joint[:, k], atol=1e-12)
        assert _angle(quat_at(torch.tensor(quat), torch.full((50,), uu, dtype=F64)).numpy(), quat[:, k]).max() < 1e-9


def test_constant_velocity_motion_is_recovered_exactly():
    n, rng = 40, np.random.default_rng(2)
    v, vj, w = rng.normal(0, 1, (n, 3)), rng.normal(0, 2, (n, 5)), rng.normal(0, 1.5, (n, 3))
    q0 = Rot.random(n, random_state=3)
    t = np.array([-2, -1, 0]) * DT
    pos = v[:, None] * t[None, :, None]
    joint = vj[:, None] * t[None, :, None]
    quat = np.stack([(Rot.from_rotvec(w * tt) * q0).as_quat(scalar_first=True) for tt in t], axis=1)
    over = torch.tensor(rng.uniform(0.0, 0.012, n)); base = torch.tensor(rng.uniform(0.008, 0.014, n))
    p, q, j = late_frame(torch.tensor(pos), torch.tensor(quat), torch.tensor(joint), over, base, DT)
    assert np.allclose(p.numpy(), 0.0, atol=1e-12) and np.allclose(j.numpy(), 0.0, atol=1e-12)
    assert _angle(q.numpy(), q0.as_quat(scalar_first=True)).max() < 1e-9


def test_same_answer_as_the_deployment_code():
    """同样的两帧、同样的时刻：训练端（torch）和部署端（numpy，sim2real 补丁用的那份）给出同一帧。"""
    n = 30
    pos, quat, joint = _grid(n, seed=5)
    rng = np.random.default_rng(6)
    over, base = rng.uniform(0.001, 0.012, n), rng.uniform(0.008, 0.014, n)
    p, q, j = late_frame(torch.tensor(pos), torch.tensor(quat), torch.tensor(joint), torch.tensor(over), torch.tensor(base), DT)
    for i in range(n):
        frames = []
        for tt in (-(over[i] + base[i]), -over[i]):              # 发布端发来的两帧：前一帧、最新一帧
            u = tt / DT + 2.0
            k = min(int(np.floor(u)), 1); a = u - k
            rq = Slerp([0, 1, 2], Rot.from_quat(quat[i], scalar_first=True))(u).as_quat(scalar_first=True)
            frames.append((joint[i, k] + a * (joint[i, k + 1] - joint[i, k]), (pos[i, k] + a * (pos[i, k + 1] - pos[i, k]))[None], rq[None]))
        ts = [int(round(-(over[i] + base[i]) * 1e9)) + 10**9, int(round(-over[i] * 1e9)) + 10**9]
        out = (np.zeros((1, 6)), np.zeros((1, 6)), np.zeros((1, 1, 3)), np.zeros((1, 1, 3)), np.zeros((1, 1, 4)), np.zeros((1, 1, 3)))
        n_ex, n_cap = late_extrapolate(ts, np.array([10**9]), [f[0] for f in frames], [f[1] for f in frames], [f[2] for f in frames],
                                       *out, max_extrap_ns=20_000_000, min_base_ns=1_000_000)
        assert (n_ex, n_cap) == (1, 0)
        assert np.allclose(out[0][0], j[i].numpy(), atol=1e-7) and np.allclose(out[2][0, 0], p[i].numpy(), atol=1e-7)
        assert _angle(out[4][0, 0], q[i].numpy()) < 1e-6


def test_noise_is_applied_and_bounded():
    n = 4000
    pos, quat, joint = np.zeros((n, 3, 3)), np.tile([1.0, 0, 0, 0], (n, 3, 1)), np.zeros((n, 3, 6))
    over, base = torch.full((n,), 0.010, dtype=F64), torch.full((n,), 0.010, dtype=F64)       # 外推比例 r = 1
    g = torch.Generator().manual_seed(0)
    p, q, j = late_frame(torch.tensor(pos), torch.tensor(quat), torch.tensor(joint), over, base, DT, noise=(0.01, 0.005, 0.02), generator=g)
    # 最新一帧的噪声放大 1 + r 倍，前一帧的放大 r 倍：上界是 (1 + 2r) × 噪声幅度
    assert 0.0 < j.abs().max() <= 0.01 * 3 + 1e-12 and j.abs().mean() > 0.005
    assert 0.0 < p.norm(dim=-1).max() <= 0.005 * 3 + 1e-12
    ang = _angle(q.numpy(), np.tile([1.0, 0, 0, 0], (n, 1)))
    assert 0.0 < ang.max() <= 0.02 * 3 + 1e-9
    assert abs(float(j.mean())) < 0.001                                  # 没有系统偏差


def test_sample_lateness_ranges():
    g = torch.Generator().manual_seed(0)
    mask, over, base = sample_lateness(20000, 0.3, 0.012, (0.008, 0.014), generator=g)
    assert abs(float(mask.double().mean()) - 0.3) < 0.02
    assert float(over.min()) >= 0.0 and float(over.max()) <= 0.012 and float(base.min()) >= 0.008 and float(base.max()) <= 0.014
    assert float((over + base).max()) <= 2 * DT                          # 两帧都落在目标帧之前的两个格点间隔内
