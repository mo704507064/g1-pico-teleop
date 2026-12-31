"""快速求解器的单元测试（玩具机器人，不需要 GMR）。和 GMR 的对比见 tools/verify_fast_retarget.py。"""
import mujoco
import numpy as np
import pytest
from scipy.optimize import least_squares

from fastik.solver import FastIK, _rotvec

FRAMES = [("pelvis", 10.0, 5.0), ("left_foot_link", 100.0, 10.0), ("right_foot_link", 100.0, 10.0), ("torso_link", 0.0, 10.0),
          ("left_shoulder_link", 0.0, 10.0), ("right_shoulder_link", 0.0, 10.0),
          ("left_elbow_link", 0.0, 10.0), ("right_elbow_link", 0.0, 10.0), ("left_knee_link", 10.0, 5.0), ("right_knee_link", 10.0, 5.0)]


def _rand_q(m, rng, scale=0.8):
    q = np.zeros(m.nq)
    q[:3] = rng.normal(0, 0.3, 3) + [0, 0, 0.8]
    quat = rng.normal(0, 1, 4); q[3:7] = quat / np.linalg.norm(quat)
    mid, half = m.jnt_range[1:].mean(1), np.diff(m.jnt_range[1:], axis=1)[:, 0] / 2
    q[7:] = mid + scale * half * rng.uniform(-1, 1, m.nq - 7)
    return q


def _targets(m, ik, q):
    d = mujoco.MjData(m); d.qpos[:] = q; mujoco.mj_kinematics(m, d)
    return d.xpos[ik.bid].copy(), d.xmat[ik.bid].reshape(-1, 3, 3).copy()


def _small_rot(v):
    R = np.zeros(9); a = np.linalg.norm(v)
    mujoco.mju_quat2Mat(R, np.r_[np.cos(a / 2), np.sin(a / 2) * v / max(a, 1e-12)])
    return R.reshape(3, 3)


def test_rotvec():
    rng = np.random.default_rng(0)
    for ang in (1e-9, 0.3, 2.0, np.pi - 1e-5, np.pi):
        ax = rng.normal(0, 1, 3); ax /= np.linalg.norm(ax)
        v = _rotvec(_small_rot(ax * ang)[None])[0]
        assert abs(np.linalg.norm(v) - ang) < 1e-5
        if ang > 1e-6:
            assert abs(abs(v @ ax) / ang - 1) < 1e-5


def test_recovers_pose_warm_and_cold(toy_model):
    ik = FastIK(toy_model, FRAMES)
    rng = np.random.default_rng(1)
    for _ in range(20):
        q_true = _rand_q(toy_model, rng)
        tp, tR = _targets(toy_model, ik, q_true)
        q0 = q_true.copy(); q0[7:] += rng.normal(0, 0.15, toy_model.nq - 7); q0[:3] += 0.05      # 上一帧附近
        q, info = ik.solve(q0, tp, tR)
        assert info.converged and info.iters <= 12 and info.cost < 1e-12
        assert info.pos_err < 1e-6 and info.rot_err < 1e-6
    q_true = _rand_q(toy_model, rng, 0.5)
    tp, tR = _targets(toy_model, ik, q_true)
    q, info = ik.solve(np.r_[0, 0, 0.8, 1, 0, 0, 0, toy_model.jnt_range[1:].mean(1)], tp, tR)       # 冷启动
    assert info.cost < 1e-10


def test_matches_bounded_least_squares(toy_model):
    """目标互相不一致、且有关节顶到限位时，结果应与通用的带界最小二乘（scipy）在同一个目标函数上的最优值一致。"""
    m = toy_model
    ik = FastIK(m, FRAMES, max_iter=200, tol=1e-10, ftol=1e-14)
    rng = np.random.default_rng(2)
    d = mujoco.MjData(m)
    lo, hi = m.jnt_range[1:, 0], m.jnt_range[1:, 1]

    def resid(x, q_ref, tp, tR):                                       # x：相对 q_ref 的切空间增量
        q = q_ref.copy(); mujoco.mj_integratePos(m, q, x, 1.0)
        d.qpos[:] = q; mujoco.mj_kinematics(m, d)
        ep = (tp - d.xpos[ik.bid]) * ik.cp[:, None]
        er = _rotvec(tR @ d.xmat[ik.bid].reshape(-1, 3, 3).transpose(0, 2, 1)) * ik.cr[:, None]
        return np.concatenate([ep.ravel(), er.ravel()])

    n_limit_cases = 0
    for trial in range(12):
        q_true = _rand_q(m, rng, 1.0 if trial % 2 else 0.6)            # 一半的试验把关节放在限位附近
        tp, tR = _targets(m, ik, q_true)
        tp = tp[0] + (tp - tp[0]) * 1.15 + rng.normal(0, 0.01, tp.shape)                 # 体型放大 15%，加 1 cm 噪声
        tR = np.stack([_small_rot(rng.normal(0, 0.08, 3)) @ R for R in tR])              # 朝向加约 5° 扰动
        q, info = ik.solve(q_true, tp, tR)
        assert info.converged
        assert np.all(q[7:] >= lo - 1e-9) and np.all(q[7:] <= hi + 1e-9)
        ref = least_squares(resid, np.zeros(m.nv), args=(q, tp, tR), xtol=1e-14, ftol=1e-14, gtol=1e-12,
                            bounds=(np.r_[np.full(6, -np.inf), lo - q[7:] - 1e-12], np.r_[np.full(6, np.inf), hi - q[7:] + 1e-12]))
        f_ref = 0.5 * float(ref.fun @ ref.fun)
        assert info.cost <= f_ref * (1 + 1e-6) + 1e-12, (trial, info.cost, f_ref)        # 不比通用求解器差
        assert np.abs(ref.x).max() < 2e-3, (trial, np.abs(ref.x).max())                  # 通用求解器从我们的解出发几乎不动
        n_limit_cases += info.n_at_limit > 0
    assert n_limit_cases >= 2                                          # 确实测到了顶限位的情况


def test_bad_input_and_determinism(toy_model):
    ik = FastIK(toy_model, FRAMES)
    rng = np.random.default_rng(3)
    q_true = _rand_q(toy_model, rng)
    tp, tR = _targets(toy_model, ik, q_true)
    bad = tp.copy(); bad[1, 0] = np.nan
    with pytest.raises(ValueError):
        ik.solve(q_true, bad, tR)
    a, _ = ik.solve(q_true + 0.01, tp, tR)
    b, _ = ik.solve(q_true + 0.01, tp, tR)
    assert np.array_equal(a, b)                                        # 同样的输入得到同样的输出，不依赖内部状态
    with pytest.raises(ValueError):
        FastIK(toy_model, [("no_such_link", 1.0, 1.0)])


class _FakeTask:
    def __init__(self, name, cp, cr):
        self.frame_name, self.cost = name, np.array([cp] * 3 + [cr] * 3, float)
        self.transform_target_to_world = type("T", (), {"wxyz_xyz": np.r_[1.0, 0, 0, 0, 0, 0, 0]})()


class _FakeGMR:
    """接口同 GMR：update_targets 把“人体数据”（这里直接就是目标）写进任务，retarget 是一个很慢的备用求解。"""
    use_ik_match_table1 = True

    def __init__(self, model):
        self.model = model
        self.tasks2 = [_FakeTask(*f) for f in FRAMES]
        self.tasks1 = [_FakeTask(n, 0.0 if "foot" not in n else cp, 10.0) for n, cp, _ in FRAMES]
        self.configuration = type("C", (), {})()
        self.configuration.q = np.r_[0, 0, 0.8, 1, 0, 0, 0, model.jnt_range[1:].mean(1)]
        self.configuration.update = lambda q: setattr(self.configuration, "q", np.array(q, float))
        self.n_gmr_solves = 0

    def update_targets(self, human, offset_to_ground=False):
        for t, (p, R) in zip(self.tasks2, human):
            quat = np.zeros(4); mujoco.mju_mat2Quat(quat, np.asarray(R).ravel())
            t.transform_target_to_world.wxyz_xyz = np.r_[quat, p]
        for t1, t2 in zip(self.tasks1, self.tasks2):
            t1.transform_target_to_world.wxyz_xyz = t2.transform_target_to_world.wxyz_xyz

    def retarget(self, human, offset_to_ground=False):
        self.n_gmr_solves += 1
        return self.configuration.q.copy()


def test_fast_retarget_wrapper(toy_model):
    from fastik.retarget import FastRetarget
    m = toy_model
    gmr = _FakeGMR(m)
    w = FastRetarget(gmr)
    ik = FastIK(m, FRAMES)
    rng = np.random.default_rng(4)
    q_a, q_b = _rand_q(m, rng, 0.4), _rand_q(m, rng, 0.4)
    q_b[:7] = q_a[:7]
    for k in range(60):                                                # 在两个姿态之间平滑移动
        a = 0.5 - 0.5 * np.cos(np.pi * k / 59)
        q_true = q_a.copy(); q_true[7:] = (1 - a) * q_a[7:] + a * q_b[7:]
        tp, tR = _targets(m, ik, q_true)
        out = w.retarget(list(zip(tp, tR)))
        assert np.abs(out[7:] - q_true[7:]).max() < 1e-5 and np.allclose(gmr.configuration.q, out)
    assert w.n_fast == 60 and w.n_cold == 1 and w.n_fallback == 0 and gmr.n_gmr_solves == 0
    prev = gmr.configuration.q.copy()
    tp_bad = tp.copy(); tp_bad[0] = np.inf
    out = w.retarget(list(zip(tp_bad, tR)))                            # 坏输入：保持上一帧
    assert w.n_bad_input == 1 and np.allclose(out, prev) and np.allclose(gmr.configuration.q, prev)
    q_far = _rand_q(m, rng, 0.9)                                       # 目标突然跳到很远的姿态：判为可疑，退回 GMR
    tp, tR = _targets(m, ik, q_far)
    w.retarget(list(zip(tp, tR)))
    assert w.n_fallback == 1 and gmr.n_gmr_solves == 1
    assert w.model is m                                                # 其余属性照常转给 GMR
