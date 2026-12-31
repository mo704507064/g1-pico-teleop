import sys
import types

import numpy as np
import pytest
from scipy.spatial.transform import Rotation as Rot

NAMES = ["Pelvis", "Left_Foot", "Right_Foot", "Left_Wrist"]


class _FakeGmr:
    """只带 RobustRetarget 的目标准备和闸门用得到的那些属性。"""
    def __init__(self):
        rng = np.random.default_rng(0)
        self.human_root_name = "Pelvis"
        self.human_scale_table = {n: s for n, s in zip(NAMES, [0.9, 0.85, 0.85, 0.8])}
        self.human_body_to_task1 = {n: object() for n in NAMES}
        self.human_body_to_task2 = {n: object() for n in NAMES}
        self.pos_offsets1 = {n: rng.normal(0, 0.05, 3) for n in NAMES}
        self.rot_offsets1 = {n: Rot.from_rotvec(rng.normal(0, 1.0, 3)) for n in NAMES}
        self.ground_offset = 0.03


@pytest.fixture
def R(monkeypatch):
    monkeypatch.setitem(sys.modules, "mink", types.ModuleType("mink"))
    from integration.sim2real.robust_retarget import RobustRetarget
    return RobustRetarget(_FakeGmr(), rate_hz=90.0)


def _gmr_reference_targets(g, human):
    """按 GMR 源码的写法逐个点计算：缩放 → 旋转偏移 → 位置偏移 → 地面偏移。"""
    root = np.asarray(human[g.human_root_name][0])
    sroot = g.human_scale_table[g.human_root_name] * root
    out = {}
    for n, (p, q) in human.items():
        ps = sroot if n == g.human_root_name else (np.asarray(p) - root) * g.human_scale_table[n] + sroot
        qn = (Rot.from_quat(q, scalar_first=True) * g.rot_offsets1[n]).as_quat(scalar_first=True)
        pn = ps + Rot.from_quat(qn, scalar_first=True).apply(g.pos_offsets1[n]) - np.array([0, 0, g.ground_offset])
        out[n] = (pn, qn)
    return out


def test_targets_match_gmr_formulas(R):
    rng = np.random.default_rng(1)
    for _ in range(20):
        human = {n: (rng.normal(0, 0.5, 3) + [0, 0, 1], (lambda q: q / np.linalg.norm(q))(rng.standard_normal(4))) for n in NAMES}
        P, Q = R.targets(human)
        ref = _gmr_reference_targets(R.g, human)
        for j, n in enumerate(NAMES):
            assert np.allclose(P[j], ref[n][0], atol=1e-12)
            assert min(np.abs(Q[j] - ref[n][1]).max(), np.abs(Q[j] + ref[n][1]).max()) < 1e-12


def _smooth(T, dt=1 / 90):
    t = np.arange(T) * dt
    P = np.zeros((T, 4, 3)); Q = np.tile(np.array([1.0, 0, 0, 0]), (T, 4, 1))
    P[:, 0] = np.stack([0.5 * t, 0 * t, 0.8 + 0.02 * np.sin(6 * t)], 1)
    P[:, 1] = P[:, 0] + np.stack([0.2 * np.sin(8 * t), 0.1 + 0 * t, -0.7 + 0.1 * np.cos(8 * t)], 1)
    P[:, 2] = P[:, 0] + np.stack([-0.2 * np.sin(8 * t), -0.1 + 0 * t, -0.7 - 0.1 * np.cos(8 * t)], 1)
    P[:, 3] = P[:, 0] + np.stack([0.3 * np.cos(10 * t), 0.2 * np.sin(10 * t), 0.3 + 0 * t], 1)     # 手：约 3 m/s
    return P, Q


def _run_gate(R, P, Q, dt=1 / 90):
    R.reset()
    return [R._gate(p.copy(), q.copy(), dt) for p, q in zip(P, Q)]


def test_gate_passes_smooth_motion_unchanged(R):
    P, Q = _smooth(300)
    out = _run_gate(R, P, Q)
    assert R.stats["pos_flags"] == 0 and R.stats["rot_flags"] == 0
    assert all(np.allclose(o[0], p, atol=1e-12) for o, p in zip(out, P))


def test_gate_removes_single_frame_spike(R):
    P, Q = _smooth(300)
    Pd = P.copy(); Pd[150, 3] += [0.3, 0.0, 0.2]
    out = _run_gate(R, Pd, Q)
    assert R.stats["pos_flags"] >= 1
    assert np.linalg.norm(out[150][0][3] - P[150, 3]) < 0.02          # 尖峰那一帧按原速度滑行，离真值很近
    assert np.allclose(out[152][0], P[152], atol=1e-9)                 # 之后恢复原样
    assert np.allclose(out[150][0][[0, 1, 2]], P[150, [0, 1, 2]], atol=1e-12)   # 其它点不受影响


def test_gate_accepts_persistent_jump_at_limited_speed(R):
    P, Q = _smooth(300)
    Pd = P.copy(); Pd[150:] += [0.3, 0.0, 0.0]                         # 整个人瞬移 0.3 m 并保持
    out = _run_gate(R, Pd, Q)
    roots = np.stack([o[0][0] for o in out])
    step = np.linalg.norm(np.diff(roots, axis=0), axis=1)
    assert step.max() <= R.vmax[0] / 90 + 1e-9                         # 每帧的移动不超过限速
    assert np.allclose(out[-1][0], Pd[-1], atol=1e-9)                  # 最终到达新位置
    k = int(np.argmax(np.linalg.norm(roots - Pd[:, 0], axis=1) < 1e-9 * 0 + 1e-6 + 0 * step.max()))
    assert np.linalg.norm(roots[150 + R.hold_frames + 6] - Pd[150 + R.hold_frames + 6, 0]) < 1e-6   # 几帧之内追上


def test_gate_holds_orientation_flip_and_monitor_mode_is_passive(R):
    P, Q = _smooth(200)
    Qd = Q.copy(); Qd[100, 2] = [0.0, 1.0, 0.0, 0.0]                   # 一个点的朝向翻 180 度，持续 1 帧
    out = _run_gate(R, P, Qd)
    assert R.stats["rot_flags"] >= 1
    assert np.allclose(out[100][1][2], [1, 0, 0, 0], atol=1e-9)
    R.gate = "monitor"; R.stats["rot_flags"] = 0
    out = _run_gate(R, P, Qd)
    assert R.stats["rot_flags"] >= 1 and np.allclose(np.abs(out[100][1][2]), [0, 1, 0, 0], atol=1e-9)


def test_qmat_matches_scipy():
    from integration.sim2real.robust_retarget import qmat
    q = np.random.default_rng(0).standard_normal((20, 4)); q /= np.linalg.norm(q, axis=1, keepdims=True)
    assert np.allclose(qmat(q), Rot.from_quat(q, scalar_first=True).as_matrix(), atol=1e-12)


def test_solver_choices_are_validated():
    """solver 只接受 gmr / fast / stock / split；stock 表示和原版 GMR 一样每帧做两个阶段。"""
    import inspect
    from integration.sim2real import robust_retarget as RR
    src = inspect.getsource(RR.RobustRetarget)
    assert 'assert solver in ("gmr", "fast", "stock", "split")' in src
    assert 'self._first or self.solver == "stock"' in src


class _Cfg:
    """只有 qpos 和 update 的假 configuration。"""
    def __init__(self, n):
        self.data = types.SimpleNamespace(qpos=np.zeros(7 + n))

    def update(self, q):
        self.data.qpos = np.asarray(q, float).copy()


def _limited_run(monkeypatch, limit, feedback, T=60):
    """假求解器：解 = 0.4×出发点 + 0.6×目标，所以结果依赖出发点（和真实的少迭代求解一样）。
    4 个关节，目标是所有关节的平均被“拉”向关节 3 的误差，用来模拟全身求解里关节之间的耦合。"""
    monkeypatch.setitem(sys.modules, "mink", types.ModuleType("mink"))
    from integration.sim2real.robust_retarget import RobustRetarget

    class Fake(RobustRetarget):
        def _set_mink_targets(self, P, Q, table1):
            self._tgt = float(P[0, 0])

        def _solve(self, tasks, err, max_iter):
            q = np.asarray(self.g.configuration.data.qpos, float).copy()
            tgt = np.array([0.2 * np.sin(self._tgt), 0.1 * self._tgt, 0.0, 3.0 * np.sign(np.sin(self._tgt))])   # 关节 3 来回大跳
            tgt[:3] += 0.3 * (tgt[3] - q[10])          # 关节 3 没到位时，其余关节被带偏
            q[7:] = 0.4 * q[7:] + 0.6 * tgt
            self.g.configuration.update(q)

    g = _FakeGmr()
    g.configuration, g.tasks1, g.tasks2, g.error1, g.error2, g.max_iter = _Cfg(4), [], [], None, None, 10
    r = Fake(g, rate_hz=50.0, gate="off", solver="stock", joint_vel_limit=limit, limit_feedback=feedback)
    out = []
    for i in range(T):
        h = {n: (np.array([0.25 * i, 0.0, 0.0]), np.array([1.0, 0, 0, 0])) for n in NAMES}
        out.append(r.retarget(h, t_ns=i * 20_000_000)[7:])
    return np.array(out), r


def test_speed_limit_is_a_pure_output_filter(monkeypatch):
    """只限关节 3 时，其余关节的输出必须和完全不限速时一样；关节 3 的输出每帧变化不超过上限。"""
    free, _ = _limited_run(monkeypatch, None, False)
    lim = np.array([1e3, 1e3, 1e3, 5.0])
    out, r = _limited_run(monkeypatch, lim, False)
    assert np.abs(np.diff(free[:, 3])).max() > 1.0                     # 不限速时关节 3 确实有大跳
    assert np.allclose(out[:, :3], free[:, :3], atol=1e-12)
    assert np.abs(np.diff(out[:, 3])).max() <= 5.0 * 0.02 + 1e-9
    assert r.clamp_counts[3] > 0 and r.clamp_counts[:3].sum() == 0
    assert np.allclose(np.asarray(r.g.configuration.data.qpos)[7:], out[-1])   # 发布程序读到的是限速后的姿态
    fb, _ = _limited_run(monkeypatch, lim, True)                       # 旧做法：其余关节被带偏
    assert np.abs(fb[:, :3] - free[:, :3]).max() > 0.05


def test_speed_limit_accepts_scalar_array_and_rejects_nonpositive(monkeypatch):
    a, _ = _limited_run(monkeypatch, 5.0, False)
    b, _ = _limited_run(monkeypatch, np.full(4, 5.0), False)
    assert np.allclose(a, b) and np.abs(np.diff(a, axis=0)).max() <= 5.0 * 0.02 + 1e-9
    with pytest.raises(AssertionError):
        _limited_run(monkeypatch, np.array([1.0, 0.0, 1.0, 1.0]), False, T=1)


def test_gate_passes_fast_real_motion_with_uneven_sample_spacing(R):
    """真实 PICO：样本间隔不均匀（4–8 ms 的短间隔和 20 ms 以上的长间隔混在一起），踢腿时脚相对骨盆约 10 m/s。
    闸门不能把这种真实的快动作当成毛刺。"""
    rng = np.random.default_rng(3)
    gaps = rng.choice([0.005, 0.007, 0.011, 0.0125, 0.021, 0.03], 400, p=[0.1, 0.15, 0.3, 0.25, 0.15, 0.05])
    t = np.cumsum(gaps)
    P = np.zeros((400, 4, 3)); Q = np.tile(np.array([1.0, 0, 0, 0]), (400, 4, 1))
    P[:, 0] = np.stack([0.5 * t, 0 * t, 0.9 + 0 * t], 1)
    foot = np.stack([0.6 * np.sin(16 * t), 0.1 + 0 * t, -0.6 + 0.3 * np.cos(16 * t)], 1)          # 最快约 10 m/s，加速度约 150 m/s²
    assert 8.0 < np.linalg.norm(np.diff(foot, axis=0), axis=1).max() / gaps[1:].min() and np.abs(np.gradient(foot[:, 0], t)).max() < 12
    P[:, 1] = P[:, 0] + foot; P[:, 2] = P[:, 0] - foot * [1, -1, 1] + [0, 0, -1.2]; P[:, 3] = P[:, 0] + [0.2, 0.2, 0.3]
    R.reset()
    out = [R._gate(p.copy(), q.copy(), float(dt)) for p, q, dt in zip(P, Q, np.r_[0.0125, gaps[1:]])]
    assert R.stats["pos_flags"] == 0 and R.stats["rot_flags"] == 0
    assert all(np.allclose(o[0], p, atol=1e-12) for o, p in zip(out, P))
