import numpy as np
from scipy.spatial.transform import Rotation as Rot

from integration.sim2real.age_monitor import AgeMonitor
from integration.sim2real.late_extrap import late_extrapolate

MS = 1_000_000
NJ, NB = 5, 3
V = np.array([1.0, -2.0, 0.5, 3.0, 0.0])                     # 关节速度 rad/s
VB = np.array([[0.3, 0.0, 0.1], [0.0, -0.5, 0.0], [1.0, 1.0, 0.0]])   # 连杆线速度 m/s
W = np.array([[0.0, 0.0, 2.0], [1.0, 0.0, 0.0], [0.3, -0.4, 0.5]])    # 连杆角速度 rad/s（世界系）
Q0 = Rot.from_rotvec([[0.1, 0.2, 0.3], [0.0, 0.0, 0.0], [-0.5, 0.2, 0.0]])


def _frame(t_s):
    q = (Rot.from_rotvec(W * t_s) * Q0).as_quat(scalar_first=True)
    return (V * t_s).astype(np.float32), (VB * t_s).astype(np.float32), q.astype(np.float32)


def _buffer(times_ms):
    ts = [int(t * MS) for t in times_ms]
    fr = [_frame(t * 1e-3) for t in times_ms]
    return ts, [f[0] for f in fr], [f[1] for f in fr], [f[2] for f in fr]


def _outputs(n, jp, bp, bq):
    """模拟 sim2real 原来的结果：迟到的取样 = 最新一帧，速度为零。"""
    return (np.tile(jp[-1], (n, 1)), np.zeros((n, NJ), np.float32), np.tile(bp[-1], (n, 1, 1)), np.zeros((n, NB, 3), np.float32),
            np.tile(bq[-1], (n, 1, 1)), np.zeros((n, NB, 3), np.float32))


def _quat_err(a, b):
    return np.max((Rot.from_quat(a.reshape(-1, 4), scalar_first=True).inv() * Rot.from_quat(b.reshape(-1, 4), scalar_first=True)).magnitude())


def test_constant_velocity_motion_is_extrapolated_exactly():
    ts, jp, bp, bq = _buffer([0, 11, 22, 33])
    targets = np.array([20, 38, 41]) * MS                    # 第一个不迟到，后两个比最新一帧（33 ms）晚 5 和 8 ms
    out = _outputs(3, jp, bp, bq)
    before = [o.copy() for o in out]
    n, n_cap = late_extrapolate(ts, targets, jp, bp, bq, *out, max_extrap_ns=12 * MS)
    assert (n, n_cap) == (2, 0)
    for o, b in zip(out, before):                            # 不迟到的取样原样不动
        assert np.array_equal(o[0], b[0])
    for k, t_ms in ((1, 38), (2, 41)):
        f = _frame(t_ms * 1e-3)
        assert np.allclose(out[0][k], f[0], atol=1e-5) and np.allclose(out[2][k], f[1], atol=1e-5)
        assert _quat_err(out[4][k], f[2]) < 1e-5
        assert np.allclose(out[1][k], V, atol=1e-3) and np.allclose(out[3][k], VB, atol=1e-3) and np.allclose(out[5][k], W, atol=1e-3)
    assert np.allclose(np.linalg.norm(out[4], axis=-1), 1.0, atol=1e-6)


def test_extrapolation_stops_at_the_limit():
    ts, jp, bp, bq = _buffer([0, 11, 22, 33])
    out = _outputs(1, jp, bp, bq)
    n, n_cap = late_extrapolate(ts, np.array([33 + 40]) * MS, jp, bp, bq, *out, max_extrap_ns=12 * MS)
    assert (n, n_cap) == (1, 1)
    f = _frame(45e-3)                                        # 只推到 33 + 12 ms
    assert np.allclose(out[0][0], f[0], atol=1e-5) and _quat_err(out[4][0], f[2]) < 1e-5
    assert not out[1].any() and not out[3].any() and not out[5].any()     # 超过上限：速度置零


def test_off_or_unusable_history_leaves_output_untouched():
    ts, jp, bp, bq = _buffer([0, 11, 22, 33])
    for kw, buf in ((dict(max_extrap_ns=0), (ts, jp, bp, bq)),                       # 关闭
                    (dict(max_extrap_ns=12 * MS), _buffer([0, 200])),                 # 两帧相隔太久：刚断过流
                    (dict(max_extrap_ns=12 * MS), _buffer([30, 33])),                 # 没有相隔够远的两帧
                    (dict(max_extrap_ns=12 * MS), _buffer([33]))):                    # 只有一帧
        t, a, b, c = buf
        out = _outputs(1, a, b, c)
        before = [o.copy() for o in out]
        assert late_extrapolate(t, np.array([t[-1] + 5 * MS]), a, b, c, *out, **kw) == (0, 0)
        assert all(np.array_equal(o, p) for o, p in zip(out, before))


def test_base_frame_is_at_least_min_base_older():
    """最新两帧只隔 1 ms 时，用更早的一帧来估计变化，否则噪声会被放大很多倍。"""
    ts, jp, bp, bq = _buffer([0, 11, 22, 32, 33])
    jp[-1] = jp[-1] + np.float32(0.01)                       # 最新一帧带 0.01 rad 的误差
    out = _outputs(1, jp, bp, bq)
    late_extrapolate(ts, np.array([38]) * MS, jp, bp, bq, *out, max_extrap_ns=12 * MS)
    err = np.abs(out[0][0] - _frame(38e-3)[0]).max()
    assert err < 0.01 * (1 + 5 / 11) + 1e-5                  # 以 22 ms 那帧为基准：误差放大 1 + 5/11 倍；若以 32 ms 那帧为基准会是 6 倍
    assert err > 0.01


def test_age_monitor_counts_ticks_beyond_the_extrapolation_limit():
    mon = AgeMonitor(0.015, printer=None, extrap_s=0.012)
    for age_ms in [5] * 90 + [20] * 8 + [40] * 2:            # 8 拍迟到但在外推范围内，2 拍超出
        mon.update(1_000_000_000, 1_000_000_000 - age_ms * MS)
    s = mon.stats()
    assert abs(s["late_ratio"] - 0.10) < 1e-9 and abs(s["beyond_ratio"] - 0.02) < 1e-9
    assert "stalls on 2.00%" in mon.summary()
    plain = AgeMonitor(0.015, printer=None)
    plain.update(1_000_000_000, 1_000_000_000 - 5 * MS)
    assert "stalls" not in plain.summary()                   # 没开外推时，日志和以前一样
