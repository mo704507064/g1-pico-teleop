import numpy as np

from integration.sim2real.clock import MinOffsetClockAligner
from integration.sim2real.lead_retarget import LeadRetarget
from qlead.features import DT
from qlead.motionlib import MotionLib


def _stream(n, period_ns, offset_ns, latency_ns, drift_ppm=0.0):
    """发送端每 period 发一包；策略端时钟 = 发送端时钟 × (1 + drift) + offset；到达时刻再加链路耗时。"""
    src = np.arange(n, dtype=np.int64) * period_ns + 1_000_000_000_000
    true_local = (src + (src - src[0]) * drift_ppm * 1e-6 + offset_ns).astype(np.int64)
    return src, true_local, true_local + latency_ns


def test_clock_min_offset_removes_first_packet_luck():
    rng = np.random.default_rng(0)
    n, period = 2000, 11_111_111
    lat = (3e6 + rng.exponential(2e6, n)).astype(np.int64)             # 链路耗时：3 ms + 抖动
    lat[0] = 15_000_000                                                # 第一包恰好很慢
    src, true_local, recv = _stream(n, period, 123_456_789_000, lat)
    al = MinOffsetClockAligner()
    aligned = np.array([al.align_time(s, r, i) for i, (s, r) in enumerate(zip(src, recv))])
    err = aligned - true_local                                         # 对齐误差 = 残留的链路耗时
    assert abs(err[300:].mean() - 3e6) < 0.3e6                         # 收敛到最小链路耗时（约 3 ms）
    assert err[300:].std() < 0.1e6                                     # 稳定后不随每包的抖动变化
    first_packet_anchor = lat[0]                                       # 原实现会一直带着 15 ms
    assert first_packet_anchor - err[300:].mean() > 10e6


def test_clock_spacing_is_preserved_after_warmup():
    rng = np.random.default_rng(1)
    n, period = 3000, 11_111_111
    lat = (3e6 + rng.exponential(2e6, n)).astype(np.int64)
    src, _, recv = _stream(n, period, 5_000_000_000, lat)
    al = MinOffsetClockAligner()
    aligned = np.array([al.align_time(s, r, i) for i, (s, r) in enumerate(zip(src, recv))])
    dt = np.diff(aligned[200:])                                        # 1 s 预热之后
    assert np.abs(dt - period).max() <= 200_000                        # 相邻时间戳的间隔偏差不超过每包的调整上限


def test_clock_tracks_drift_and_restart():
    n, period = 6000, 11_111_111
    lat = np.full(n, 3_000_000, dtype=np.int64)
    src, true_local, recv = _stream(n, period, 7_000_000_000, lat, drift_ppm=100.0)   # 100 ppm：一分钟漂 6 ms
    al = MinOffsetClockAligner()
    aligned = np.array([al.align_time(s, r, i) for i, (s, r) in enumerate(zip(src, recv))])
    err = aligned - true_local
    assert np.abs(err[1000:] - 3e6).max() < 1.0e6                      # 漂移被跟上（原实现到这里已经差 6 ms）
    # 发送端重启：序号变小，时间戳整体跳变 → 立即重新对齐
    a = al.align_time(5_000, recv[-1] + period, seq=0)
    assert a == recv[-1] + period
    assert al.align_time(None, 42) == 42                               # 没有时间戳时用接收时刻


def test_clock_realigns_after_long_silence():
    """2026-12-27 实测：头显的钟比 G1 电脑慢 74 ppm，停 32 分钟差 143 ms。醒来后要马上对上，不能慢慢追"""
    from integration.sim2real.pico_gate import SampleGate
    dev = lambda t: int(t * (1 - 73.6e-6)) + 5_000_000_000_000
    for gap in (0, 1_946_000_000_000):
        al, gate, late, stamp = MinOffsetClockAligner(), SampleGate(), [], []
        for i in range(9000):
            t = 10_000_000_000 + i * 11_111_111 + (gap if i >= 4500 else 0)
            late.append(t - al.align_time(dev(t), t + 2_000_000)); stamp.append(t - gate.update(dev(t), t, np.array([i])))
        assert max(map(abs, late)) < 5_000_000                         # 策略端 / 动作进程的对齐：一直跟得上
        assert max(map(abs, stamp[4500:4600])) < 5_000_000 or not gap  # 发布端：醒来那一刻重新量过偏移（连续跟随时的漂移由策略端追）


class _Cfg:
    def __init__(self, nq):
        self.data = type("D", (), {})()
        self.data.qpos = np.zeros(nq)
        self.n_update = 0

    def update(self, q):
        self.data.qpos[:] = q
        self.n_update += 1


class _FakeGMR:
    """与 GMR 接口相同的假对象：retarget() 把下一帧动作写进 configuration.data.qpos。"""
    robot_root_name = "pelvis"

    def __init__(self, motion):
        self.motion, self.i = motion, 0
        self.configuration = _Cfg(motion.shape[1])
        self.scaled_human_data = {"Pelvis": [np.zeros(3), np.array([1.0, 0, 0, 0])]}

    def retarget(self, human_data, offset_to_ground=False):
        if self.i > 0:                                             # 求解器入口看到的必须是它自己上一帧的解，而不是预测值
            assert np.allclose(self.configuration.data.qpos, self.motion[self.i - 1])
        self.configuration.data.qpos[:] = self.motion[self.i]
        self.i += 1
        return self.configuration.data.qpos.copy()


def test_lead_retarget_wrapper(toy_ckpt, toy_data, toy_model, monkeypatch):
    from pico2g1.clock import set_sample_time_ns
    lib = MotionLib.from_any4hdmi(toy_data / "val")
    m = lib.motion(0)[:200]
    clock = {"t": 100.0}
    monkeypatch.setattr("pico2g1.clock._state", {"ns": int(clock["t"] * 1e9)})
    gmr = _FakeGMR(m)
    w = LeadRetarget(gmr, toy_ckpt, lead_s=0.02, joint_range=toy_model.jnt_range[1:])
    assert w.robot_root_name == "pelvis" and "Pelvis" in w.scaled_human_data       # 其余属性照常转给内部对象
    errs, holds = [], []
    for n in range(199):
        set_sample_time_ns(int(round(clock["t"] * 1e9)))
        w.retarget({})
        clock["t"] += DT
        q = np.asarray(w.configuration.data.qpos)
        assert np.all(np.isfinite(q)) and np.allclose(w.last_observed, m[n])
        assert np.all(np.abs(q[7:] - m[n, 7:]) <= 30.0 * 0.02 + 1e-9)               # 变化量不超过速度上限 × 提前量
        assert np.all(q[7:] >= toy_model.jnt_range[1:, 0] - 1e-9) and np.all(q[7:] <= toy_model.jnt_range[1:, 1] + 1e-9)
        if n > 20:
            errs.append(np.abs(q[7:] - m[n + 1, 7:]).mean()); holds.append(np.abs(m[n, 7:] - m[n + 1, 7:]).mean())
    assert w.n_pred == 199 and gmr.configuration.n_update == 199 + 198     # 每帧写一次预测值，另有 198 次恢复
    assert np.mean(errs) < np.mean(holds)                                           # 发出去的姿态比当前观测更接近 20 ms 后的真值
    w0 = LeadRetarget(_FakeGMR(m), toy_ckpt, lead_s=0.0)                             # 提前量为 0：不改动内部对象的输出
    w0.retarget({})
    assert w0.n_pass == 1 and np.allclose(w0.configuration.data.qpos, m[0])


def test_clock_matches_sim2real_restart_cases():
    """sim2real 自带测试里的“重启 / 大幅跳变”序列：新的对齐类给出相同的结果。"""
    al = MinOffsetClockAligner()
    assert al.align_time(1_000_000_000, 2_000_000_000, 10) == 2_000_000_000
    assert al.align_time(1_020_000_000, 3_000_000_000, 0) == 3_000_000_000       # 序号变小 → 重新对齐
    assert al.align_time(10_000_000_000, 3_020_000_000, 1) == 3_020_000_000      # 时间戳跳了 9 s → 重新对齐
    assert al.align_time(None, 4_000_000_000) == 4_000_000_000
    # sim2real 的另一个测试（第一包定偏移、之后不变）在新实现下结果不同，这是设计上的改变：
    al = MinOffsetClockAligner()
    out = [al.align_time(1_000_000_000 + i * 20_000_000, 1_222_000_000 + i * 20_000_000 + j, i) for i, j in enumerate((0, 15_000_000, -8_000_000))]
    assert out[:2] == [1_222_000_000, 1_242_000_000] and out[2] == 1_262_000_000 - 8_000_000   # 第三包更快，偏移跟着变小
