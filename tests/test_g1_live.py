"""实时程序里不需要模型文件的部分：参考缺帧、进程间打包、节拍、保护的触发。需要模型和录制的整链测试见 g1_live/README.md。"""
import os
import sys
import time

import numpy as np
import pytest

pytest.importorskip("zmq"); pytest.importorskip("mujoco")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from g1_live import link  # noqa: E402
from g1_live.control_core import LOST_S, ControlCore, Reference, State  # noqa: E402

POSE = np.r_[0, 0, .78, 1, 0, 0, 0, np.zeros(29)]


def moving(k):
    q = POSE.copy(); q[0] = .01 * k; q[7] = .02 * k; return q


def test_reference_lost_frames_slow_down_then_stand_and_rejoin_without_a_jump():
    r = Reference(); r.put(0, POSE, "paused")
    for k in range(1, 30):
        r.put(k, moving(k), "live")
    r.fill(29 + int(LOST_S * 50)); a = r.window(29, 25); v = np.abs(np.diff(a[:, 7])); assert v[-1] < 1e-3 < v[0] and (np.diff(v) <= 1e-9).all()
    r.fill(300); assert np.abs(r.F[300][7:]).max() < .01                          # 回到站立
    for k in range(301, 420):
        r.put(k, moving(k), "live")
    w = np.stack([r.F[k] for k in range(360, 420)]); s = np.abs(np.diff(np.stack([r.F[k] for k in sorted(r.F)])[:, 7])).max(); assert s < .35 and np.allclose(w[-1][7], moving(419)[7]); assert abs(r.F[419][0] - r.F[418][0] - .01) < 1e-9


def test_missing_frame_is_interpolated_and_late_frame_ignored():
    r = Reference(); r.put(0, POSE, "paused"); r.put(1, moving(1), "live"); r.put(4, moving(4), "live"); assert np.allclose(r.F[2], moving(2)) and np.allclose(r.F[3], moving(3)); r.put(2, moving(50), "live"); assert np.allclose(r.F[2], moving(2))


def test_messages_round_trip():
    q = np.random.default_rng(0).normal(size=36); k, s, b, a, x = link.unpack_frame(link.pack_frame(7, "live", link.A | link.B, .012, q)); assert (k, s, b) == (7, "live", 3) and np.array_equal(q, x) and a == .012
    st = State(1.5, q[:29], q[:29] * 2, q[:4], q[:3], q[:29] * 3); y = link.unpack_state(link.pack_state(st)); assert y.t == 1.5 and np.array_equal(y.tau, st.tau) and np.array_equal(y.omega, st.omega)
    p = np.arange(168.).reshape(24, 7); d = link.unpack_sample(link.pack_sample(5, 6, True, link.X, p)); assert d[:4] == (5, 6, True, link.X) and np.array_equal(d[4], p)


def test_ticks_are_on_the_common_20ms_grid():
    a, b = link.Ticker(), link.Ticker(4.0); k, t = a.wait(); assert abs(t * 1e9 - k * a.T) < 1e3 and 0 <= time.monotonic_ns() - k * a.T < 15e6
    k2, _ = b.wait(); assert k2 >= k and time.monotonic_ns() - k2 * b.T >= 4e6


class Net:
    def __init__(self, a=0.0):
        self.a = a

    def run(self, *_):
        return [np.full(29, self.a, np.float32)]


@pytest.fixture
def core():
    c = ControlCore.__new__(ControlCore); c.net = Net(); c.J, c.H = 29, 10; c.q0 = c.zero = np.zeros(29); c.scale = c.kp = c.kd = c.soft = np.ones(29); c.set_buffer(75); c.ref = Reference(); c.mode, c.why = "damp", "刚启动"; c.late = c.tilt = 0; c.ms = 0.0
    c.ref.put(0, POSE, "paused"); s = st(0.0); c.step(0.0, 1, s, [(1, POSE, "paused")], "stand")
    for k in range(2, 160):
        c.step(.02 * k, k, st(.02 * k), [(k, POSE, "live")])
    out, note = c.step(3.2, 160, st(3.2), [(160, POSE, "live")], "follow"); assert out.mode == "follow", note
    return c


def st(t, tilt=0.0, q=0.0):
    return State(t, np.full(29, q), np.zeros(29), [np.cos(tilt / 2), np.sin(tilt / 2), 0, 0], np.zeros(3))


def test_damps_on_stale_state(core):
    assert core.step(3.22, 161, st(3.2), [(161, POSE, "live")])[0].mode == "follow"; c, _ = core.step(3.26, 163, st(3.2)); assert c.mode == "damp" and not c.kp.any() and "没有更新" in c.why
    assert core.step(3.28, 164, st(3.28))[0].mode == "damp"                      # 恢复了也要重新按键


def test_damps_when_tilted_away_from_the_reference_but_not_when_the_reference_is_tilted_too(core):
    m = [core.step(3.2 + .02 * i, 160 + i, st(3.2 + .02 * i, 1.2), [(160 + i, POSE, "live")])[0].mode for i in range(1, 5)]; assert m[:2] == ["follow"] * 2 and m[-1] == "damp"


def test_lying_reference_does_not_trigger(core):
    lie = POSE.copy(); lie[3:7] = np.cos(.6), np.sin(.6), 0, 0
    for i in range(1, 30):
        assert core.step(3.2 + .02 * i, 160 + i, st(3.2 + .02 * i, 1.2 if i > 5 else 0.0), [(160 + i, lie, "live")])[0].mode == "follow" or i < 5


def test_damps_on_bad_action_and_overruns(core):
    core.net = Net(np.nan); assert core.step(3.22, 161, st(3.22), [(161, POSE, "live")])[0].mode == "damp"


def test_overruns(core):
    m = [core.step(3.2 + .02 * i, 160 + i, st(3.2 + .02 * i), [(160 + i, POSE, "live")], None, True)[0].mode for i in range(1, 7)]; assert m[3] == "follow" and m[-1] == "damp"


def test_cannot_follow_from_damp(core):
    core.damp("x"); assert core.step(3.22, 161, st(3.22), [(161, POSE, "live")], "follow")[0].mode == "damp"


def test_pressing_a_again_does_not_restart_standing():
    """手柄上按 A + B 时 A 总是先按下：站立不能重新开始，否则永远进不了跟随"""
    c = ControlCore.__new__(ControlCore); c.net = Net(); c.J, c.H = 29, 10; c.q0 = c.zero = np.zeros(29); c.scale = c.kp = c.kd = c.soft = np.ones(29); c.set_buffer(75); c.ref = Reference(); c.mode, c.why = "damp", "刚启动"; c.late = c.tilt = 0; c.ms = 0.0
    c.step(0.0, 1, st(0.0), [(1, POSE, "paused")], "stand")
    for k in range(2, 170):
        c.step(.02 * k, k, st(.02 * k), [(k, POSE, "paused")])
    c.step(3.4, 170, st(3.4), [(170, POSE, "paused")], "stand"); out, note = c.step(3.42, 171, st(3.42), [(171, POSE, "paused")], "follow"); assert out.mode == "follow", note
    assert c.step(3.44, 172, st(3.44), [(172, POSE, "paused")], "damp")[1] == "阻尼" and c.step(3.46, 173, st(3.46), [(173, POSE, "paused")], "damp")[1] == ""


def test_follow_is_refused_when_the_floor_moved_since_calibration():
    """2026-12-27 实测：头显睡了半小时再戴上，地面高度变了 12 cm，参考的两只脚整段埋在地下"""
    from collections import deque
    from pico2g1 import rotonet as RN
    from g1_live.motion_core import MotionCore
    M = MotionCore.__new__(MotionCore); M.on = False; M.cal = dict(low=0.10); P = np.zeros((32, 3)); P[RN.A["r_ankle"], 2] = 0.40
    M.s = type("S", (), {})(); M.s.t = [0.0]
    for low, ok in ((0.10, True), (0.12, True), (-0.02, False), (0.22, False)):
        P[RN.A["l_ankle"], 2] = low; M.s.P = deque([P.copy()] * 40); M.on = True                # 已经在跟随：只走检查，不碰网络
        assert M.live(True) is ok and (ok or "重新标定" in M.why)


def test_stalls_are_counted():
    from g1_live import record as R
    t = np.arange(1000) * 11.2e6; t[400:] += 250e6; t[700:] += 60e6; o = R.stalls(t.astype(np.int64), lambda *_: None)
    assert o["n60"] == 2 and o["n100"] == 1 and abs(o["longest"] - 261.2) < 1 and abs(o["at"] - 4.47) < .05 and R.stalls(t[:50]) == {}
