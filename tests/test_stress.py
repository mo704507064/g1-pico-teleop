"""压力测试里不需要仿真器的部分：断流怎么加到参考上、情况表是否自洽。"""
import glob
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); P = os.path.join(HERE, "..", "integration", "partymimic"); sys.path.insert(0, P)
import stress as S  # noqa: E402


def clip():
    z = np.load(sorted(glob.glob(os.path.join(P, "exam_real", "*.npz")))[5]); return np.concatenate((z["body_pos_w"][:, 0], z["body_quat_w"][:, 0], z["joint_pos"]), 1).astype(float)


def test_gap_only_changes_the_gap_and_the_blend():
    q = clip(); x, lost = S.with_gaps(q, 200); assert lost.sum() >= 30 and lost.sum() % 10 == 0
    touched = np.convolve(lost, np.ones(6), "full")[: len(q)] > 0                       # 断流的拍和之后 5 拍
    assert np.allclose(x[~touched], q[~touched]) and np.abs(x[lost] - q[lost]).max() > .01


def test_gap_is_smooth_and_longer_gaps_are_worse():
    q = clip(); e = []
    for ms in (100, 200, 500):
        x, lost = S.with_gaps(q, ms); e.append(np.sqrt(((x - q)[:, 7:][lost] ** 2).mean())); assert np.abs(np.diff(x[:, 7:], axis=0)).max() < 3 * np.abs(np.diff(q[:, 7:], axis=0)).max()
    assert e[0] < e[1] < e[2]


def test_cases():
    A = S.CASES + S.SENSORS; assert len({c[0] for c in A}) == len(A)
    for _, lag, w, gap, push, *_o in A:
        assert lag % 5 == 0 and 1 <= w <= 4 and gap % 20 == 0 and push >= 0


def test_lateness_of_a_shifted_motion():
    """人的动作晚 a 帧做出来：量出来就是 20a − 5 ms（此刻的人是第 f+w 帧，差 5 ms）；手臂提前 2 帧就少 40 ms"""
    from pico2g1.gait_marks import lateness
    y = clip()[:, 7:]; w = 6; f = np.arange(20, len(y) - 20)
    for a in (2, 3.5, 5, 6):
        i = f + w - a; k = np.floor(i).astype(int); q = y[k] + (i - k)[:, None] * (y[k + 1] - y[k]); q = q + np.random.default_rng(0).normal(0, .002, q.shape); assert abs(lateness(q[:, :12], y[:, :12], f, w) - (20 * a - 5)) < 4
    assert np.isnan(lateness(np.zeros((500, 12)), y[:, :12], np.arange(500), w)) and np.isnan(lateness(y[:20, :12], y[:, :12], np.arange(20), w))


def test_flights_and_fullness():
    """人双脚腾空 6 cm、240 ms，机器人跳到一半高、晚 60 ms：量得出来；一直站着就是 0；长时间“浮着”的不算"""
    from pico2g1.gait_marks import flights, fullness
    n = 600; f = np.arange(n); hr = np.zeros((n, 2)); u = np.linspace(-1, 1, 17); hop = .06 * (1 - u ** 2)
    for a in (100, 300, 450):
        hr[a: a + 17] = hop[:, None]
    hr[200: 260] = .05; h = np.roll(hr, 3, 0) / 2; w = np.zeros(n); o = flights(hr, h, w, f); assert len(o) == 3 and all(abs(x[0] - 6) < .1 and abs(x[1] - 3) < .1 for x in o) and all(x[1] == 0 for x in flights(hr, 0 * h, w, f))
    y = clip()[:, 7:]; g = np.arange(20, len(y) - 20); assert abs(fullness(.8 * y[g + 3], y, g, 6) - 80) < 4


def test_move_cases_find_their_clips():
    names = [os.path.basename(x) for x in S.LISTS["move"]]; assert all(os.path.exists(os.path.join(P, x + ".npz")) for x in S.LISTS["move"])
    assert all(any(n.startswith(c[5]["only"]) for n in names) for c in S.MOVE) and all(any(n.startswith(v) for v in S.KINDS.values()) for n in names)

