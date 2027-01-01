"""踩着的脚不动（pico2g1/foot_hold.py）：被拖着滑的脚还原成不滑；好的数据、抬腿、下蹲几乎不受影响；断流不跳；逐样本和整段、单个和一批都一样；真机链里用的就是它"""
import numpy as np
import pytest

from pico2g1 import foot_hold as H, pico_feet as F
from pico2g1.rotonet import A, body_origin
from test_pico_feet import walker

LOW = 0.08; bone = lambda X, a, b: np.linalg.norm(X[:, A[a]] - X[:, A[b]], axis=1)


def slide(t, Q, C):
    """踩地中段脚的速度 ÷ 身体速度（中位数）"""
    v = np.linalg.norm(np.gradient(Q[:, H.ANK, :2], t[1], axis=0), axis=-1); return float(np.median(v[C])) / 0.6


@pytest.mark.parametrize("fps", [30, 60, 89])
def test_slide_goes_away_and_the_swing_stays(fps):
    t, P = walker(8 * fps, 1 / fps, period=int(1.2 * fps) // 2 * 2); C = F.contacts(t, P); E = F.drag_tracks(t, P).astype(float); C[: fps] = C[-fps:] = False
    for late in (0.0, 1.0):
        X = F.spoil(P[None], E[None], np.array([[0.35, 0.35]]), np.array([late]))[0]; Q = H.hold_all(t, X, LOW); assert slide(t, X, C) > 0.25 and slide(t, Q, C) < 0.04, (late, slide(t, Q, C))
        assert np.array_equal(Q[:, [A["pelvis"], A["head"], A["l_hip"], A["r_wri"]]], X[:, [A["pelvis"], A["head"], A["l_hip"], A["r_wri"]]]) and np.allclose(body_origin(Q), body_origin(X))                       # 只动膝盖以下
        for s in "lr":
            assert np.abs(bone(Q, s + "_hip", s + "_knee") - bone(X, s + "_hip", s + "_knee")).max() < 2e-3 and np.abs(bone(Q, s + "_knee", s + "_ankle") - bone(X, s + "_knee", s + "_ankle")).max() < 2e-3
        assert abs(np.ptp(Q[:, A["l_ankle"], 2]) - np.ptp(P[:, A["l_ankle"], 2])) < 0.01                               # 抬脚高度不变
    G = H.hold_all(t, P, LOW); e = np.linalg.norm(G[:, H.ANK, :2] - P[:, H.ANK, :2], axis=-1); assert np.sqrt((e**2).mean()) < 0.03 and np.median(e) < 0.02, np.sqrt((e**2).mean())                      # 本来就不滑的，几乎不动


def test_same_online_offline_single_and_batch():
    t, P = walker(300); E = F.drag_tracks(t, P).astype(float); X = F.spoil(np.stack((P, P)), np.stack((E, E)), np.array([[0.3, 0.3], [0, 0]]), np.zeros(2)); h = H.FootHold(*H.levels(X[0], LOW)); a = np.stack([h(x, p) for x, p in zip(t, X[0])]); assert np.allclose(H.hold_all(t, X, LOW)[0], a, atol=1e-12) and np.allclose(H.hold_all(t, X[0], LOW), a, atol=1e-12)
    low, toe = H.levels(P, LOW); assert low == LOW and 0.02 < low - toe < 0.07


def test_lifted_feet_squats_and_jumps_of_the_whole_body_are_untouched():
    t, P = walker(600, v=0.0); S = np.repeat(P[:1], 600, 0).copy(); S[:, H.ANK] = S[:, H.ANK] * [1, 1, 0] + [0, 0, LOW]; S[:, H.ANK, 0] = 0; S[:, H.TOE] = S[:, H.ANK] + [0.13, 0, -0.05]; u = np.sin(2 * np.pi * t); K = S.copy(); K[:, A["l_ankle"], 2] += 0.2 + 0.1 * u; K[:, A["l_ankle"], 0] += 0.3 * np.cos(2 * np.pi * t); K[:, A["l_toe"]] = K[:, A["l_ankle"]] + [0.13, 0, -0.05]
    K[:, A["l_hip"]] = [0, 0.09, 0.9]; K[:, A["r_hip"]] = [0, -0.09, 0.9]; hip = K[:, A["l_hip"]]; K[:, A["l_knee"]], K[:, A["l_ankle"]] = F.bend(hip, hip + [0.05, 0, -0.44], hip + [0, 0, -0.84], K[:, A["l_ankle"]]); K[:, A["l_toe"]] = K[:, A["l_ankle"]] + [0.13, 0, -0.05]; Q = H.hold_all(t, K, LOW); assert np.abs(Q - K)[:, [A["l_ankle"], A["l_toe"], A["l_knee"]]].max() < 1e-6                  # 抬着的脚怎么动都不管
    J = S.copy(); J[300:, :, :2] += [0.5, 0.2]; Q = H.hold_all(t, J, LOW); assert np.abs(Q[330:, H.ANK, :2] - J[330:, H.ANK, :2]).max() <= H.MOST + 1e-9                                                                            # 头显重新定位、整个人平移：脚最多留下 MOST


def test_gap_lets_go_instead_of_guessing():
    t, P = walker(400); E = F.drag_tracks(t, P).astype(float); X = F.spoil(P[None], E[None], np.array([[0.4, 0.4]]), np.zeros(1))[0]; h = H.FootHold(*H.levels(X, LOW)); [h(t[i], X[i]) for i in range(200)]; e = np.abs(h.e).max(); assert e > 0.02
    h(t[199] + 0.5, X[230]); assert np.abs(h.e).max() < 0.05 * e; h(t[199] + 0.5, X[231]); assert np.isfinite(h.e).all()                                              # 同一时刻来两个样本也不出错
    h.reset(); assert np.allclose(h(0.0, X[10]), X[10], atol=1e-9)


def test_live_chain_uses_it():
    from g1_live.motion_core import MotionCore
    M = MotionCore.__new__(MotionCore); t, P = walker(300); E = F.drag_tracks(t, P).astype(float); X = F.spoil(P[None], E[None], np.array([[0.35, 0.35]]), np.zeros(1))[0]; M.cal = dict(foot=dict(shank=(0.42, 0.42), pitch=(0.0, 0.0))); C = F.contacts(t, P); C[:60] = C[-60:] = False
    for on in (True, False):
        M.hold, M.foot_hold = on, H.FootHold(*H.levels(X, LOW)); Q = np.stack([M._points(a, b) for a, b in zip(t, X)]); assert (slide(t, Q, C) < 0.06) == on
