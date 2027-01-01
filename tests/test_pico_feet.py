"""PICO 脚部毛病的模拟（pico2g1/pico_feet.py）：踩着的脚被身体拖走、摆动里还回去；骨长不变；标签和身体不动"""
import numpy as np

from pico2g1 import pico_feet as F
from pico2g1.rotonet import ANAT, A, body_origin


def walker(T=600, dt=1 / 60, v=0.6, period=72):
    """匀速往前走的人：踩着的脚不动，摆动时往前迈"""
    t = np.arange(T) * dt; P = np.zeros((T, 17, 3)); hip = np.stack((v * t, 0 * t, 0 * t + 0.85), 1); step = v * period * dt
    for s, n, ph in ((0.09, "l", 0), (-0.09, "r", period // 2)):
        k = (np.arange(T) + ph) // period; u = ((np.arange(T) + ph) % period) / period; w = np.clip((u - 0.6) / 0.4, 0, 1); x = step * (k + w * w * (3 - 2 * w)) + step * (0.3 - ph / period); z = 0.08 + 0.12 * np.sin(np.pi * w)
        a = np.stack((x, 0 * t + s, z), 1); h = hip + [0, s, 0]; knee, ank = F.bend(h, h + [0.05, 0, -0.44], h + [0, 0, -0.84], a); P[:, A[n + "_hip"]], P[:, A[n + "_knee"]], P[:, A[n + "_ankle"]], P[:, A[n + "_toe"]] = h, knee, ank, ank + [0.13, 0, -0.06]
    P[:, A["pelvis"]] = hip; P[:, A["neck"]] = hip + [0, 0, 0.5]; P[:, A["head"]] = hip + [0, 0, 0.6]; return t, P


def test_planted_feet_are_dragged_and_returned():
    t, P = walker(); C = F.contacts(t, P); assert 0.45 < C.mean() < 0.8; E = F.drag_tracks(t, P).astype(float); assert E.shape == (600, 2, 2, 2); dt = t[1]
    for late in (0.0, 0.5, 1.0):
        Q = F.spoil(P[None], E[None], np.array([[0.35, 0.35]]), np.array([late]))[0]; on = C[60:-60, 0] & C[61:-59, 0] & C[59:-61, 0]; v = np.gradient(Q[:, A["l_ankle"], 0], dt)[60:-60][on]; assert 0.25 < np.median(v) / 0.6 < 0.40, late
        assert np.array_equal(Q[:, [A["pelvis"], A["neck"], A["l_hip"], A["r_hip"]]], P[:, [A["pelvis"], A["neck"], A["l_hip"], A["r_hip"]]]) and np.allclose(body_origin(Q), body_origin(P))                 # 身体不动
        bone = lambda X, a, b: np.linalg.norm(X[:, A[a]] - X[:, A[b]], axis=1)
        for s in "lr":
            assert np.abs(bone(Q, s + "_hip", s + "_knee") - bone(P, s + "_hip", s + "_knee")).max() < 2e-3 and np.abs(bone(Q, s + "_knee", s + "_ankle") - bone(P, s + "_knee", s + "_ankle")).max() < 2e-3 and np.allclose(bone(Q, s + "_ankle", s + "_toe"), bone(P, s + "_ankle", s + "_toe"))
        assert np.abs(np.diff(Q[:, A["l_ankle"], 0])).max() < 0.1                                                     # 没有跳
    a = np.abs(E[:, 0, 0, 0]); assert a[np.flatnonzero(np.diff(C[:, 0].astype(int)) == 1)[1:] + 1].max() < 0.03            # 种 0：刚踩下时是准的


def test_zero_ratio_changes_nothing_and_standing_still_is_safe():
    t, P = walker(); E = F.drag_tracks(t, P).astype(float); assert np.allclose(F.spoil(P[None], E[None], np.zeros((1, 2)), np.zeros(1))[0], P, atol=1e-6)
    S = np.repeat(P[100:101], 600, 0) + np.random.default_rng(0).normal(0, 2e-4, (600, 17, 3)); assert np.abs(F.drag_tracks(t, S).astype(float)).max() < 0.01


def test_fine_labels_keep_the_samples_and_fill_in_smoothly():
    from pico2g1.train_rotonet import fine_labels
    n = 380; q = np.zeros((n, 36)); q[:, 3] = 1; q[:, 2] = 0.75; q[:, 7:] = 0.3 * np.sin(np.arange(n) * 0.2)[:, None]; f = [dict(name="w", t_r=np.arange(n) * 0.038, qpos=q.copy())]; fine_labels(f); assert len(f[0]["qpos"]) == 2 * n - 1 and np.allclose(f[0]["qpos"][::2], q, atol=1e-9) and abs(f[0]["t_r"][-1] - 0.038 * (n - 1)) < 1e-9
    x = 0.3 * np.sin(np.arange(n - 1) * 0.2 + 0.1); assert np.abs(f[0]["qpos"][1::2, 7] - x)[5:-5].max() < 1e-4


def test_worn_pairs_for_evaluation():
    t, P = walker(); p = [dict(t_h=t, P=P.astype(np.float32), ground_z=0.08), dict(t_h=t, P=P, ground_z=0.08, pseudo=True)]; C = F.contacts(t, P); C[:60] = C[-60:] = False; v = lambda X: float(np.median(np.abs(np.gradient(X[:, A["l_ankle"], 0].astype(float), t[1]))[C[:, 0]])) / 0.6
    a, b = F.worn(p, 0.35, hold=False), F.worn(p, 0.35); assert v(a[0]["P"]) > 0.25 and v(b[0]["P"]) < 0.06 and a[1] is p[1] and np.array_equal(p[0]["P"], P.astype(np.float32))
