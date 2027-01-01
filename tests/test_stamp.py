"""PICO 标的时刻不准：训练时照样弄错（pico2g1/rotonet.py 的 stamp）；腿的检查表（g1_live/check_legs.py）"""
import os, sys
import numpy as np
import pytest

from pico2g1 import rotonet as RN
from test_pico_feet import walker


def pairs():
    t, P = walker(900, 1 / 60); q = np.zeros((450, 36)); q[:, 3] = 1; q[:, 2] = 0.75; return [dict(name="w", t_h=t, P=P.astype(np.float32), t_r=np.arange(450) / 30, qpos=q, scale=0.72, ground_z=0.08, leg=0.8, group="bones_seed")]


def test_off_changes_nothing_and_on_moves_only_what_moves():
    a, b = RN.ChainSampler(pairs(), seed=5).batch(64), RN.ChainSampler(pairs(), seed=5, stamp=0.0).batch(64); assert all(np.array_equal(x, y) for x, y in zip(a["X"], b["X"])) and np.array_equal(a["Q"], b["Q"])
    c = RN.ChainSampler(pairs(), seed=5, stamp=0.004).batch(64); assert np.array_equal(a["Q"], c["Q"]) and not np.array_equal(a["X"][0], c["X"][0]) and np.median(np.abs(a["X"][0] - c["X"][0])) < 0.02                            # 标签不动，输入只差几毫秒的路
    s = pairs(); s[0]["P"][:] = s[0]["P"][:1]; d, e = (RN.ChainSampler(s, seed=5, stamp=x).batch(64) for x in (0.0, 0.004)); assert np.allclose(d["X"][0], e["X"][0], atol=1e-5)                                                     # 站着不动：时刻标错也没影响


def test_leg_marks_on_a_known_walk():
    pytest.importorskip("mujoco"); from g1_live import check_legs as C
    h = np.zeros(200); h[20:40] = 0.05 * np.sin(np.linspace(0, np.pi, 20)); h[80:100] = 0.10 * np.sin(np.linspace(0, np.pi, 20)); W = C.swings(h); assert len(W) == 2 and abs(h[W[1][1]] - 0.10) < 1e-3
    H = np.stack((0.5 * h, 0 * h), 1); r = C.lifts(np.stack((h, 0 * h), 1), H); assert len(r) == 2 and np.allclose(r[:, 1] / r[:, 0], 0.5, atol=0.02)
    X = np.zeros((200, 2, 3)); T = np.zeros((200, 2)); Q = np.zeros((200, 36)); L, rub = C.landings(np.stack((h, 0 * h), 1), X, T, Q); assert len(L) == 2 and L[:, 0].max() < 0.5 and rub == 0
    b = h.copy(); b[103:108] += [0.004, 0.008, 0.009, 0.006, 0.002]; L, _ = C.landings(np.stack((b, 0 * h), 1), X, T, Q); assert 7 < L[1, 0] < 11                                                             # 弹起 9 毫米量得出来
    t = np.arange(500) / 50; assert np.sqrt((C.quick(np.sin(2 * np.pi * t)[:, None]) ** 2).mean()) < 0.02 and np.sqrt((C.quick(np.sin(2 * np.pi * 12 * t)[:, None]) ** 2).mean()) > 0.6
