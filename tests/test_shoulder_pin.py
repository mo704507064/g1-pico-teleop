"""肩顶限位的检查：能认出顶限位的帧；对一个可行姿势给出的人体方向，必须找回误差为 0 且不顶限位的解。"""
import os
import sys

import numpy as np
import pytest

pytest.importorskip("mujoco"); pytest.importorskip("scipy")
R = os.path.join(os.path.dirname(__file__), ".."); sys.path.insert(0, os.path.join(R, "tools"))
import pico2g1.rotonet as RN
import pico2g1.train_rotonet as TR
import shoulder_pin_report as S

MJ = next((f for f in (os.environ.get("G1_MJCF", ""), "/home/claude/ext/roto_T800pro/assets/unitree_g1/g1_retarget.xml") if f and os.path.exists(f)), None)


@pytest.mark.skipif(MJ is None, reason="没有 G1 模型")
@pytest.mark.parametrize("side", (0, 1))
def test_pinned_frame_has_a_free_solution(side):
    a = S.Arms(MJ); s = 1 if side == 0 else -1; q = np.zeros(36); q[2], q[3] = .75, 1; q[7 + a.js[side]] = (-2.3, s * .9, s * .4, .6); B = TR.body_positions(a.m, q[None])[0][a.bs[side]]
    H = np.zeros((17, 3)); c = "lr"[side]
    for n, b in zip(("sho", "elb", "wri"), B):
        H[RN.A[f"{c}_{n}"]] = b
    bad = q.copy(); bad[7 + a.js[side]] = (.5, s * np.radians(129), 0, .6); assert a.pinned(bad[None], side)[0] and not a.pinned(q[None], side)[0]
    r = a.check(bad, H, side); assert r[0] > 10 and max(r[2:4]) < .5 and r[4] < 127
