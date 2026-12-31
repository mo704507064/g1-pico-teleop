"""手臂标签修复：把一段正确的抬臂换成“翻到另一组解、顶住限位”的坏标签，修完要回到正确的手臂方向；没坏的手臂一个数都不能变。"""
import os
import sys

import numpy as np
import pytest

pytest.importorskip("mujoco"); pytest.importorskip("scipy")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import pico2g1.arm_fix as AF
import pico2g1.rotonet as RN
import pico2g1.train_rotonet as TR

MJ = next((f for f in (os.environ.get("G1_MJCF", ""), "/home/claude/ext/roto_T800pro/assets/unitree_g1/g1_retarget.xml") if f and os.path.exists(f)), None)
pytestmark = pytest.mark.skipif(MJ is None, reason="没有 G1 模型")


def make(am, T=90):
    t = np.linspace(0, 1, T); q = np.zeros((T, 36)); q[:, 2], q[:, 3] = .75, 1
    good = np.stack((-.3 - 2.2 * t, .35 + .4 * np.sin(np.pi * t), .2 * t, .9 - .3 * t), 1); H = np.zeros((T, 17, 3)); A = RN.A; H[:, A["neck"], 2] = .5
    for s in (0, 1):
        q[:, am.js[s]] = good * (AF.SGN if s else 1); u, f, _ = am.frames(good); M = AF.MIR if s else 1.0; k = AF.SIDE[s]; H[:, A[k + "_sho"], 1] = -.15 if s else .15
        H[:, A[k + "_elb"]] = H[:, A[k + "_sho"]] + .28 * u * M; H[:, A[k + "_wri"]] = H[:, A[k + "_elb"]] + .25 * f * M
    return q, H, good


@pytest.mark.parametrize("side", (0, 1))
def test_flipped_arm_is_restored_and_the_other_is_untouched(side):
    am = AF.ArmModel(TR.load_kinematic_model(MJ)); q, H, good = make(am); amap = AF.ArmMap(np.zeros((91, 6)))
    bad = q.copy(); b = good.copy(); k = slice(35, 75); b[k, 0] += np.pi; b[k, 1] = np.minimum(np.pi - b[k, 1], np.radians(129)); b[k, 2] = np.where(b[k, 2] > 0, b[k, 2] - np.pi, b[k, 2] + np.pi); b[k, 2] = np.clip(b[k, 2], *am.lim[2]); bad[:, am.js[side]] = b * (AF.SGN if side else 1)
    out, rep = AF.fix_clip(am, amap, bad, H, 1 / 30); assert list(rep) == [AF.SIDE[side]] and rep[AF.SIDE[side]][40:70].all()
    n = out[:, am.js[side]] * (AF.SGN if side else 1); assert AF.angle(am.frames(n)[0], am.frames(good)[0]).max() < 3 and np.degrees(np.abs(np.diff(n, axis=0))).max() < 15 and np.degrees(n[:, 1]).max() < 90
    rest = [i for i in range(36) if i not in set(am.js[side]) | set(am.wr[side])]; assert np.array_equal(out[:, rest], bad[:, rest])


def test_good_clip_is_returned_as_is():
    am = AF.ArmModel(TR.load_kinematic_model(MJ)); q, H, _ = make(am); out, rep = AF.fix_clip(am, AF.ArmMap(np.zeros((91, 6))), q, H, 1 / 30); assert rep == {} and np.array_equal(out, q)


def test_pinned_shoulder_counts_even_when_the_direction_is_close():
    am = AF.ArmModel(TR.load_kinematic_model(MJ)); q, H, good = make(am); q4 = np.tile([-.5, np.radians(127), .3, .8], (30, 1)); u, f, _ = am.frames(q4); t = np.radians(10); c = AF.unit(np.cross(u, [0, 0, 1.0])); X = np.zeros((30, 12)); X[:, :3], X[:, 3:6] = np.cos(t) * u + np.sin(t) * c, f
    amap = AF.ArmMap(np.zeros((91, 6))); assert AF.bad_frames(am, amap, q4, X, 1 / 30)[0].all(); X[:, :3] = u; assert not AF.bad_frames(am, amap, q4, X, 1 / 30)[0].any()
