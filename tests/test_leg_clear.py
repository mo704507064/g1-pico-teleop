"""T10：两腿距离的训练惩罚（leg_clear.py）和一字步、交叉步片段（cross_mix.py）"""
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [ROOT, os.path.join(ROOT, "integration", "partymimic")]
torch = pytest.importorskip("torch"); mujoco = pytest.importorskip("mujoco")
import cross_mix as C  # noqa: E402
import leg_clear as L  # noqa: E402


def test_patch_is_refused_without_the_earlier_ones(tmp_path):
    with pytest.raises(SystemExit):
        L.apply(str(tmp_path))
    for _, b in L.TRAIN:
        assert "LEG" in b or "leg_" in b


def _clip(name="day_03"):
    z = np.load(os.path.join(ROOT, "integration", "partymimic", "exam_new", name + ".npz")); return z["body_pos_w"][:, 0].astype(float), z["body_quat_w"][:, 0].astype(float), z["joint_pos"].astype(float)


def test_solver_keeps_feet_where_asked():
    B = C.Legs(); p, r, q = (x[100:140] for x in _clip()); P, R = B.feet(p, r, q); P[:, 0, 2] += .02; P[:, 1, 2] += .02                 # 两只脚都抬高 2 cm：腿弯一点就够得着
    q2, e = B.solve(p, r, q, P, R); assert e.max() < 2e-3 and np.array_equal(q2[:, 12:], q[:, 12:]); lo, hi = np.concatenate(B.lim).T; assert (q2[:, :12] >= lo - 1e-9).all() and (q2[:, :12] <= hi + 1e-9).all()


def test_made_clips_are_narrow_and_legs_stay_apart():
    B = C.Legs(); d = os.path.join(ROOT, "integration", "partymimic", "exam_cross")
    for n in ("made_0", "made_2"):
        z = np.load(os.path.join(d, n + ".npz")); p, r, q = z["body_pos_w"][:, 0].astype(float), z["body_quat_w"][:, 0].astype(float), z["joint_pos"].astype(float); P, _ = B.feet(p, r, q); lat, _ = C.lateral(P, C.smooth(C.yaw_of(r), 12))
        assert (lat < .03).mean() > .05 and B.gaps(p, r, q, range(0, len(q), 3)).min() > .005 and np.abs(np.diff(q[:, :12], axis=0)).max() * 50 < 25


def test_smooth_and_yaw():
    x = np.ones((30, 2)) * 3; assert np.allclose(C.smooth(x, 4), 3); a = np.linspace(0, 7, 50); r = np.stack((np.cos(a / 2), 0 * a, 0 * a, np.sin(a / 2)), 1); assert np.allclose(C.yaw_of(r) - C.yaw_of(r)[0], a)


def test_gap_matches_mujoco():
    """两腿最近距离和 MuJoCo 逐对算的一致；离得近的时候差不到 6 mm（脚上少算了两根夹在中间的胶囊）"""
    pytest.importorskip("partymimic.env", reason="要在打过改动的 PartyMimic 里跑"); ok = pytest.importorskip("partymimic.legclear"); from partymimic.robot import get_robot
    robot = get_robot("g1mj"); G = ok.LegGap(robot, "cpu"); q = _clip("day_14")[2][::5]; g = G.gap(torch.tensor(q, dtype=torch.float32)).numpy(); B = C.Legs(); g0 = np.array([B.gap() for x in q if B.set(np.zeros(3), np.array([1., 0, 0, 0]), x) is None]); k = g0 < .1; assert k.any() and np.abs(g - g0)[k].max() < 6e-3
