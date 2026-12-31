"""T13：脚抬到位、落地不抖（foot_work.py）和考试里的抬脚、落地成绩"""
import os
import sys
import types

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [ROOT, os.path.join(ROOT, "integration", "partymimic")]
mujoco = pytest.importorskip("mujoco"); torch = pytest.importorskip("torch")
import foot_work as FW  # noqa: E402
import stress as ST  # noqa: E402

XML = os.path.join(ROOT, "assets", "g1_train_collision.xml")


def module():
    x = types.ModuleType("footwork"); src = FW.NEW.replace("from .rotations import mv3\n", ""); exec(compile(src, "footwork.py", "exec"), x.__dict__); return x


def test_sole_height_matches_mujoco():
    M = module(); m = mujoco.MjModel.from_xml_path(XML); d = mujoco.MjData(m); pts, r = M.sole_points(types.SimpleNamespace(mjcf_path=XML), "cpu"); g = np.random.default_rng(0); B = [m.body(n).id for n in M.NAMES]
    for _ in range(20):
        d.qpos[:] = g.uniform(-.4, .4, m.nq); d.qpos[3:7] /= np.linalg.norm(d.qpos[3:7]); mujoco.mj_kinematics(m, d)
        h = M.height(torch.tensor(d.xpos[B]).float(), torch.tensor(d.xmat[B].reshape(2, 3, 3)).float(), pts, r).numpy()
        for k in (0, 1):
            z = min(d.geom_xpos[i][2] - abs(d.geom_xmat[i][8]) * m.geom_size[i][1] - m.geom_size[i][0] for i in range(m.ngeom) if m.geom_bodyid[i] == B[k] and m.geom(i).name.endswith("_collision")); assert abs(z - h[k]) < 1e-5


def test_only_a_low_foot_in_the_air_costs():
    M = module(); f = lambda ref, h, e=0.0: float(M.short(torch.tensor(ref), torch.tensor(h), e))  # noqa: E731
    assert f(.03, .03) == 0 and f(.03, .06) == 0 and abs(f(.03, .01) - .02) < 1e-6 and f(.005, .0) == 0                    # 踩着的脚不算
    assert abs(f(.03, .03, .01) - .01) < 1e-6 and abs(f(.20, .08)) < 1e-7 and abs(f(.20, .05, .01) - .03) < 1e-6            # 最多加 1 cm；最高算到 8 cm


def test_patch_needs_the_earlier_ones(tmp_path):
    with pytest.raises(SystemExit):
        FW.apply(str(tmp_path))


def test_exam_counts_steps_and_landings():
    t = np.arange(400); hr = np.zeros((400, 2)); h = np.zeros((400, 2)); tip = np.zeros((400, 2, 2))
    for s, off in ((0, 60), (1, 90)):
        for a in range(off, 340, 60):
            hr[a: a + 20, s] = .04 * np.sin(np.linspace(0, np.pi, 20)); h[a: a + 20, s] = .02 * np.sin(np.linspace(0, np.pi, 20)); tip[a + 20: a + 32, s, 0] = np.resize([1, -1], 12)
    lift, land = ST.foot_marks(hr, h, tip, np.ones(400, bool), t); L = np.array(lift)
    assert len(L) == 10 and abs(np.median(L[:, 0]) - 4) < .05 and abs(np.median(L[:, 1]) - 2) < .05 and len(land) == 10 and .5 < np.median([x[0] for x in land]) < 1 and not any(x[1] for x in land)
    assert ST.foot_marks(hr, h, tip, np.zeros(400, bool), t) == ([], [])
