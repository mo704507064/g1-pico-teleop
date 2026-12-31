"""T11：不理想的电机（motor_model.py）和电机辨识（g1_live/measure_motor.py）"""
import json
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [ROOT, os.path.join(ROOT, "integration", "partymimic")]
pytest.importorskip("mujoco")
import motor_model as MM  # noqa: E402

from g1_live import measure_motor as M  # noqa: E402

POLICY = next((p for p in (os.path.join(ROOT, "g1_live", "models", "policy.json"), os.environ.get("POLICY_JSON", "")) if p and os.path.exists(p)), None)


def test_patch_is_refused_without_the_earlier_ones(tmp_path):
    with pytest.raises(SystemExit):
        MM.apply(str(tmp_path))


def test_new_module_compiles():
    compile(MM.NEW, "motorsim.py", "exec")


def test_cycle_stays_small_and_returns():
    u = M.cycle(); assert np.abs(u).max() <= M.AMP[1] + 1e-9 and u[-1] == 0 and np.abs(np.diff(u)).max() <= M.AMP[1] + 1e-9 and 3 < len(u) * M.SEND < 5


@pytest.mark.skipif(POLICY is None, reason="要有 policy.json（POLICY_JSON=...）")
def test_identifies_a_known_motor():
    c = json.load(open(POLICY)); B = M.Bench(c, np.array(c["default"])); u = M.cycle(); j = 4; x = np.array([14.0, 5.0, .85, 1.2, .8]); Q, V = B.play(j, u, x); t = np.arange(len(Q)) * M.DT; y, e = M.fit(B, j, u, t[::4], Q[::4], V[::4])
    assert abs(y[0] + y[1] - 19) < 2 and abs(y[2] - .85) < .04 and abs(y[3] - 1.2) < .1 and abs(y[4] - .8) < .1 and e < 1e-3
