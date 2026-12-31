"""T9 的两处改动：换手臂的片段（arms_mix.py）、滞后的训练方式（lag_aware.py，在 A 的训练器里另外核对过每一小步的指令）"""
import importlib.util
import os

import numpy as np
import pytest

D = os.path.join(os.path.dirname(__file__), "..", "integration", "partymimic")


def load(n):
    s = importlib.util.spec_from_file_location(n, os.path.join(D, n + ".py")); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


def test_runs_bridges_short_breaks():
    A = load("arms_mix"); ok = np.zeros(100, bool); ok[10:40] = ok[43:70] = ok[90:95] = True
    assert A.runs(ok, 20, 5) == [(10, 70)] and A.runs(ok, 20, 0) == [(10, 40), (43, 70)] and A.runs(ok, 50) == []


@pytest.mark.parametrize("T", [200, 350, 500])
def test_arms_are_swapped_without_a_jump(T):
    A = load("arms_mix")
    for seed in range(20):
        rng = np.random.default_rng(seed); t = np.arange(T)[:, None] / 50; own = .3 * np.sin(3 * t + np.arange(14)); up = lambda: -2 + .2 * np.sin(4 * np.arange(rng.integers(100, 300))[:, None] / 50 + np.arange(14))
        q = A.compose(own.copy(), up, rng); assert q.shape == own.shape and np.array_equal(q[:5], own[:5])
        assert np.abs(np.diff(q, axis=0)).max() * 50 < 12 and (q.mean(1) < -1.5).mean() > .3                          # 最快 12 rad/s；举手占三成以上


def test_lag_patch_refuses_an_unpatched_copy(tmp_path):
    with pytest.raises(SystemExit):
        load("lag_aware").apply(str(tmp_path))
