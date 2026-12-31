"""tools/check_prepolicy_chain.py 里不依赖 GMR 和 sim2real 的部分：连续真值轨迹、模拟的 PICO 时序。"""
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as Rot

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import check_prepolicy_chain as C  # noqa: E402


def _qpos(n=60, nj=5, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n) / 30.0
    pos = np.stack([np.sin(t), np.cos(0.5 * t), 0.8 + 0.05 * np.sin(3 * t)], 1)
    quat = (Rot.from_rotvec(np.outer(t, [0.2, -0.3, 1.0])) * Rot.random(random_state=1)).as_quat(scalar_first=True)
    joint = np.sin(np.outer(t, rng.uniform(1, 6, nj)) + rng.uniform(0, 3, nj))
    return np.concatenate([pos, quat, joint], 1)


def test_truth_passes_through_the_data_and_is_smooth_between():
    q = _qpos()
    lo, hi = np.full(5, -10.0), np.full(5, 10.0)
    truth = C.Truth(q, 30.0, lo, hi)
    at = truth(np.arange(len(q)) / 30.0)
    assert np.allclose(at[:, :3], q[:, :3], atol=1e-9) and np.allclose(at[:, 7:], q[:, 7:], atol=1e-9)
    assert C.quat_angle(at[:, 3:7], q[:, 3:7]).max() < 1e-6
    mid = truth(np.arange(len(q) - 1) / 30.0 + 1 / 60.0)                 # 两帧中点：贴近解析的正弦轨迹，比线性插值准
    t = np.arange(len(q) - 1) / 30.0 + 1 / 60.0
    assert np.abs(mid[5:-5, 0] - np.sin(t[5:-5])).max() < 1e-4
    assert np.allclose(np.linalg.norm(mid[:, 3:7], axis=1), 1.0, atol=1e-9)
    assert np.allclose(truth(-1.0), truth(0.0)) and np.allclose(truth(99.0), truth(truth.t_end))      # 范围外取端点
    clipped = C.Truth(q, 30.0, np.full(5, -0.5), np.full(5, 0.5))(t)
    assert clipped[:, 7:].min() >= -0.5 and clipped[:, 7:].max() <= 0.5   # 关节限位


def test_pico_stream_timing():
    t_true, arrive = C.pico_stream(60.0, np.random.default_rng(0))
    gaps = np.diff(t_true) / C.MS
    assert abs(gaps.mean() - 11.1) < 0.2 and gaps.min() >= 0.5 * 11.1 - 1e-6
    assert np.all(np.diff(arrive) >= 0) and np.all(arrive - t_true >= 4 * C.MS)      # 到达顺序不乱，最少晚 4 ms
    assert set(C.CONFIGS) >= {"new", "stock"}
    assert C.CONFIGS["new"]["future_steps"][-1] == 3 and C.CONFIGS["new"]["tolerance_s"] == 0.015 and C.CONFIGS["new"]["late_extrap_s"] == 0.012
    assert C.CONFIGS["stock"]["future_steps"][-1] == 4 and C.CONFIGS["stock"]["tolerance_s"] == 0.040
