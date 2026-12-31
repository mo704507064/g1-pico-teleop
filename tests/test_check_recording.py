import importlib.util
from pathlib import Path

import numpy as np

from pico2g1.features import PICO_NAMES

ROOT = Path(__file__).resolve().parent.parent


def _tool():
    spec = importlib.util.spec_from_file_location("check_recording", ROOT / "tools" / "check_recording.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _fake(tmp_path, n=6000, hz=90.0, seed=0):
    """骨盆以 0.5 m/s 向前走；右手腕做幅度 0.4 m、2 Hz 的摆动（峰值约 5 m/s）；其余点跟着骨盆。"""
    rng = np.random.default_rng(seed)
    t = np.cumsum(rng.normal(1 / hz, 0.001, n))
    pos = np.zeros((n, 24, 3)); pos[:, :, 0] = 0.5 * t[:, None]; pos[:, :, 2] = 0.9
    pos[:, PICO_NAMES.index("Right_Wrist"), 1] = 0.4 * np.sin(2 * np.pi * 2.0 * t)
    quat = np.zeros((n, 24, 4)); quat[..., 0] = 1.0
    return t, pos, quat


def _save(d, t, pos, quat, name="inputs_0_0000.npz"):
    d.mkdir(parents=True, exist_ok=True)
    np.savez(d / name, t_ns=(t * 1e9).astype(np.int64), human_pos=pos.astype(np.float32), human_quat=quat.astype(np.float32),
             names=np.array(PICO_NAMES))


def test_clean_recording(tmp_path, capsys):
    tool = _tool()
    t, pos, quat = _fake(tmp_path)
    _save(tmp_path / "s01", t, pos, quat)
    r = tool.main([str(tmp_path / "s01")])
    assert 88 < r["rate_hz"] < 92 and r["segments"] == 1 and abs(r["duration_s"] - 6000 / 90) < 1
    assert r["frozen_pct"] == 0 and r["glitches"] == 0 and r["long_gap_pct"] < 1
    assert 4.5 < r["hand_p99"] < 5.3 and r["foot_p99"] < 0.05           # 手腕峰值 2π·2·0.4 ≈ 5.0 m/s
    assert 0.45 < r["pelvis_p95"] < 0.6 and r["walk_pct"] > 95 and r["fast_hand_pct"] > 50
    assert "[!!]" not in capsys.readouterr().out


def test_problems_are_flagged(tmp_path, capsys):
    tool = _tool()
    t, pos, quat = _fake(tmp_path)
    pos[1000:1100] = pos[1000]                                           # 卡帧 100 帧
    pos[3000, PICO_NAMES.index("Left_Ankle")] += 1.0                     # 一帧跳变 1 m
    t[4000:] += 2.0                                                      # 中间断了 2 秒
    keep = np.ones(len(t), bool); keep[5000:5400:2] = False              # 一段里隔帧丢样本
    _save(tmp_path / "bad", t[keep], pos[keep], quat[keep])
    r = tool.main([str(tmp_path / "bad")])
    out = capsys.readouterr().out
    assert r["segments"] == 2 and r["frozen_pct"] > 1.0 and r["glitches"] >= 1 and r["long_gap_pct"] > 3
    assert out.count("[!!]") >= 3
