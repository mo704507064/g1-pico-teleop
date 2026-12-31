import json

import numpy as np

from qlead.features import DT, HIST, HORIZONS, at_lead, decode, encode_history, encode_targets
from qlead.motionlib import MotionLib, save_any4hdmi


def test_motionlib_roundtrip_and_interp(toy_data, tmp_path):
    lib = MotionLib.from_any4hdmi(toy_data / "val")
    assert lib.D == 7 + 9 and lib.nj == 9
    # 整数帧上取值 = 原始帧；半帧处的关节角 = 相邻两帧的平均
    mid = np.array([0, 1])
    f = np.array([[10, 11], [20, 21]])
    q = lib.at(mid, f * lib.dt)
    assert np.allclose(q[0, 0], lib.motion(0)[10], atol=1e-9)
    h = lib.at(mid, (f[:, :1] + 0.5) * lib.dt)[:, 0]
    assert np.allclose(h[0, 7:], 0.5 * (lib.motion(0)[10, 7:] + lib.motion(0)[11, 7:]), atol=1e-9)
    assert np.allclose(np.linalg.norm(h[:, 3:7], axis=1), 1.0)
    # 超出范围取首帧或末帧
    assert np.allclose(lib.at(np.array([0]), np.array([[-1.0, 1e6]]))[0], lib.motion(0)[[0, -1]])
    # 写出再读回
    save_any4hdmi(tmp_path / "copy", lib, [lib.motion(i) for i in range(len(lib.len))], "copy", dict(kind="test"))
    lib2 = MotionLib.from_any4hdmi(tmp_path / "copy")
    assert lib2.names == lib.names and np.allclose(lib2.q, lib.q, atol=1e-6)
    man = json.loads((tmp_path / "copy" / "manifest.json").read_text())
    assert man["num_motions"] == len(lib.len) and man["qpos_dim"] == lib.D and man["timestep"] == lib.dt


def test_encode_decode_roundtrip(toy_data):
    lib = MotionLib.from_any4hdmi(toy_data / "val")
    mid, t = np.arange(4), np.full(4, 5.0)
    hist = lib.at(mid, t[:, None] - DT * np.arange(HIST - 1, -1, -1)[None])
    fut = lib.at(mid, t[:, None] + np.array(HORIZONS)[None])
    for base in (True, False):
        x, ctx = encode_history(hist, base)
        assert x.shape == (4, HIST * (9 + lib.nj))
        y = encode_targets(fut, ctx)
        back = decode(y, ctx)
        sgn = np.sign((back[..., 3:7] * fut[..., 3:7]).sum(-1, keepdims=True))
        assert np.abs(back[..., :3] - fut[..., :3]).max() < 1e-6
        assert np.abs(sgn * back[..., 3:7] - fut[..., 3:7]).max() < 1e-6
        assert np.abs(back[..., 7:] - fut[..., 7:]).max() < 1e-6
    # 输出全为“零修正”时：带基线 = 线性外推，不带基线 = 保持当前姿态
    x, ctx = encode_history(hist, True)
    zero = encode_targets(np.repeat(hist[:, -1:], len(HORIZONS), 1), dict(ctx, base_p=ctx["base_p"] * 0, base_j=ctx["base_j"] * 0))
    lin = decode(zero, ctx)
    v = (hist[:, -1, 7:] - hist[:, -3, 7:]) / (2 * DT)
    assert np.abs(lin[:, 1, 7:] - (hist[:, -1, 7:] + v * 0.04)).max() < 1e-6


def test_features_do_not_depend_on_world_pose(toy_data):
    """整体平移、绕竖直轴旋转后，输入特征和目标不变（预测器只看相对运动）。"""
    from scipy.spatial.transform import Rotation
    lib = MotionLib.from_any4hdmi(toy_data / "val")
    mid, t = np.arange(3), np.full(3, 4.0)
    seq = lib.at(mid, t[:, None] + DT * np.arange(-(HIST - 1), len(HORIZONS) + 1)[None])
    rz = Rotation.from_euler("z", 1.3)
    moved = seq.copy()
    moved[..., :3] = rz.apply(seq[..., :3].reshape(-1, 3)).reshape(seq[..., :3].shape) + np.array([3.0, -2.0, 0.0])
    q = (rz * Rotation.from_quat(seq[..., 3:7].reshape(-1, 4)[:, [1, 2, 3, 0]])).as_quat()[:, [3, 0, 1, 2]]
    moved[..., 3:7] = q.reshape(seq[..., 3:7].shape)
    xa, fa = encode_history(seq[:, :HIST]); xb, fb = encode_history(moved[:, :HIST])
    ya = encode_targets(seq[:, HIST:], fa); yb = encode_targets(moved[:, HIST:], fb)
    assert np.abs(xa - xb).max() < 1e-5 and np.abs(ya - yb).max() < 1e-5


def test_at_lead(toy_data):
    lib = MotionLib.from_any4hdmi(toy_data / "val")
    q = lib.at(np.zeros(1, int), (2.0 + np.array([0.0, *HORIZONS]))[None])
    now, fut = q[:, 0], q[:, 1:]
    assert np.allclose(at_lead(now, fut, 0.0), now)
    assert np.allclose(at_lead(now, fut, 0.02), fut[:, 0])
    assert np.allclose(at_lead(now, fut, 0.04), fut[:, 1])
    assert np.allclose(at_lead(now, fut, 0.03)[:, 7:], 0.5 * (fut[:, 0, 7:] + fut[:, 1, 7:]))
    assert np.allclose(at_lead(now, fut, 1.0), fut[:, -1])           # 超出最大预测时长时取最大值


def test_multiple_datasets_and_resample(toy_data, toy_model, tmp_path):
    from qlead.motionlib import _resample
    from qlead.synth import write_dataset
    write_dataset(tmp_path / "fps30", toy_model, n=3, seconds=6, seed=3, dt=1 / 30)
    lib = MotionLib.from_any4hdmi([toy_data / "val", tmp_path / "fps30"])
    assert abs(lib.dt - 0.02) < 1e-12 and lib.D == 16 and len(lib.len) == 4 + 3
    assert lib.names[0].startswith("val/") and lib.names[-1].startswith("fps30/")
    assert abs(lib.duration()[-1] - 6.0) < 0.05                       # 重采样后时长不变
    m = MotionLib.from_any4hdmi(toy_data / "val").motion(0)
    up = _resample(m, 0.02, 0.01)
    assert len(up) == 2 * len(m) - 1 and np.allclose(up[::2], m, atol=1e-9)
    assert np.allclose(up[1::2, 7:], 0.5 * (m[:-1, 7:] + m[1:, 7:]), atol=1e-9)
    sub = MotionLib.from_any4hdmi(toy_data / "train", max_motions=5)
    assert len(sub.len) == 5
