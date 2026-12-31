"""tools/bones_seed_probe.py：单文件的数据探查脚本。"""
import importlib.util
import json
from pathlib import Path

import numpy as np

from pico2g1 import bvh as B
from tests.test_bvh import _write

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("bones_seed_probe", ROOT / "tools" / "bones_seed_probe.py")
P = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P)


def test_probe_carries_the_same_reader_as_the_library(tmp_path):
    rows = np.random.default_rng(3).uniform(-40, 40, (5, 18))
    p = _write(tmp_path, rows)
    a, b = B.load_bvh(p), P.load_bvh(p)
    assert a["names"] == b["names"] and np.array_equal(a["motion"], b["motion"])
    assert np.allclose(B.fk(a)[0], P.fk(b)[0], atol=0) and np.allclose(B.fk(a)[1], P.fk(b)[1], atol=0)


def test_probe_reports_skeleton_and_matching_roto_clip(tmp_path):
    rows = np.random.default_rng(4).uniform(-20, 20, (120, 18))
    p = _write(tmp_path, rows)                                 # 120 帧、120 帧/秒 → 1 秒
    roto = tmp_path / "roto"
    (roto / "motions" / "240101").mkdir(parents=True)
    (roto / "manifest.json").write_text(json.dumps({"dt": 1 / 30, "joint_names": ["a", "b"], "robot": "g1"}))
    q = np.zeros((30, 36)); q[:, 2] = 0.78; q[:, 3] = 1.0
    np.savez(roto / "motions" / "240101" / "a.npz", qpos=q)
    msgs = []
    P.main([str(tmp_path), "--roto", str(roto)], printer=msgs.append)
    text = "\n".join(str(m) for m in msgs)
    assert "关节 5 个" in text and "LeftLeg_end" in text and "120.00 帧/秒" in text
    assert "manifest.dt" in text and "qpos: shape (30, 36)" in text and "30.00 帧/秒左右" in text
    msgs = []
    (roto / "motions" / "240101" / "a.npz").rename(roto / "motions" / "240101" / "zzz.npz")
    P.main([str(p), "--roto", str(roto)], printer=msgs.append)
    assert any("没有找到名字以 a 开头" in str(m) for m in msgs) and any("zzz.npz" in str(m) for m in msgs)
