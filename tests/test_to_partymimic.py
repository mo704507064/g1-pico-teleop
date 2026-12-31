import importlib.util
import json
import os

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location("to_party", os.path.join(os.path.dirname(__file__), "..", "tools", "to_partymimic.py"))
C = importlib.util.module_from_spec(spec); spec.loader.exec_module(C)


def _ds(root, name, dt, keys, order=None, T=101):
    d = root / name; names = C.ROOT + C.G1_JOINTS; order = order or list(range(36)); t = np.arange(T) * dt
    q = np.zeros((T, 36)); q[:, 0] = 1.5 * t; q[:, 2] = 0.8; q[:, 3] = np.cos(0.5 * t); q[:, 6] = np.sin(0.5 * t); q[:, 7:] = 0.1 * np.arange(29)[None] * t[:, None]      # 前进 1.5 m/s、转 1 rad/s、关节匀速
    q[::7, 3:7] *= -1                                                          # 四元数的符号跳变不能影响结果
    for k in keys:
        f = d / "motions" / (k + ".npz"); f.parent.mkdir(parents=True, exist_ok=True); np.savez(f, qpos=q[:, order].astype(np.float32))
    (d / "manifest.json").write_text(json.dumps(dict(qpos_names=[names[i] for i in order], timestep=dt, motions_subdir="motions")))
    return d


def test_real_time_is_kept_and_columns_follow_the_joint_names(tmp_path):
    dt = 0.03824929; perm = list(range(7)) + list(range(35, 6, -1))            # 关节列倒着放：要按名字找回来
    a = _ds(tmp_path, "roto_x", dt, ["d1/clip", "d2/clip"], perm); b = _ds(tmp_path, "roto_y", 1 / 30, ["d1/clip"])
    n, _ = C.main([str(a), str(b), "--out", str(tmp_path / "out"), "--workers", "1"], printer=lambda *_: None)
    assert n == 3 and sorted(os.listdir(tmp_path / "out")) == ["roto_x__d1__clip.npz", "roto_x__d2__clip.npz", "roto_y__d1__clip.npz"]   # 同名片段不覆盖
    for f, step in (("roto_x__d1__clip.npz", dt), ("roto_y__d1__clip.npz", 1 / 30)):
        z = np.load(tmp_path / "out" / f); t = np.arange(len(z["joint_pos"])) / 50
        assert abs(t[-1] - 100 * step) < 0.021 and float(z["fps"][0]) == 50
        assert np.allclose(z["body_pos_w"][:, 0, 0], 1.5 * t, atol=1e-5) and np.allclose(z["joint_pos"], 0.1 * np.arange(29)[None] * t[:, None], atol=1e-5)
        qz = z["body_quat_w"][:, 0]; ang = 2 * np.arctan2(qz[:, 3] * np.sign(qz[:, 0]), np.abs(qz[:, 0])); assert np.allclose(np.unwrap(ang), t, atol=1e-4)


def test_list_applies_only_to_bones_seed_and_existing_output_is_refused(tmp_path):
    a = _ds(tmp_path, "roto_bones_seed_sym", 0.038, ["210707/a", "210707/b", "220705/a"]); b = _ds(tmp_path, "roto_lafan1", 0.038, ["lafan1/w", "lafan1/x"])
    (tmp_path / "l.txt").write_text("g1/csv/210707/a.csv\ng1/csv/220705/a.csv\ng1/csv/220705/missing.csv\n"); (tmp_path / "d.txt").write_text("# 注释\nlafan1/x\n")
    lines = []; n, _ = C.main([str(a), str(b), "--out", str(tmp_path / "o"), "--list", str(tmp_path / "l.txt"), "--drop", str(tmp_path / "d.txt"), "--workers", "1"], printer=lines.append)
    assert n == 3 and "清单里有 1 段" in lines[0] and "去掉 1 段" in lines[1]
    with pytest.raises(SystemExit):
        C.main([str(b), "--out", str(tmp_path / "o"), "--workers", "1"])
