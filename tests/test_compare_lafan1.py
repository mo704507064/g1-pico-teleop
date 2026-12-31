import importlib.util
import os

import numpy as np

spec = importlib.util.spec_from_file_location("cmp_lafan1", os.path.join(os.path.dirname(__file__), "..", "tools", "compare_gmr_vs_net_lafan1.py"))
C = importlib.util.module_from_spec(spec); spec.loader.exec_module(C)


def test_pair_names_map_to_raw_files_and_pieces(tmp_path):
    (tmp_path / "sub").mkdir()
    for n in ("walk1_subject1", "jumps_p1"):
        (tmp_path / "sub" / f"{n}.bvh").write_text("x")
    assert C.raw_of("lafan1__walk1_subject1_p03", tmp_path) == (str(tmp_path / "sub" / "walk1_subject1.bvh"), 3)
    assert C.raw_of("lafan1__walk1_subject1", tmp_path) == (str(tmp_path / "sub" / "walk1_subject1.bvh"), None)
    assert C.raw_of("lafan1__jumps_p1", tmp_path) == (str(tmp_path / "sub" / "jumps_p1.bvh"), None)      # 文件名本身以 _p1 结尾：按整段
    assert C.raw_of("lafan1__absent_p00", tmp_path) == (None, None)


def test_qpos_interpolation_on_uneven_times_keeps_unit_quaternions():
    t = np.array([0.0, 0.1, 0.4]); q = np.zeros((3, 9)); q[:, 0] = [0, 1, 4]; q[:, 3] = 1; q[2, 3:7] = [-np.cos(0.2), 0, 0, -np.sin(0.2)]   # 同一朝向附近但符号相反
    out = C.nlerp_qpos(t, q, np.array([0.05, 0.25, 9.0]))
    assert np.allclose(out[:, 0], [0.5, 2.5, 4.0]) and np.allclose(np.linalg.norm(out[:, 3:7], axis=1), 1.0)
    assert abs(abs(out[1, 3]) - np.cos(0.1)) < 1e-3                                                     # 没有因为符号相反绕远路


def test_alignment_check_tells_a_shifted_piece_from_the_right_one():
    rng = np.random.default_rng(0); n = 700
    path = np.cumsum(rng.normal(0, 0.01, (n + 300, 3)) * (np.sin(np.arange(n + 300) / 9.0)[:, None] ** 2), axis=0)
    frames = [{"LeftFoot": [path[i], None]} for i in range(n + 300)]
    P = np.zeros((n, 17, 3)); import pico2g1.rotonet as RN
    P[:, RN.A["l_ankle"]] = path[200:200 + n] @ np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]]) * 0.9     # 转了 90°、缩小了：仍是同一段
    assert C.same_motion(frames, 200, P) > 0.99 and C.same_motion(frames, 0, P) < 0.8
