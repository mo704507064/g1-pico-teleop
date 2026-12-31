"""pico2g1/inverse.py：反推人体点的编码、any4hdmi 数据集的读取和关节重排。"""
import json
import os

import numpy as np

from pico2g1 import inverse as INV
from pico2g1 import rotonet as RN


def _random_q(rng, n):
    q = np.zeros((n, 36)); q[:, :2] = rng.normal(0, 2, (n, 2)); q[:, 2] = rng.uniform(0.2, 0.8, n)
    quat = rng.normal(0, 1, (n, 4)); q[:, 3:7] = quat / np.linalg.norm(quat, axis=1, keepdims=True)
    q[:, 7:] = rng.uniform(-1, 1, (n, 29))
    return q


def test_point_encoding_round_trip_and_independence_of_heading():
    rng = np.random.default_rng(0)
    q = _random_q(rng, 50); P = rng.normal(0, 1, (50, 17, 3)); s, g = 0.76, 0.08
    x, R = INV.robot_features(q)
    assert x.shape == (50, INV.N_IN)
    y = INV.encode_points(P, q, R, s, g)
    back = INV.decode_points(y, q, R, s)
    assert np.allclose(back[..., :2], P[..., :2], atol=1e-9) and np.allclose(back[..., 2], P[..., 2] - g, atol=1e-9)
    # 机器人和人一起绕竖直轴转、一起平移：特征和编码都不变
    c, sn = np.cos(0.9), np.sin(0.9)
    Rz = np.array([[c, -sn, 0], [sn, c, 0], [0, 0, 1]]); shift = np.array([3.0, -1.0, 0.0])
    q2 = q.copy(); q2[:, :3] = q[:, :3] @ Rz.T + shift * s
    q2[:, 3:7] = RN.mat_to_quat(Rz[None] @ RN.quat_to_mat(q[:, 3:7]))
    P2 = P @ Rz.T + shift
    x2, R2 = INV.robot_features(q2)
    assert np.allclose(x2, x, atol=1e-9) and np.allclose(INV.encode_points(P2, q2, R2, s, g), y, atol=1e-9)


def test_joint_reordering_by_name_and_missing_names():
    joints = [f"j{i}" for i in range(29)]
    perm = np.random.default_rng(1).permutation(29)
    names = INV.ROOT_NAMES[:3] + ["root_qw", "root_qx", "root_qy", "root_qz"] + [joints[i] for i in perm]
    q = np.arange(36.0)[None]
    stored = np.concatenate([q[:, :7], q[:, 7:][:, perm]], 1)
    assert np.allclose(stored[:, INV.qpos_order(names, joints)], q)
    try:
        INV.qpos_order(names[:-1], joints); assert False
    except ValueError:
        pass


def test_listing_motions_with_and_without_a_view(tmp_path):
    root = tmp_path / "ds"; (root / "motions" / "a").mkdir(parents=True); (root / "views").mkdir()
    for n in ("a/x.npz", "a/y.npz", "z.npz"):
        np.savez(root / "motions" / n, qpos=np.zeros((3, 36)))
    json.dump(dict(motions_subdir="motions", timestep=0.02, qpos_names=[]), open(root / "manifest.json", "w"))
    (root / "views" / "v.txt").write_text("motions/a/y.npz\nz.npz\n\n")
    man, mroot, rel = INV.list_motions(str(root))
    assert sorted(rel) == ["a/x.npz", "a/y.npz", "z.npz"] and man["timestep"] == 0.02 and os.path.isdir(mroot)
    assert INV.list_motions(str(root), "views/v.txt")[2] == ["a/y.npz", "z.npz"]
