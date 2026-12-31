"""pico2g1/skeleton_inverse.py：欧拉角、BVH 写读往返、姿态编码。"""
import numpy as np

from pico2g1 import skeleton_inverse as SI
from pico2g1.bvh import _axis_rot, load_bvh

HEADER = """HIERARCHY
ROOT Root
{
  OFFSET 0 0 0
  CHANNELS 6 Xposition Yposition Zposition Zrotation Yrotation Xrotation
  JOINT Hips
  {
    OFFSET 0 100 0
    CHANNELS 6 Xposition Yposition Zposition Zrotation Yrotation Xrotation
    JOINT LeftLeg
    {
      OFFSET 10 -5 0
      CHANNELS 3 Zrotation Xrotation Yrotation
      JOINT LeftShin
      {
        OFFSET 0 -40 0
        CHANNELS 3 Zrotation Yrotation Xrotation
        End Site
        {
          OFFSET 0 -40 0
        }
      }
    }
    JOINT LeftHand
    {
      OFFSET 20 40 0
      CHANNELS 3 Zrotation Yrotation Xrotation
      JOINT LeftHandIndex1
      {
        OFFSET 5 0 0
        CHANNELS 3 Zrotation Yrotation Xrotation
        End Site
        {
          OFFSET 2 0 0
        }
      }
    }
  }
}
"""


def _template(tmp_path):
    f = tmp_path / "t.bvh"
    f.write_text(HEADER + "MOTION\nFrames: 1\nFrame Time: 0.008333\n" + " ".join(["0"] * 24) + "\n")
    b = load_bvh(str(f))
    return SI.skeleton_of(b, SI.header_text(str(f)))


def test_euler_angles_for_every_axis_order():
    rng = np.random.default_rng(0)
    for order in ("ZYX", "XYZ", "ZXY", "YZX", "XZY", "YXZ"):
        ang = np.stack([rng.uniform(-179, 179, 100), rng.uniform(-85, 85, 100), rng.uniform(-179, 179, 100)], 1)
        R = _axis_rot(order[0], ang[:, 0]) @ _axis_rot(order[1], ang[:, 1]) @ _axis_rot(order[2], ang[:, 2])
        assert np.allclose(SI.euler_from_matrix(R, order), ang, atol=1e-8)


def test_body_joints_exclude_root_fingers_and_end_sites(tmp_path):
    sk = _template(tmp_path)
    assert sk["names"] == ["Hips", "LeftLeg", "LeftShin", "LeftHand"] and sk["parent"] == [-1, 0, 1, 0]
    assert sk["n_channels"] == 24 and np.allclose(sk["offset"][2], [0, -0.4, 0])


def test_bvh_written_then_read_gives_the_same_pose_and_zero_root_and_fingers(tmp_path):
    sk = _template(tmp_path); rng = np.random.default_rng(1); T = 30
    rot = np.stack([_axis_rot("Z", rng.uniform(-170, 170, T)) @ _axis_rot("X", rng.uniform(-80, 80, T)) @ _axis_rot("Y", rng.uniform(-170, 170, T)) for _ in sk["names"]], 1)
    hips = rng.normal(0, 50, (T, 3))
    SI.write_bvh(str(tmp_path / "o.bvh"), sk, rot, hips, 1 / 60)
    b = load_bvh(str(tmp_path / "o.bvh"))
    assert abs(b["frame_time"] - 1 / 60) < 1e-5 and b["n_frames"] == T
    rot2, hips2 = SI.local_pose(b, SI.skeleton_of(b, ""))
    assert np.allclose(rot2, rot, atol=1e-5) and np.allclose(hips2, hips, atol=1e-4)
    assert np.all(b["motion"][:, :6] == 0) and np.all(b["motion"][:, -3:] == 0)        # Root 和手指的通道是 0


def test_pose_encoding_round_trip_and_heading_independence():
    rng = np.random.default_rng(2); N, J = 40, 5
    rot = np.stack([_axis_rot("Z", rng.uniform(-170, 170, N)) @ _axis_rot("Y", rng.uniform(-80, 80, N)) for _ in range(J)], 1)
    hips = rng.normal(0, 30, (N, 3)) + np.array([0, 95.0, 0])
    q = np.zeros((N, 36)); q[:, :3] = rng.normal(0, 1, (N, 3)); qq = rng.normal(0, 1, (N, 4)); q[:, 3:7] = qq / np.linalg.norm(qq, axis=1, keepdims=True)
    _, R = SI.robot_features(q)
    y = SI.encode_pose(rot, hips, q, R, 0.76, 0.08)
    assert y.shape == (N, 3 + 6 * J)
    r2, h2 = SI.decode_pose(y, q, R, 0.76, 0.08)
    assert np.allclose(r2, rot, atol=1e-9) and np.allclose(h2, hips, atol=1e-9)
    # 人和机器人一起绕竖直轴转：编码不变。BVH 坐标里竖直轴是 y。
    from pico2g1 import rotonet as RN
    a = 0.8; Rz = _axis_rot("Z", np.array([np.degrees(a)]))[0]; Ry = _axis_rot("Y", np.array([np.degrees(a)]))[0]
    q2 = q.copy(); q2[:, :3] = q[:, :3] @ Rz.T; q2[:, 3:7] = RN.mat_to_quat(Rz[None] @ RN.quat_to_mat(q[:, 3:7]))
    rot_b = rot.copy(); rot_b[:, 0] = Ry[None] @ rot[:, 0]
    _, R2 = SI.robot_features(q2)
    assert np.allclose(SI.encode_pose(rot_b, hips @ Ry.T, q2, R2, 0.76, 0.08), y, atol=1e-9)


def test_matching_pair_names_to_bvh_files_when_names_contain_double_underscores():
    bvh = {"walk__A01": ["/d/240101/walk__A01.bvh", "/d/240202/walk__A01.bvh"], "jump": ["/d/240101/jump.bvh"], "solo": ["/x/solo.bvh"]}
    assert SI.match_bvh("240202__walk__A01", bvh) == "/d/240202/walk__A01.bvh"       # 动作名里带 "__"，按日期目录取对的那个
    assert SI.match_bvh("240101__jump", bvh) == "/d/240101/jump.bvh"
    assert SI.match_bvh("999999__jump", bvh) == "/d/240101/jump.bvh"                 # 日期对不上时取同名的
    assert SI.match_bvh("solo", bvh) == "/x/solo.bvh" and SI.match_bvh("240101__missing", bvh) is None
