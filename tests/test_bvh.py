"""pico2g1/bvh.py：BVH 解析和正运动学，和 scipy 的欧拉角实现对比。"""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation as R

from pico2g1.bvh import describe, fk, load_bvh

HEAD = """HIERARCHY
ROOT Hips
{
  OFFSET 0.0 90.0 0.0
  CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
  JOINT LeftUpLeg
  {
    OFFSET 9.0 -5.0 0.0
    CHANNELS 3 Zrotation Xrotation Yrotation
    JOINT LeftLeg
    {
      OFFSET 0.0 -40.0 0.0
      CHANNELS 3 Yrotation Xrotation Zrotation
      End Site
      {
        OFFSET 0.0 -38.0 2.0
      }
    }
  }
  JOINT Spine
  {
    OFFSET 0.0 12.0 0.0
    CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
  }
}
MOTION
Frames: %d
Frame Time: 0.008333
"""


def _write(tmp_path, rows):
    p = tmp_path / "a.bvh"
    p.write_text(HEAD % len(rows) + "\n".join(" ".join(f"{x:.6f}" for x in r) for r in rows) + "\n")
    return p


def test_structure_and_end_sites(tmp_path):
    b = load_bvh(_write(tmp_path, np.zeros((2, 18))))
    assert b["names"] == ["Hips", "LeftUpLeg", "LeftLeg", "LeftLeg_end", "Spine"]
    assert list(b["parents"]) == [-1, 0, 1, 2, 0]
    assert b["channels"][3] == [] and len(b["channels"][4]) == 6
    assert abs(b["frame_time"] - 0.008333) < 1e-9 and b["n_frames"] == 2 and b["motion"].shape == (2, 18)
    assert "LeftLeg_end" in describe(b) and "len= 38.053" in describe(b)


def test_fk_matches_scipy_for_mixed_rotation_orders(tmp_path):
    rng = np.random.default_rng(0)
    rows = rng.uniform(-80, 80, (6, 18))
    rows[:, 12:15] = [1.0, 12.5, -0.5]                        # Spine 带位置通道：它代替 OFFSET
    b = load_bvh(_write(tmp_path, rows))
    pos, rot = fk(b)
    assert np.allclose(b["motion"], rows, atol=1e-6)
    rows = b["motion"]                                         # 文件里只写了 6 位小数，用读回来的值做对照
    for t in range(len(rows)):
        r = rows[t]
        R0 = R.from_euler("ZXY", r[3:6], degrees=True).as_matrix()          # 大写 = 按顺序右乘（内旋）
        R1 = R0 @ R.from_euler("ZXY", r[6:9], degrees=True).as_matrix()
        R2 = R1 @ R.from_euler("YXZ", r[9:12], degrees=True).as_matrix()
        p0 = r[0:3]
        p1 = p0 + R0 @ [9.0, -5.0, 0.0]
        p2 = p1 + R1 @ [0.0, -40.0, 0.0]
        p3 = p2 + R2 @ [0.0, -38.0, 2.0]
        p4 = p0 + R0 @ [1.0, 12.5, -0.5]
        assert np.allclose(pos[t], [p0, p1, p2, p3, p4], atol=1e-9)
        assert np.allclose(rot[t, 2], R2, atol=1e-12) and np.allclose(rot[t, 3], R2, atol=1e-12)
        assert np.allclose(rot[t, 4], R0 @ R.from_euler("ZXY", r[15:18], degrees=True).as_matrix(), atol=1e-12)
    assert np.allclose(np.linalg.norm(pos[:, 2] - pos[:, 1], axis=1), 40.0)   # 骨长不随姿态变


def test_frame_selection_and_limits(tmp_path):
    rows = np.random.default_rng(1).uniform(-30, 30, (10, 18))
    p = _write(tmp_path, rows)
    assert load_bvh(p, max_frames=3)["motion"].shape == (3, 18)
    b = load_bvh(p)
    full, _ = fk(b)
    part, _ = fk(b, slice(0, 10, 4))
    assert np.allclose(part, full[::4])


def test_rejects_a_file_without_motion(tmp_path):
    p = tmp_path / "b.bvh"; p.write_text("HIERARCHY\nROOT Hips\n{\n OFFSET 0 0 0\n CHANNELS 3 Zrotation Xrotation Yrotation\n}\n")
    with pytest.raises(ValueError):
        load_bvh(p)
