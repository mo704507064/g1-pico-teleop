import json, os, sys
import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))

XML = """<mujoco><compiler angle="radian"/><worldbody><body name="pelvis" pos="0 0 0.8"><freejoint/><geom size="0.05"/>
  <body name="left_ankle_roll_link" pos="0 0.1 -0.76"><joint name="left_ankle_roll_joint" axis="1 0 0"/><geom size="0.02"/></body>
  <body name="right_ankle_roll_link" pos="0 -0.1 -0.76"><joint name="right_ankle_roll_joint" axis="1 0 0"/><geom size="0.02"/></body></body></worldbody></mujoco>"""


def _dataset(tmp, name, root_z, jump=False):
    d = tmp / name; (d / "motions").mkdir(parents=True)
    names = ["root_tx", "root_ty", "root_tz", "root_qw", "root_qx", "root_qy", "root_qz", "left_ankle_roll_joint", "right_ankle_roll_joint"]
    json.dump(dict(dataset_name=name, motions_subdir="motions", timestep=0.02, qpos_names=names), open(d / "manifest.json", "w"))
    for k in range(3):
        q = np.zeros((60, 9), np.float32); q[:, 2] = root_z; q[:, 3] = 1.0
        if jump and k == 0:
            q[30:, 7] = 1.0                                                     # 一帧里关节跳了 57°
        np.savez(d / "motions" / f"c{k}.npz", qpos=q)
    return d


def test_feet_check_separates_a_low_dataset_and_finds_a_jump(tmp_path):
    import check_feet_any4hdmi as C
    _dataset(tmp_path, "good", 0.797); _dataset(tmp_path, "sunk", 0.764, jump=True)      # 第二个数据集整体低 33 mm
    xml = tmp_path / "m.xml"; xml.write_text(XML)
    rows = {r["name"]: r for r in C.main([str(tmp_path), "--mjcf", str(xml), "--nominal-mm", "37"], printer=lambda *a: None)}
    assert abs(rows["good"]["clip_offset_med_mm"]) < 0.5 and rows["good"]["low_share"] == 0 and rows["good"]["jump_share"] == 0
    assert abs(rows["sunk"]["clip_offset_med_mm"] + 33) < 0.5 and rows["sunk"]["low_share"] == 1.0 and rows["sunk"]["clips_off_15mm_share"] == 1.0
    assert rows["sunk"]["jump_share"] > 0 and abs(rows["sunk"]["jump_max_deg"] - 57.3) < 0.5


def test_fix_levels_the_ground_and_clamps_joints_without_touching_the_source(tmp_path):
    import fix_any4hdmi as F, check_feet_any4hdmi as C
    xml = tmp_path / "m.xml"; xml.write_text(XML.replace('axis="1 0 0"/>', 'axis="1 0 0" range="-0.26 0.26"/>'))
    d = _dataset(tmp_path, "sunk", 0.764)                                        # 整体低 33 mm（标称脚高 37 mm）
    (d / "views").mkdir(); (d / "views" / "v.txt").write_text("motions/c0.npz\n")
    q = np.load(d / "motions" / "c1.npz")["qpos"].copy(); q[10:20, 7] = 0.3; np.savez(d / "motions" / "c1.npz", qpos=q)   # 一个关节有 10 帧超出范围 0.04 rad
    before = np.load(d / "motions" / "c0.npz")["qpos"].copy()
    r = F.main([str(d), str(tmp_path / "fixed"), "--mjcf", str(xml), "--nominal-mm", "37"], printer=lambda *a: None)
    assert len(r["shifted"]) == 3 and all(abs(o + 0.033) < 1e-4 for _, o in r["shifted"]) and r["clamped"] == 10 and abs(r["excess_deg"].max() - np.degrees(0.04)) < 0.01
    assert np.array_equal(np.load(d / "motions" / "c0.npz")["qpos"], before)                       # 原数据没动
    fx = np.load(tmp_path / "fixed" / "motions" / "c1.npz")["qpos"]
    assert fx.dtype == np.float32 and abs(fx[0, 2] - 0.797) < 1e-5 and abs(fx[15, 7] - 0.26) < 1e-6 and fx[15, 8] == 0
    man = json.load(open(tmp_path / "fixed" / "manifest.json")); assert man["fix"]["clips_shifted"] == 3 and (tmp_path / "fixed" / "views" / "v.txt").exists()
    rows = C.main([str(tmp_path / "fixed"), "--mjcf", str(xml), "--nominal-mm", "37"], printer=lambda *a: None)
    assert abs(rows[0]["clip_offset_med_mm"]) < 0.5 and rows[0]["hard_share"] == 0


def test_levelling_uses_standing_frames_not_the_lowest_foot_level(tmp_path):
    """站着的时候脚在标称高度，蹲下去的那段脚陷进地面 4 cm：不能因为那段把整段抬高。"""
    import fix_any4hdmi as F
    xml = tmp_path / "m.xml"; xml.write_text(XML.replace('axis="1 0 0"/>', 'axis="1 0 0" range="-0.26 0.26"/>'))
    d = _dataset(tmp_path, "mixed", 0.797)
    for k in range(3):
        q = np.load(d / "motions" / f"c{k}.npz")["qpos"].copy(); q[35:, 2] = 0.757; np.savez(d / "motions" / f"c{k}.npz", qpos=q)   # 后 25 帧整体低 4 cm（脚陷地）
    r = F.main([str(d), str(tmp_path / "fixed"), "--mjcf", str(xml), "--nominal-mm", "37"], printer=lambda *a: None)
    assert len(r["shifted"]) == 3 and all(abs(o) < 1e-4 for _, o in r["shifted"])            # 以站姿为准：不平移
    q = np.load(d / "motions" / "c2.npz")["qpos"].copy(); q[5:9, 7] = 0.26 + np.radians(20); np.savez(d / "motions" / "c2.npz", qpos=q)   # 超限 20°：太多，不硬夹
    r3 = F.main([str(d), str(tmp_path / "fixed3"), "--mjcf", str(xml), "--nominal-mm", "37"], printer=lambda *a: None)
    assert r3["suspects"] == ["c2.npz"] and abs(np.load(tmp_path / "fixed3" / "motions" / "c2.npz")["qpos"][6, 7] - q[6, 7]) < 1e-6
    assert (tmp_path / "fixed3" / "suspect_clips.txt").read_text() == "c2.npz\n"
    d2 = _dataset(tmp_path, "lying", 0.20)                                                    # 躺倒（绕 y 转 90°，脚底不朝下）：没有站姿帧，整段不动
    for k in range(3):
        q = np.load(d2 / "motions" / f"c{k}.npz")["qpos"].copy(); q[:, 3] = q[:, 5] = np.sqrt(0.5); np.savez(d2 / "motions" / f"c{k}.npz", qpos=q)
    r2 = F.main([str(d2), str(tmp_path / "fixed2"), "--mjcf", str(xml), "--nominal-mm", "37"], printer=lambda *a: None)
    assert len(r2["shifted"]) == 0 and len(r2["skipped"]) == 3


def test_elevated_clips_and_joint_stats(tmp_path):
    import io, elevated_clips as E, joint_stats as J
    xml = tmp_path / "m.xml"; xml.write_text(XML)
    d = _dataset(tmp_path, "boxes", 0.797)
    q = np.load(d / "motions" / "c1.npz")["qpos"].copy(); q[:, 2] += 0.30; q[:, 7] = 0.1; np.savez(d / "motions" / "c1.npz", qpos=q)   # 这一段整段站在 30 cm 高的地方
    out, err = io.StringIO(), io.StringIO()
    rows = E.main([str(d), "--mjcf", str(xml), "--nominal-mm", "37"], out=out, err=err)
    assert out.getvalue().split() == ["c1.npz"] and abs(rows[0][2] - 0.30) < 1e-3
    r = J.main([str(d), "--joints", "left_ankle_roll_joint", "--match", "c1"], printer=lambda *a: None)
    assert abs(r[0][2] - np.degrees(0.1)) < 1e-4
