"""tools/make_roto_pairs.py：单文件的配对数据生成工具（在放数据的服务器上跑）。"""
import importlib.util
import json
from pathlib import Path

import numpy as np

from pico2g1 import rotonet as RN
from pico2g1 import train_rotonet as TR

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("make_roto_pairs", ROOT / "tools" / "make_roto_pairs.py")
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)


def _bvh(path, n, rng):
    """一个只含所需 17 个 SOMA 关节的小骨架：Root → Hips → 其余各点直接挂在 Hips 下。"""
    names = [RN.SOMA_MAP[a] for a in RN.ANAT if a != "pelvis"]
    lines = ["HIERARCHY", "ROOT Root", "{", " OFFSET 0 0 0", " CHANNELS 6 Xposition Yposition Zposition Zrotation Yrotation Xrotation",
             " JOINT Hips", " {", "  OFFSET 0 95 0", "  CHANNELS 6 Xposition Yposition Zposition Zrotation Yrotation Xrotation"]
    for nm in names:
        off = rng.uniform(-40, 40, 3)
        lines += [f"  JOINT {nm}", "  {", f"   OFFSET {off[0]:.4f} {off[1]:.4f} {off[2]:.4f}", "   CHANNELS 3 Zrotation Yrotation Xrotation", "  }"]
    lines += [" }", "}", "MOTION", f"Frames: {n}", "Frame Time: 0.008333"]
    rows = np.zeros((n, 12 + 3 * len(names))); rows[:, 0:3] = 7.0                       # Root 的通道非零：应当被忽略
    rows[:, 6] = np.linspace(0, 50, n); rows[:, 7] = 95; rows[:, 9:12] = rng.uniform(-20, 20, (n, 3))
    path.write_text("\n".join(lines) + "\n" + "\n".join(" ".join(f"{x:.5f}" for x in r) for r in rows) + "\n")


def test_tool_pairs_clips_by_name_and_keeps_both_time_axes(tmp_path):
    rng = np.random.default_rng(0)
    (tmp_path / "bvh" / "240101").mkdir(parents=True); (tmp_path / "roto" / "motions" / "240101").mkdir(parents=True)
    s = 0.7612
    for key, n in (("walk_a", 240), ("jump_b", 360), ("only_bvh", 120)):
        _bvh(tmp_path / "bvh" / "240101" / f"{key}.bvh", n, rng)
        if key != "only_bvh":
            T = int(np.floor((n - 1) * np.sqrt(s) * 30 / 120)) + 1                     # roto 的帧数规则
            q = np.zeros((T, 36), np.float32); q[:, 3] = 1; q[:, 2] = 0.75
            np.savez(tmp_path / "roto" / "motions" / "240101" / f"{key}.npz", qpos=q)
    msgs = []
    n_ok, n_err, checks = M.main(["--bvh-root", str(tmp_path / "bvh"), "--roto-root", str(tmp_path / "roto"), "--out", str(tmp_path / "pairs"),
                                  "--scale", str(s), "--workers", "1"], printer=msgs.append)
    assert (n_ok, n_err, checks) == (2, 0, [])
    assert any("能配上的 2 段" in m for m in msgs) and any("没有做脚踝核对" in m for m in msgs)
    pairs = TR.load_pairs(str(tmp_path / "pairs"))
    assert sorted(p["name"] for p in pairs) == ["240101__jump_b", "240101__walk_a"]
    p = next(x for x in pairs if x["name"].endswith("walk_a"))
    assert p["P"].shape == (120, 17, 3) and abs(p["t_h"][1] - 2 * 0.008333) < 1e-9                    # 降到 60 帧/秒
    assert abs(p["t_r"][1] - RN.human_time_step(s)) < 1e-12 and abs(p["t_r"][-1] - p["t_h"][-1]) < 0.05   # 两条时间轴的总长一致
    t, P = RN.soma_anat(tmp_path / "bvh" / "240101" / "walk_a.bvh")
    assert np.allclose(P[::2], p["P"], atol=1e-6)                                                   # 和库里的读法一致
    assert abs(P[0, RN.A["pelvis"], 0]) < 1e-9 and abs(P[-1, RN.A["pelvis"], 2] - 0.95) < 1e-6        # Root 的平移没有被算进去；z 朝上
    recs = [json.loads(x) for x in (tmp_path / "pairs" / "summary.jsonl").read_text().splitlines()]
    assert len(recs) == 2 and all(abs(r["dur_h"] - r["dur_r"]) < 0.05 for r in recs)
    # 再跑一次：已有的不重做
    assert M.main(["--bvh-root", str(tmp_path / "bvh"), "--roto-root", str(tmp_path / "roto"), "--out", str(tmp_path / "pairs"),
                   "--scale", str(s), "--workers", "1"], printer=msgs.append)[0] == 0


def test_scale_comes_from_the_robot_asset_used_for_solving(tmp_path):
    """真实数据上遇到的情况：G1 的结果是在做过“下半身高度校准”的资产上求解的，它的 robot_height 不是机器人的实际身高。"""
    rng = np.random.default_rng(1)
    (tmp_path / "bvh" / "d").mkdir(parents=True); (tmp_path / "roto" / "motions" / "d").mkdir(parents=True); (tmp_path / "asset").mkdir()
    _bvh(tmp_path / "bvh" / "d" / "a.bvh", 240, rng)
    q = np.zeros((50, 36), np.float32); q[:, 3] = 1
    np.savez(tmp_path / "roto" / "motions" / "d" / "a.npz", qpos=q)
    np.savez(tmp_path / "rig.npz", template_vertices=np.array([[0, 0, 0], [0, 1.785, 0]], np.float32),
             public_joint_names=np.array([], dtype="U1"), public_local_translations=np.zeros((0, 3), np.float32))
    np.savez(tmp_path / "asset" / "soma_targets.npz", robot_height=np.float32(1.50), robot_height_extent=np.float32(1.3226))
    common = ["--bvh-root", str(tmp_path / "bvh"), "--roto-root", str(tmp_path / "roto"), "--rig", str(tmp_path / "rig.npz"), "--workers", "1"]
    msgs = []
    M.main(common + ["--out", str(tmp_path / "p1"), "--robot-dir", str(tmp_path / "asset")], printer=msgs.append)
    assert abs(TR.load_pairs(str(tmp_path / "p1"))[0]["scale"] - 1.50 / 1.785) < 1e-6 and any("robot_height = 1.5000" in m for m in msgs)
    msgs = []
    M.main(common + ["--out", str(tmp_path / "p2")], printer=msgs.append)                       # 不给资产目录：按 G1 原始资产算，并提醒
    assert abs(TR.load_pairs(str(tmp_path / "p2"))[0]["scale"] - M.G1_HEIGHT / 1.785) < 1e-6 and any("没有给 --robot-dir" in m for m in msgs)


def test_low_rate_sources_keep_their_frames_and_carry_the_dataset_name(tmp_path):
    """30 帧/秒的人体文件（LAFAN1）不能再按“源是 120 帧/秒”去隔帧取；--group 写进配对文件，训练时按它分组。"""
    rng = np.random.default_rng(1)
    (tmp_path / "bvh" / "lafan1").mkdir(parents=True); (tmp_path / "roto" / "motions" / "lafan1").mkdir(parents=True)
    s = 0.7595; n = 90
    _bvh(tmp_path / "bvh" / "lafan1" / "walk_p00.bvh", n, rng)
    f = tmp_path / "bvh" / "lafan1" / "walk_p00.bvh"; f.write_text(f.read_text().replace("Frame Time: 0.008333", "Frame Time: 0.033333"))
    T = int(np.floor((n - 1) * np.sqrt(s))) + 1
    q = np.zeros((T, 36), np.float32); q[:, 3] = 1; q[:, 2] = 0.75
    np.savez(tmp_path / "roto" / "motions" / "lafan1" / "walk_p00.npz", qpos=q)
    assert M.main(["--bvh-root", str(tmp_path / "bvh"), "--roto-root", str(tmp_path / "roto"), "--out", str(tmp_path / "pairs"),
                   "--scale", str(s), "--workers", "1", "--group", "roto_lafan1"], printer=lambda *_: None)[:2] == (1, 0)
    p = TR.load_pairs(str(tmp_path / "pairs"))[0]
    assert p["group"] == "roto_lafan1" and p["P"].shape[0] == n and abs(p["t_h"][1] - 0.033333) < 1e-9
    assert abs(p["t_r"][-1] - p["t_h"][-1]) < 0.05
