import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
import check_party_motions as C
import rubber_hand_fix as H
from to_partymimic import G1_JOINTS, ROOT

XML = os.path.join(os.path.dirname(__file__), "..", "assets", "g1_train_collision.xml")


def test_finds_clip_with_hands_in_the_floor(tmp_path):
    C.init(XML)
    q = np.zeros((100, 36)); q[:, 3] = 1; q[:, 2] = 0.9; q[:, 2] -= C.lowest(q[:1]).min()          # 脚正好贴地
    assert abs(C.lowest(q).min()) < 1e-9
    bad = q.copy(); bad[50:, 2] -= 0.05                                                             # 后一半陷进地里 5 cm
    for n, x in (("good", q), ("bad", bad)):
        np.savez(tmp_path / f"{n}.npz", fps=np.array([50.0]), joint_pos=x[:, 7:], body_pos_w=x[:, None, :3], body_quat_w=x[:, None, 3:7])
    out, drop = C.main([str(tmp_path), "--workers", "1", "--drop-out", str(tmp_path / "d.txt")], printer=lambda s: None)
    assert [os.path.basename(r["f"]) for r in drop] == ["bad.npz"] and abs(drop[0]["deep"] - 0.5) < 1e-9 and abs(drop[0]["worst"] + 0.05) < 1e-6
    assert (tmp_path / "d.txt").read_text() == "bad\n"


def test_merge_replaces_only_listed_clips_and_keeps_timing(tmp_path):
    ds, sol = tmp_path / "roto_x", tmp_path / "solved"; (ds / "motions" / "d1").mkdir(parents=True); (sol / "roto_x").mkdir(parents=True)
    names = ROOT + G1_JOINTS[::-1]; dt = 0.038249                                                   # 列的顺序故意和 G1 的不同
    json.dump(dict(timestep=dt, qpos_names=names, motions_subdir="motions"), open(ds / "manifest.json", "w"))
    q = np.zeros((80, 36), np.float32); q[:, 3] = 1; q[:, 2] = 0.8; q[:, 7:] = np.arange(29)
    for n in ("a", "b", "c"):
        np.savez(ds / "motions" / "d1" / f"{n}.npz", qpos=q)
    t = np.arange(0, 79 * dt + 1e-9, 1 / 30); s = np.zeros((len(t), 36)); s[:, 3] = 1; s[:, 2] = 0.8; s[:, 7:] = np.arange(29)[::-1]; s[:, 7 + G1_JOINTS.index("left_elbow_joint")] = t
    for n in ("a", "b"):
        np.savez(sol / "roto_x" / f"d1__{n}.npz", qpos=s, joint_names=np.array(["root"] + G1_JOINTS), fps=30.0)
    with open(sol / "roto_x_clean.jsonl", "w") as f:
        for n, r in (("a", "stationary"), ("b", "max_iterations")):
            f.write(json.dumps(dict(name=f"roto_x__d1__{n}", status="ok", reason=r)) + "\n")
    (tmp_path / "l.txt").write_text("d1/a\nd1/b\n"); n, bad = H.merge(str(ds), str(sol), str(tmp_path / "l.txt"), str(tmp_path / "new" / "roto_x"), printer=lambda s: None)
    assert n == 1 and bad == ["d1/b"]
    new = np.load(tmp_path / "new/roto_x/motions/d1/a.npz")["qpos"]; k = names.index("left_elbow_joint")
    assert new.shape == q.shape and np.abs(new[:, k] - np.minimum(np.arange(80) * dt, t[-1])).max() < 1e-4 and np.abs(np.delete(new - q, k, 1)).max() < 1e-5     # 时间轴没变，其余关节一致
    assert os.path.islink(tmp_path / "new/roto_x/motions/d1/c.npz") and np.array_equal(np.load(ds / "motions/d1/a.npz")["qpos"], q)
