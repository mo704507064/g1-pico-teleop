"""完整 roto 数据集：格式来回转换不走样；体检能挑出坏片段；留着考试的片段（连同镜像）不进训练清单。"""
import os
import sys

import numpy as np
import pytest

pytest.importorskip("mujoco")
R = os.path.join(os.path.dirname(__file__), ".."); sys.path[:0] = [R, os.path.join(R, "tools")]
import party_to_any4hdmi as PA
import roto_dataset_finish as F
import to_partymimic as TP


def clip(path, z=0.80, T=100, fps=50.0, j=0.0, nan=False):
    t = np.arange(T) / fps; jp = np.zeros((T, 29), np.float32); jp[:, 15] = .3 * np.sin(3 * t) + j; p = np.stack((.2 * t, 0 * t, z + 0 * t), 1)[:, None].astype(np.float32); q = np.zeros((T, 1, 4), np.float32); q[..., 0] = 1
    if nan:
        jp[3, 2] = np.nan
    np.savez(path, fps=np.array([fps]), joint_pos=jp, body_pos_w=p, body_quat_w=q); return jp


def test_party_to_any4hdmi_round_trip(tmp_path):
    (tmp_path / "s").mkdir(); a = clip(tmp_path / "s" / "拳__01.npz"); clip(tmp_path / "s" / "skipme.npz"); clip(tmp_path / "s" / "bad.npz", nan=True)
    assert PA.main([str(tmp_path / "s"), "--out", str(tmp_path / "roto_kungfu"), "--skip", "skipme"], printer=lambda *_: 0) == 1
    TP.main([str(tmp_path / "roto_kungfu"), "--out", str(tmp_path / "o"), "--workers", "1"], printer=lambda *_: 0); z = np.load(tmp_path / "o" / "roto_kungfu__拳_01.npz"); assert np.abs(z["joint_pos"] - a[: len(z["joint_pos"])]).max() < 1e-6 and len(z["joint_pos"]) >= 99


def test_lists(tmp_path):
    c = tmp_path / "clips"; c.mkdir(); B = "roto_bones_seed_sym__d1__"
    clip(c / f"{B}walk__A1.npz"); clip(c / f"{B}walk__A1_M.npz"); clip(c / f"{B}run__A2.npz"); clip(c / f"{B}other__A3.npz"); clip(c / f"{B}short__A4.npz", T=10); clip(c / "roto_lafan1__sunk.npz", z=0.60); clip(c / "roto_kungfu__x.npz"); clip(c / "roto_kungfu__y.npz"); clip(c / "roto_100style__n.npz", nan=True)
    (tmp_path / "ten.txt").write_text("g1/csv/d1/walk__A1.csv\ng1/csv/d1/walk__A1_M.csv\ng1/csv/d1/run__A2.csv\n"); (tmp_path / "hold.txt").write_text(B + "walk__A1\n"); (tmp_path / "un.txt").write_text("roto_kungfu__y\n")
    L, G = F.main(["--out", str(tmp_path), "--bones-list", str(tmp_path / "ten.txt"), "--holdout", str(tmp_path / "hold.txt"), "--unsolved", str(tmp_path / "un.txt"), "--workers", "1"], printer=lambda *_: 0)
    assert L["t3"] == [B + "run__A2", "roto_kungfu__x"] and L["t4"] == L["t3"] and L["holdout"] == [B + "walk__A1", B + "walk__A1_M"] and B + "other__A3" in L["all"]
    assert {x.split("\t")[0] for x in L["excluded"]} == {B + "short__A4", "roto_lafan1__sunk", "roto_kungfu__y", "roto_100style__n"} and "XtremeMotion" in (tmp_path / "README.md").read_text(encoding="utf-8")
