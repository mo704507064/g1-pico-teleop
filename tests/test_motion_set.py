"""统一动作集（motion_set.py）：两边同一份考题；镜像、要道具的只给转换网络；拼接的只收过了 roto 的；跑和跳数得对；原文件不动。"""
import csv
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); P = os.path.join(HERE, "..", "integration", "partymimic"); sys.path[:0] = [P]
import motion_set as B


def test_names_of_the_same_motion():
    h = B.tails("roto_extreme_demo__extreme-demo__sonic__230324__flip_360_hero_landing_003__A304"); b = "roto_bones_seed_sym__230324__flip_360_hero_landing_"
    assert B.tails(b + "003__A304") & h and B.tails(b + "003__A304_M") & h and B.tails(b + "001__A304") & h and not B.tails(b + "003__A305") & h and not B.tails("roto_bones_seed_sym__230324__flip_360_003__A304") & h
    h = B.tails("roto_ground_motions__ground-motions__Take_010_Skeleton0"); assert B.tails("roto_high_dynamic_sequences__ground-motions__Take_010_Skeleton0") & h and not B.tails("roto_ground_motions__ground-motions__Take_011_Skeleton0") & h
    assert not B.tails("roto_100style__100style__Akimbo_BR") & B.tails("roto_100style__100style__Akimbo_FW")


def clip(f, n=150, v=0.0, jump=0, sit=False):
    q = np.zeros((n, 29), np.float32); hip, knee, z = (-1.5, 1.5, 0.45) if sit else (0, 0, 0.79); q[:, [0, 6]] = hip; q[:, [3, 9]] = knee; p = np.zeros((n, 1, 3), np.float32); t = np.arange(n) / 50; p[:, 0, 0] = v * t; p[:, 0, 2] = z
    for i in range(jump):
        s = 20 + 40 * i; k = np.arange(20) / 50; p[s:s + 20, 0, 2] += 9.81 / 2 * k * (0.38 - k)
    w = np.zeros((n, 1, 4), np.float32); w[..., 0] = 1; np.savez(f, fps=np.array([50.0]), joint_pos=q, body_pos_w=p, body_quat_w=w)


def test_running_and_jumping_are_counted(tmp_path):
    clip(tmp_path / "a.npz", 200, 3.0, 2); clip(tmp_path / "b.npz", 200, 1.0); a, b = B.stat(str(tmp_path / "a.npz")), B.stat(str(tmp_path / "b.npz")); assert a[5] == 2 and a[3] > 3 and b[5] == 0 and b[2] == 0; open(tmp_path / "c.npz", "w").write("x"); assert B.stat(str(tmp_path / "c.npz"))[1] is None


def test_one_table_for_both(tmp_path):
    r, b, x = tmp_path / "roto", tmp_path / "base", tmp_path / "fixed"; (r / "clips").mkdir(parents=True); (r / "lists").mkdir(); b.mkdir(); x.mkdir(); S = "roto_bones_seed_sym__"
    n = dict(walk=S + "230101__walk_001__A001", mir=S + "230101__walk_001__A001_M", run=S + "230101__run_001__A001", jump=S + "230101__jump_001__A001", exam2=S + "230324__flip_360_hero_landing_003__A304", exam3=S + "230324__flip_360_hero_landing_002__A304", sit=S + "230101__have_a_sit_001__A001", sitm=S + "230101__have_a_sit_001__A001_M", kneel=S + "230101__kneeling_loop_001__A001", tiny=S + "230101__tiny_001__A001", kung="roto_kungfu__kf_1", style="roto_100style__100style__Akimbo_FW", exam="roto_extreme_demo__extreme-demo__sonic__230324__flip_360_hero_landing_003__A304")
    for k, f in n.items():
        clip(r / "clips" / (f + ".npz"), 20 if k == "tiny" else 150, 3.0 if k == "run" else 0.0, 2 if k == "jump" else 0, k in ("sit", "sitm", "kneel"))
    (r / "lists" / "all.txt").write_text("\n".join(n.values()) + "\n"); (r / "lists" / "holdout.txt").write_text(n["exam"] + "\n"); os.symlink(r / "clips" / (n["walk"] + ".npz"), b / (n["walk"] + ".npz"))
    for k in ("arms_up__0000__a", "arms_up__0001__b", "stall__0000__c", "near__0000__d", "run__0000__e"):
        clip(b / (k + ".npz"))
    clip(x / "arms_up__0000__a.npz", v=0.5); size = {f: os.path.getmtime(r / "clips" / f) for f in os.listdir(r / "clips")}; o = tmp_path / "set"
    (tmp_path / "v7" / "bones").mkdir(parents=True); [open(tmp_path / "v7" / "bones" / (n[k].split("__", 1)[1] + ".npz"), "w").close() for k in ("walk", "mir", "exam2")]; run = lambda *e: subprocess.run([sys.executable, os.path.join(P, "motion_set.py"), "--roto", str(r), "--base", str(b), "--out", str(o), "--workers", "2", *e], capture_output=True, text=True, timeout=200); y = run("--fixed", str(x), "--pairs", str(tmp_path / "v7")); assert y.returncode == 0, y.stdout + y.stderr; assert "v7 用了 3 段" in y.stdout and "已经用过 2 段、没用过 7 段" in y.stdout and "配对里 1 段" in y.stdout, y.stdout
    L = lambda f: set(open(o / "lists" / (f + ".txt")).read().split()); T = {t["名字"]: t for t in csv.DictReader(open(o / "table.csv"))}; pol = {n[k] for k in ("walk", "run", "jump", "kneel", "kung", "style")} | {"arms_up__0000__a", "stall__0000__c"}
    assert L("policy") == pol == {f[:-4] for f in os.listdir(o / "policy")}, (L("policy") ^ pol, y.stdout, T[n["sit"]]); assert os.path.realpath(o / "policy" / "arms_up__0000__a.npz") == str(x / "arms_up__0000__a.npz") and all(os.path.isfile(o / "policy" / (k + ".npz")) for k in pol)
    assert L("retarget") == {n[k] for k in ("walk", "mir", "run", "jump", "sit", "sitm", "kneel", "style", "kung")} and L("exam") == {n[k] for k in ("exam", "exam2", "exam3")} and not L("exam") & (L("policy") | L("retarget")); assert T[n["sit"]]["要道具"] and T[n["sitm"]]["要道具"] and T[n["tiny"]]["不用"].startswith("不到")
    assert size == {f: os.path.getmtime(r / "clips" / f) for f in os.listdir(r / "clips")} and run().returncode != 0
