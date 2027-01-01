import os, re, sys

import numpy as np

R = os.path.join(os.path.dirname(__file__), ".."); sys.path.insert(0, os.path.join(R, "tools"))


def test_final_robot_binding_is_left_right_symmetric():
    z = np.load(os.path.join(R, "assets", "g1_final", "retarget_slots.npz")); b = [str(x) for x in z["body_names"]]; other = lambda n: re.sub("^(left|right)", lambda m: "right" if m[1] == "left" else "left", n); S = np.array([1.0, -1.0, 1.0])
    key = lambda n, p, c: (n, *np.round(p * 1e5).astype(int), round(float(c), 6)); a = sorted(key(n, p, c) for n, p, c in zip(b, z["local_pos"], z["point_costs"])); m = sorted(key(other(n), p * S, c) for n, p, c in zip(b, z["local_pos"], z["point_costs"])); assert a == m
    s = np.load(os.path.join(R, "assets", "g1_final", "soma_targets.npz")); assert np.array_equal(s["slot_ids"], z["slot_ids"]) and len(set(z["slot_ids"].tolist())) == len(b) and np.allclose(s["slot_bary"].sum(1), 1, atol=1e-5) and set(s["normal_slot"].tolist()) == set(range(len(b)))


def test_fifty_hz_is_smooth_and_keeps_length():
    from to_partymimic import resample
    import retarget_finish as F
    dt = 1 / (30 * np.sqrt(0.7612)); t = np.arange(80) * dt; f = lambda t: np.sin(2 * np.pi * 1.5 * t); q = np.zeros((80, 36)); q[:, 3] = 1; q[:, 7:] = f(t)[:, None]; a, b = F.to_50hz(q, dt), resample(q, dt); x = np.arange(len(a)) / 50
    assert len(a) == len(b) and np.abs(a[:, 7] - f(x)).max() < 0.15 * np.abs(b[:, 7] - f(x)).max() and np.allclose(np.linalg.norm(a[:, 3:7], axis=1), 1); acc = lambda y: np.abs(np.diff(y[:, 7], 2) * 2500 - np.diff(f(x), 2) * 2500).max(); assert acc(a) < 0.3 * acc(b)
    assert F.to_50hz(q, dt, np.full(29, -0.5), np.full(29, 0.5))[:, 7:].max() == 0.5


def test_only_the_bad_moment_is_cut(tmp_path, monkeypatch):
    """长动作里一两帧不合格：剪掉那一下，别的留下；坏得多的整段不要；配对剪在同样的时刻"""
    import json, sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools")); import retarget_finish as F
    bad = np.zeros(1000, bool); bad[[300, 301, 950]] = True; monkeypatch.setattr(F, "bad_frames", lambda q: bad); monkeypatch.setattr(F.Q, "metrics", lambda q, fps: {}); monkeypatch.setattr(F.Q, "why", lambda r: ""); q = np.zeros((1000, 36))
    assert F.pieces(q) == [(0, 290), (312, 940)]                               # 前后各多剪 10 帧；最后 39 帧太短，不要
    bad[::50] = True; assert F.pieces(q) == []
    r = dict(name="roto_lafan1__lafan1__walk1", cut=[[0, 290], [312, 940]]); assert F.made(r) == ["roto_lafan1__lafan1__walk1__cut1", "roto_lafan1__lafan1__walk1__cut2"] and F.made(dict(name="a")) == ["a"]
    th, tr = 1 / 60, 1 / 26; P = np.repeat((np.arange(1200) * th)[:, None, None], 3, 2); x = np.repeat((np.arange(520) * tr)[:, None], 36, 1); np.savez(tmp_path / "a.npz", P=P, qpos=x, dt_h=th, dt_r=tr, scale=0.7, ground_z=0.08, leg=0.8); F.crop_pair(str(tmp_path / "a.npz"), str(tmp_path / "b.npz"), 312 / 50, 939 / 50); z = np.load(tmp_path / "b.npz")
    assert np.allclose(z["P"][:, 0, 0] - z["t_h"], 6.24) and np.allclose(z["qpos"][:, 0] - z["t_r"], 6.24) and 0 <= z["t_h"][0] < th and 0 <= z["t_r"][0] < tr and z["t_h"][-1] <= 12.54 + 1e-9 and "dt_h" not in z.files and float(z["scale"]) == 0.7


def test_cut_pieces_of_an_exam_clip_stay_out_and_stay_together():
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "integration", "partymimic")); from motion_set import tails
    from pico2g1.train_rotonet import split_by_motion
    k = "roto_bones_seed_sym__230119__jog_ff_stop_270_001__A127"; assert tails(k + "__cut2") == tails(k) and tails(k.replace("_001__", "_003__") + "__cut1") & tails(k)
    tr, va = split_by_motion([dict(name=f"m{i}{s}") for i in range(200) for s in ("", "_M", "__cut1", "__cut2")], 0.3); g = lambda L: {p["name"].partition("__cut")[0].replace("_M", "") for p in L}; assert va and not g(tr) & g(va)
