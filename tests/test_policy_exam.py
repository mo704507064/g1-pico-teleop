"""策略考试的评分：按帧数加权；四条标准各自能判出来。"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "integration", "partymimic"))
import exam as E

clip = lambda p, a, n: dict(progress=[p], ankle=[a * a], wrist=[900.0], acc=[225.0], shake=[0.04], n=n)


def test_score_is_weighted_by_frames():
    s = E.score(dict(x=clip(1.0, 40.0, 300), y=clip(0.5, 80.0, 100))); assert s["done"] == 50 and s["progress"] == 75 and abs(s["ankle"] - ((3 * 1600 + 6400) / 4) ** 0.5) < 1e-6 and abs(s["wrist"] - 30) < 1e-6 and abs(s["acc"] - 15) < 1e-6


def test_verdict():
    ok = dict(done=100, ankle=49.0, wrist=39.0, acc=15.0); assert E.verdict(ok, dict(ok, acc=17.9)) == []
    assert len(E.verdict(dict(ok, ankle=53.0, wrist=43.0), dict(ok, done=90, acc=25.0))) == 4
    off = dict(ankle=52.5, wrist=42.5); assert E.verdict(dict(ok, ankle=53.0, wrist=43.0), dict(ok, acc=15.0), off) == [] and len(E.verdict(dict(ok, ankle=54.0, wrist=44.0), ok, off)) == 2


def test_a_longer_buffer_is_read_from_the_policy(tmp_path):
    import torch
    for name, g, want in (("T16", dict(goal_frames=3, known_future="4:1"), (0, 0)), ("T17", dict(goal_frames=5, known_future="6:1", arm_lead="2:1"), (2, 2)), ("T17b", dict(goal_frames=5, known_future="6:1", arm_lead=""), (2, 0)), ("官方", dict(goal_frames=10), (0, 0))):
        p = tmp_path / f"{name}.pt"; torch.save(dict(args=g), p); assert E.longer(str(p)) == want
    ok = dict(done=100, ankle=70.0, wrist=39.0, acc=15.0); assert len(E.verdict(ok, ok)) == 1 and E.verdict(ok, ok, None, 2) == []


def test_real_paper_is_complete():
    d = os.path.join(os.path.dirname(E.__file__), "exam_real"); assert sorted(os.listdir(d)) == [f"real{i:02d}.npz" for i in range(9)]
