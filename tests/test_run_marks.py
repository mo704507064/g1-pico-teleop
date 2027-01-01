"""跑步抬脚、朝向、走出的路（pico2g1/gait_marks.py）"""
import numpy as np

from pico2g1.gait_marks import bearings, level, running, swings


def gait(n=400, high=0.12, float_=0.0, period=36):
    t = np.arange(n); p = np.stack([np.sin(2 * np.pi * t / period), -np.sin(2 * np.pi * t / period)], 1); return np.maximum(p, 0) * high + float_


def test_running_swings_count_at_any_height_and_floating_does_not():
    on = np.ones(400, bool); f = np.arange(400); a = np.array(swings(gait(), 0.5 * gait(), on, f)); assert len(a) > 15 and np.allclose(a[:, 0], 12, atol=0.2) and np.allclose(a[:, 1], 6, atol=0.2)
    b = np.array(swings(gait(high=0.03, float_=0.02), gait(high=0.03), on, f)); assert np.allclose(b[:, 0], 3, atol=0.1) and np.allclose(b[:, 1], 3, atol=0.1)         # 参考飘 2 厘米：不算抬脚
    assert level(gait(float_=0.02)).min() == 0 and not swings(gait(), gait(), np.zeros(400, bool), f)


def test_running_is_found():
    r = np.zeros((400, 3)); r[:, 0] = np.arange(400) / 50 * 2.5; assert running(gait(), r)[50:350].all(); r[:, 0] = np.arange(400) / 50 * 0.6; assert not running(gait(), r).any()


def test_heading_turning_and_distance():
    t = np.arange(600) / 50; yaw = 90 * np.sin(2 * np.pi * t / 4); ref = np.stack((t * 1.0, 0 * t, yaw, yaw + 5, yaw - 5), 1); f = np.arange(600); on = np.ones(600, bool)
    lag = lambda k, s=1.0: np.stack((s * np.maximum(t - k / 50, 0), 0 * t, *(np.interp(t - k / 50, t, ref[:, j]) for j in (2, 3, 4))), 1)
    y, u, toe, w = bearings(ref, lag(4), f, on); assert y.max() < 0.5 and len(u) > 100 and toe.max() < 0.5 and abs(w[0] / w[1] - 1) < 0.02                       # 慢 4 拍是电机和身体的滞后，不算错
    y, u, toe, w = bearings(ref, lag(8, 0.7), f, on); assert np.median(u) > 6 and np.median(u) > np.median(y) and abs(w[0] / w[1] - 0.7) < 0.02
    x = lag(4); x[:, 2:] = (x[:, 2:] + 360 + 180) % 360 - 180; assert bearings(ref, x, f, on)[0].max() < 0.5; assert len(bearings(ref, x, f, np.zeros(600, bool))[0]) == 0


def test_score_table_has_the_running_part(capsys):
    from pico2g1 import score_card as SC
    c = lambda **k: [dict(name="真走真跑：直跑，电机晚 10", fall=0, n=9, sec=60.0, late_leg=75, late_arm=70, fullness=95, shake=1.0, rock=1, hop=0, flat=30, wob=60, flown=90, **{**{f"{a}_{b}": v for a in ("walk", "run") for b, v in dict(swings=50, share=95, drag=2, yaw=3, turn=8, toe=4, way=95).items()}, **k})]
    o = SC.by_run(c(run_share=40)); assert o["跑.share"] == 40 and o["走.share"] == 95 and o["fall"] == 0; v = {("run", k): x for k, x in SC.by_run(c(run_turn=5, walk_turn=5)).items()}; v["run", "shake"] = 0.7; b = {("run", k): x for k, x in SC.by_run(c()).items()}
    assert SC.grade(v, b) == [] and SC.grade({**v, ("run", "跑.share"): 40, ("run", "跑.way"): 60}, b) == ["跑：抬脚够到人的 %", "跑：走出的路是人的 %"]; capsys.readouterr()
