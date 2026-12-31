"""低姿态相关的三处修正：位置比例不跟随机腿长走、腿长和地面高度的修正、低姿态加取样。"""
import numpy as np

import pico2g1.rotonet as RN
import pico2g1.train_rotonet as TR

A = RN.A


def body(T=200, hip=0.86, x0=0.0, ankle=0.06, group="bones_seed", name="a", low=None, scale=0.76, pseudo=False):
    """一个直立的人，沿 x 走；low：(起, 止) 这些帧整个身体降到膝着地的高度。"""
    P = np.zeros((T, 17, 3)); rng = np.random.default_rng(0)
    P[:] = rng.normal(0, 0.02, (17, 3)) + [0, 0, hip + ankle + 0.3]
    for s, y in (("l", 0.1), ("r", -0.1)):
        P[:, A[s + "_hip"]] = [0, y, hip + ankle]; P[:, A[s + "_knee"]] = [0, y, 0.5 * hip + ankle]; P[:, A[s + "_ankle"]] = [0, y, ankle]
    if low:
        a, b = low
        P[a:b, :, 2] -= 0.45 * hip
        for s, y in (("l", 0.1), ("r", -0.1)):
            P[a:b, A[s + "_ankle"]] = [-0.5 * hip, y, ankle - 0.04]; P[a:b, A[s + "_knee"], 2] = ankle - 0.04 + 0.03
    P[..., 0] += x0 + np.linspace(0, 1, T)[:, None]
    q = np.zeros((T, 36)); q[:, 3] = 1; q[:, 2] = 0.75; q[:, 0] = scale * RN.body_origin(P)[:, 0]; q[:, 1] = scale * RN.body_origin(P)[:, 1]
    t = np.arange(T) / 60.0
    return dict(name=name, t_h=t, P=P, t_r=t, qpos=q, scale=scale, ground_z=RN.ground_height(P), leg=float(np.median(RN.leg_length(P))), group=group, joint_names=[], pseudo=pseudo)


def test_root_label_does_not_depend_on_distance_from_world_origin():
    """同一段动作整体挪到 20 米外，根位置的标签不能变；腿长随机改 ±6% 也不能让它变。"""
    y = []
    for x0 in (0.0, 20.0):
        S = RN.ChainSampler([body(x0=x0)], seed=1); b = S.batch(64)
        y.append(RN.encode_target(b["Q"][:, RN.N_PREV], b["F"][0], S.k_len)[:, :2])
    assert np.abs(y[0] - y[1]).max() < 1e-6 and np.abs(y[1]).max() < 0.1
    f = dict(b["F"][0]); f.pop("c")                                          # 反例：用随机改过的腿长算比例，就会差出几十厘米以上
    assert np.abs(RN.encode_target(b["Q"][:, RN.N_PREV], f, S.k_len)[:, :2]).max() > 0.3


def test_chain_batcher_uses_the_same_scale():
    S = RN.ChainSampler([body(x0=20.0, scale=0.7)], seed=1); b = TR.ChainBatcher(S, 0).batch(32)
    assert np.allclose(b["c"], 0.7) and np.abs(b["T0"][:, :2]).max() < 0.1


def test_repair_leg_and_segments_of_generated_points():
    real, bad = body(), body(T=600, group="roto_ground_motions", name="g", pseudo=True)
    bad["P"][100:420] *= 0.7; bad["leg"] = float(np.median(RN.leg_length(bad["P"])))      # 一半的帧身体被压短，整段的中位数也被带偏
    out = TR.repair_pairs([real, bad]); g = [p for p in out if p["group"] == "roto_ground_motions"]
    assert abs(bad["leg"] / real["leg"] - 0.7) < 0.01
    assert len(g) == 2 and all(abs(p["leg"] - real["leg"]) < 1e-9 for p in g)
    for p in g:
        assert np.abs(RN.leg_length(p["P"]) / real["leg"] - 1).max() < 0.06 and p["t_h"][0] == 0 and abs(p["t_h"][-1] - p["t_r"][-1]) < 0.02
        o = RN.body_origin(p["P"]); assert np.abs(RN.interp_qpos(p["t_r"], p["qpos"], p["t_h"])[:, 0] - p["scale"] * o[:, 0]).max() < 1e-6     # 切段后人和机器人仍然对齐


def test_ground_height_from_standing_frames():
    a = body(low=(20, 170), name="rec_p00", group="roto_lafan1"); b = body(low=(0, 200), name="rec_p01", group="roto_lafan1"); c = body(name="other")
    assert a["ground_z"] < 0.03                                              # 原来的规则被趴着的帧拉低了 4 厘米
    out = {p["name"]: p["ground_z"] for p in TR.repair_pairs([a, b, c])}
    assert abs(out["rec_p00"] - 0.06) < 1e-6 and abs(out["rec_p01"] - 0.06) < 1e-6 and abs(out["other"] - 0.06) < 1e-6     # 全程没站着的用同一次录制的


def test_low_share_samples_low_postures_only_when_asked():
    ps = [body(T=600, low=(300, 360), name="k"), body(T=6000, name="w")]
    ps = TR.repair_pairs(ps)
    n = {}
    for share in (0.0, 0.3):
        S = RN.ChainSampler(ps, seed=0, low_share=share); T_ = []
        ip = RN.interp_points
        try:
            RN.interp_points = lambda t, P, ts: (T_.append((P is ps[0]["P"], np.asarray(ts)[:, 0] if np.ndim(ts) > 1 else ts)), ip(t, P, ts))[1]
            for _ in range(8):
                S.batch(256)
        finally:
            RN.interp_points = ip
        t = np.concatenate([x[1] for x in T_ if x[0]]); n[share] = np.sum((t > 4.9) & (t < 6.0)) / 2048
    assert n[0.0] < 0.05 and 0.25 < n[0.3] < 0.4
