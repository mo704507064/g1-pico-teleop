"""pico2g1/rotonet.py：特征、输出编码、时间取样和骨架扰动。"""
import numpy as np

from pico2g1 import rotonet as RN

A = RN.A


def _person(rng, B=5, K=8):
    """一个朝 +x 站着、略带姿态变化的人：左侧在 +y。返回 (B, K, 17, 3)。"""
    base = np.zeros((17, 3))
    put = lambda n, x, y, z: base.__setitem__(A[n], [x, y, z])
    put("pelvis", 0, 0, 0.95); put("l_hip", 0, 0.1, 0.87); put("r_hip", 0, -0.1, 0.87)
    put("l_knee", 0.03, 0.1, 0.48); put("r_knee", 0.03, -0.1, 0.48); put("l_ankle", 0, 0.1, 0.08); put("r_ankle", 0, -0.1, 0.08)
    put("l_toe", 0.13, 0.1, 0.02); put("r_toe", 0.13, -0.1, 0.02); put("neck", 0, 0, 1.45); put("head", 0.02, 0, 1.6)
    put("l_sho", 0, 0.19, 1.4); put("r_sho", 0, -0.19, 1.4); put("l_elb", 0, 0.22, 1.13); put("r_elb", 0, -0.22, 1.13)
    put("l_wri", 0.05, 0.22, 0.88); put("r_wri", 0.05, -0.22, 0.88)
    P = base[None, None] + rng.normal(0, 0.02, (B, K, 17, 3))
    P[:, :, A["pelvis"], 0] += np.linspace(-0.07, 0, K)[None]            # 向前走
    return P


def test_heading_convention_forward_is_where_the_toes_point():
    P = _person(np.random.default_rng(0), 1, 1)[0, 0]
    assert abs(RN.heading(P)) < 0.3
    c, s = np.cos(2.0), np.sin(2.0)
    Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    assert abs(RN.heading(P @ Rz.T) - RN.heading(P) - 2.0) < 1e-9


def test_features_ignore_where_the_person_stands_faces_and_how_big_they_are():
    rng = np.random.default_rng(1)
    P = _person(rng); t = RN.pico_times(rng, 5, 8); g = np.full(5, 0.08)
    X0, f0 = RN.build_features(P, t, g)
    assert X0.shape == (5, RN.feature_dim(8))
    c, s = np.cos(1.1), np.sin(1.1)
    Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    X1, f1 = RN.build_features(P @ Rz.T + np.array([3.0, -2.0, 0.0]), t, g)
    assert np.allclose(X0, X1, atol=1e-9) and np.allclose(f1["yaw"] - f0["yaw"], 1.1)
    X2, f2 = RN.build_features(P * 1.3, t, g * 1.3)                      # 整个人放大 1.3 倍
    assert np.allclose(X0, X2, atol=1e-9) and np.allclose(f2["leg"], 1.3 * f0["leg"])
    X3, _ = RN.build_features(P + np.array([0, 0, 0.5]), t, g + 0.5)     # 地面整体抬高
    assert np.allclose(X0, X3, atol=1e-9)


def test_ankle_height_and_position_are_in_the_features():
    rng = np.random.default_rng(2)
    P = _person(rng, 1); t = RN.pico_times(rng, 1, 8); g = np.array([0.08])
    leg = RN.leg_length(P[:, -1])                                        # 腿长是标定出来的常数，不随这一帧变
    X0, f = RN.build_features(P, t, g, leg)
    P2 = P.copy(); P2[:, -1, A["l_ankle"], 2] += 0.10                    # 最新一帧左脚踝抬高 10 cm
    d = (RN.build_features(P2, t, g, leg)[0] - X0).reshape(8, RN.F_FRAME)
    assert np.abs(d[:-1]).max() == 0 and np.abs(d[-1]).max() > 0.05
    k = len(RN.SEGS) * 3 + 12 + 1                                        # 左脚踝离地高度那一项
    assert abs(d[-1, k] - 0.10 / f["leg"][0]) < 1e-9


def test_output_encoding_round_trip_and_scaling_by_leg_length():
    rng = np.random.default_rng(3)
    P = _person(rng); t = RN.pico_times(rng, 5, 8)
    _, f = RN.build_features(P + np.array([1.0, 2.0, 0.0]), t, np.full(5, 0.08))
    q = np.concatenate([rng.normal(0, 1, (5, 2)), rng.uniform(0.6, 0.8, (5, 1)), rng.normal(0, 1, (5, 4)), rng.uniform(-1, 1, (5, 29))], 1)
    q[:, 3:7] /= np.linalg.norm(q[:, 3:7], axis=1, keepdims=True)
    q[:, 3:7] *= np.sign(q[:, 3:4])
    y = RN.encode_target(q, f, 0.65)
    assert y.shape == (5, RN.N_OUT)
    assert np.allclose(RN.decode_output(y, f, 0.65), q, atol=1e-9)
    # 输出里的水平偏移为 0 时，机器人的根在 (等效腿长 / 人的腿长) × 骨盆水平位置
    y[:, :2] = 0
    assert np.allclose(RN.decode_output(y, f, 0.65)[:, :2], (0.65 / f["leg"])[:, None] * f["origin"], atol=1e-12)


def test_time_rule_and_interpolation():
    assert abs(RN.human_time_step(0.7612) - 0.03821) < 1e-5              # roto 的一帧 = 真人的 38.21 ms
    rng = np.random.default_rng(4)
    rel = RN.pico_times(rng, 4000, 9)
    assert np.all(rel[:, -1] == 0) and np.all(np.diff(rel, axis=1) > 0.0039)
    gaps = np.diff(rel, axis=1)
    assert 0.0118 < gaps.mean() < 0.0126 and (gaps > 0.018).mean() > 0.05      # 约 89 Hz，带丢包
    t_r = np.arange(6) * 0.0382
    q = np.zeros((6, 36)); q[:, 3] = 1; q[:, 0] = np.arange(6); q[:, 10] = np.arange(6) * 0.1
    out = RN.interp_qpos(t_r, q, np.array([0.0, 0.0191, 0.0382 * 2.25]))
    assert np.allclose(out[:, 0], [0, 0.5, 2.25]) and np.allclose(out[:, 10], [0, 0.05, 0.225]) and np.allclose(np.linalg.norm(out[:, 3:7], axis=1), 1)
    P = np.arange(4)[:, None, None] * np.ones((4, 17, 3))
    assert np.allclose(RN.interp_points(np.arange(4) / 120, P, np.array([1.5 / 120]))[0], 1.5)


def test_skeleton_augmentation_keeps_measured_points_and_narrows_the_hips():
    rng = np.random.default_rng(5)
    P = _person(rng, 6)
    Q = RN.augment_skeleton(P, np.random.default_rng(6), hip_w=(0.5, 0.5), noise=(0, 0))
    for n in ("pelvis", "l_ankle", "r_ankle", "l_toe", "r_toe", "l_sho", "r_sho", "neck", "head"):
        assert np.array_equal(Q[:, :, A[n]], P[:, :, A[n]]), n
    w0 = np.linalg.norm(P[:, :, A["l_hip"]] - P[:, :, A["r_hip"]], axis=-1); w1 = np.linalg.norm(Q[:, :, A["l_hip"]] - Q[:, :, A["r_hip"]], axis=-1)
    assert np.allclose(w1, 0.5 * w0)
    f0 = np.linalg.norm(P[:, :, A["l_wri"]] - P[:, :, A["l_elb"]], axis=-1); f1 = np.linalg.norm(Q[:, :, A["l_wri"]] - Q[:, :, A["l_elb"]], axis=-1)
    assert np.all(f1 / f0 > 0.89) and np.all(f1 / f0 < 1.56) and np.allclose((f1 / f0).std(axis=1), 0)   # 同一组里各帧用相同的比例


def test_sampler_gives_labels_at_the_time_of_the_newest_sample():
    t_h = np.arange(600) / 120.0
    P = _person(np.random.default_rng(7), 1, 1)[0, 0][None] + np.zeros((600, 1, 1))
    P[:, :, 0] += (0.5 * t_h)[:, None]                                    # 以 0.5 m/s 向前
    s = 0.7612; dt = RN.human_time_step(s)
    t_r = np.arange(int(t_h[-1] / dt)) * dt
    pel0 = RN.body_origin(P[0])[:2]                                       # 默认的特征版本以左右髋的中点为身体参考点
    q = np.zeros((len(t_r), 36)); q[:, 3] = 1; q[:, 0] = s * (pel0[0] + 0.5 * t_r); q[:, 1] = s * pel0[1]; q[:, 2] = 0.75; q[:, 7] = np.sin(3 * t_r)
    pair = dict(t_h=t_h, P=P.astype(np.float32), t_r=t_r, qpos=q, scale=s, ground_z=0.08, leg=float(np.median(RN.leg_length(P))), joint_names=[])
    S = RN.PairSampler([pair], K=8, seed=0, augment=False)
    b = S.batch(64)
    assert b["Xa"].shape == (64, RN.feature_dim(8)) and np.all(b["dt"] > 0.0039)
    # 机器人的根 = s × 人的骨盆，所以编码后的水平偏移应为 0；关节角是标签时刻的值
    assert np.abs(b["ya"][:, :2]).max() < 2e-3 and np.abs(b["yb"][:, :2]).max() < 2e-3
    t_b = (b["qb"][:, 0] / s - pel0[0]) / 0.5
    assert np.abs(b["qb"][:, 7] - np.sin(3 * t_b)).max() < 3e-3 and np.allclose(b["qb"][:, 0] - b["qa"][:, 0], s * 0.5 * b["dt"], atol=1e-9)


def test_feature_versions_and_ankle_velocity():
    rng = np.random.default_rng(8)
    P = _person(rng, 3); t = RN.pico_times(rng, 3, 8); g = np.full(3, 0.08); leg = RN.leg_length(P[:, -1])
    X1, f1 = RN.build_features(P, t, g, leg, "v1"); X2, f2 = RN.build_features(P, t, g, leg, "v2")
    assert X1.shape == (3, RN.feature_dim(8, "v1")) and X2.shape == (3, RN.feature_dim(8, "v2")) and RN.F_DIMS["v2"] == RN.F_DIMS["v1"] + 6
    assert np.allclose(f1["origin"], P[:, -1, A["pelvis"], :2]) and np.allclose(f2["origin"], 0.5 * (P[:, -1, A["l_hip"], :2] + P[:, -1, A["r_hip"], :2]))
    # 骨盆点挪动不影响 v2 的特征（它不用骨盆点）；左脚踝匀速上升 0.5 m/s，速度特征就是 0.5 / 腿长
    Q = P.copy(); Q[:, :, A["pelvis"]] += [0.05, 0.0, 0.03]
    assert np.allclose(RN.build_features(Q, t, g, leg, "v2")[0], X2) and not np.allclose(RN.build_features(Q, t, g, leg, "v1")[0], X1)
    Q = P.copy(); Q[:, :, A["l_ankle"]] = Q[:, :1, A["l_ankle"]] + (t - t[:, :1])[..., None] * np.array([0.0, 0.0, 0.5])
    v = RN.build_features(Q, t, g, leg, "v2")[0].reshape(3, 8, -1)[:, :, RN.F_BASE:RN.F_BASE + 3]
    assert np.allclose(v[..., 2], (0.5 / leg)[:, None], atol=1e-9) and np.abs(v[..., :2]).max() < 1e-9


# ---------------------------------------------------------------- 按控制拍工作的版本：到达波动、输入选取、只估一次

def test_policy_window_sits_75_ms_behind_the_tick_and_the_new_frame_15_ms():
    off = RN.window_offsets()
    assert np.allclose(off * 1000, [-235, -155, -115, -75, -55, -35, -15])
    assert abs(RN.COMMIT_S - 0.015) < 1e-12
    # 每拍新定的一帧（拍点 − 15 ms）往前数整数拍，正好覆盖窗口的 7 帧
    assert np.allclose(off, -RN.COMMIT_S + (np.asarray(RN.POLICY_STEPS) - max(RN.POLICY_STEPS)) * RN.STEP_S)


def test_simulated_arrivals_keep_order_and_never_show_a_sample_before_it_is_taken():
    rng = np.random.default_rng(0)
    age, arr, lost, clock = RN.sim_arrivals_raw(rng, 4000)
    assert np.all(age > 0) and np.all(np.diff(age, axis=1) > 0)          # 从新到旧
    assert np.all(arr >= -age - 1e-12)                                   # 不会比采样时刻更早到
    assert np.all(np.diff(arr, axis=1) <= 1e-12)                         # 后采的不会先到
    seen = (arr <= 0) & ~lost
    newest = np.where(seen, age, np.inf).min(1)
    assert 0.006 < np.median(newest) < 0.014                             # 多数拍点上，最新样本只有几毫秒到十几毫秒旧
    assert 0.05 < np.mean(newest > 0.015) < 0.5                          # 有相当一部分拍点，最新样本比 15 ms 更旧（要外推）
    assert abs(clock.std() - 0.0015) < 0.0003


def test_inputs_are_taken_only_from_samples_that_have_arrived():
    rng = np.random.default_rng(1)
    age, seen, _ = RN.sim_arrivals(rng, 2000)
    idx = RN.pick_inputs(age, seen)
    assert idx.shape == (2000, RN.N_DENSE + len(RN.SPARSE_AGES))
    assert np.take_along_axis(seen, idx, 1).all()
    a = np.take_along_axis(age, idx, 1)
    assert np.all(np.diff(a[:, -RN.N_DENSE:], axis=1) < 0)               # 密集部分从旧到新
    assert np.all(a[:, -1] == np.where(seen, age, np.inf).min(1))        # 最后一个是已到达里最新的
    assert np.median(np.abs(a[:, 0] - RN.SPARSE_AGES[-1])) < 0.008       # 最旧的一个在约 315 ms 前


def _toy_pair(seconds=6.0):
    """人体 17 点匀速向前走；机器人 qpos 的根位置 = 0.76 × 人的骨盆位置，关节角是时间的线性函数。"""
    t_h = np.arange(0, seconds, 1 / 60.0)
    P = _person(np.random.default_rng(0), 1, 1)[0, 0][None].repeat(len(t_h), 0)
    P[:, :, 0] += 0.8 * t_h[:, None]
    t_r = np.arange(0, seconds, 0.03825)
    q = np.zeros((len(t_r), 36)); q[:, 0] = 0.76 * 0.8 * t_r; q[:, 2] = 0.75; q[:, 3] = 1.0; q[:, 7] = 0.5 * t_r
    return dict(t_h=t_h, P=P, t_r=t_r, qpos=q, scale=0.76, ground_z=0.08, leg=0.8)


def test_stream_sampler_labels_two_ticks_20_ms_apart_at_15_ms_before_each_tick():
    S = RN.StreamSampler([_toy_pair()], seed=0, augment=False)
    b = S.batch(64)
    assert b["Xa"].shape == b["Xb"].shape == (64, S.K * RN.F_DIMS["v2"]) and b["ya"].shape == (64, RN.N_OUT)
    # 关节角是时间的线性函数（斜率 0.5）：两拍的标签相差正好 20 ms
    assert np.allclose(b["Q"][:, 1, 7] - b["Q"][:, 0, 7], 0.5 * RN.STEP_S, atol=1e-9)
    # 第一拍看不到第二拍才到的样本：它的最新样本不会更新
    assert np.all(b["newest_a"] + RN.STEP_S >= b["newest_b"] - 1e-12)
    # 解码回去就是标签
    qa = RN.decode_output(b["ya"], b["fa"], S.k_len)
    assert np.allclose(qa[:, :3], b["Q"][:, 0, :3], atol=1e-9) and np.allclose(qa[:, 7:], b["Q"][:, 0, 7:], atol=1e-9)


def test_window_sampler_labels_the_seven_policy_frames():
    S = RN.WindowSampler([_toy_pair()], seed=0, augment=False)
    b = S.batch(32)
    assert b["Y"].shape == (32, 7, RN.N_OUT)
    d = b["Q"][:, :, 7] - b["Q"][:, 3:4, 7]                              # 相对“当前帧”
    assert np.allclose(d, 0.5 * (np.asarray(RN.POLICY_STEPS) * RN.STEP_S)[None], atol=1e-9)


def test_chain_sampler_gives_three_ticks_and_the_two_frames_before_the_first():
    S = RN.ChainSampler([_toy_pair(8.0)], n_ticks=3, seed=0, augment=False)
    b = S.batch(48)
    assert len(b["X"]) == len(b["F"]) == 3 and b["Q"].shape == (48, 5, 36)
    assert np.allclose(np.diff(b["Q"][:, :, 7], axis=1), 0.5 * RN.STEP_S, atol=1e-9)        # 五帧各隔 20 ms，从旧到新
    # 前帧特征：本拍朝向系里的前两帧 + 标志；没有前帧的行全为 0
    has = np.arange(48) % 2 == 0
    pf = RN.prev_features([b["Q"][:, 1], b["Q"][:, 0]], b["F"][0], S.k_len, has)
    assert pf.shape == (48, RN.N_PREV * RN.N_OUT + 1) and np.all(pf[~has] == 0) and np.all(pf[has, -1] == 1)
    back = RN.decode_output(pf[has, :RN.N_OUT], {k: v[has] for k, v in b["F"][0].items()}, S.k_len)
    assert np.allclose(back[:, 7:], b["Q"][has, 1, 7:], atol=1e-9) and np.allclose(back[:, :3], b["Q"][has, 1, :3], atol=1e-9)


def test_mirrored_clips_stay_on_the_same_side_of_the_split():
    from pico2g1.train_rotonet import split_by_motion
    names = [f"walk_{i:03d}" for i in range(400)]
    pairs = [dict(name=n) for n in names] + [dict(name=n + "_M") for n in names]
    tr, va = split_by_motion(pairs, 0.1, seed=0)
    base = lambda ps: {p["name"][:-2] if p["name"].endswith("_M") else p["name"] for p in ps}
    assert not (base(tr) & base(va)) and len(tr) + len(va) == 800
    assert 40 <= len(va) <= 130 and len(va) % 2 == 0


def test_dataset_sampling_weights_follow_the_mix():
    from pico2g1.train_rotonet import parse_mix, set_group_weights
    mk = lambda g, T: dict(group=g, t_h=np.array([0.0, T]), t_r=np.array([0.0, T]))
    pairs = [mk("bones_seed", 100.0), mk("bones_seed", 300.0), mk("lafan", 10.0), mk("lafan", 30.0)]
    set_group_weights(pairs, parse_mix("bones_seed=0.4, lafan=0.6"), printer=lambda s: None)
    w = np.array([p["w"] * p["t_h"][-1] for p in pairs]); w /= w.sum()
    assert np.allclose(w, [0.1, 0.3, 0.15, 0.45])                        # 数据集之间按给的权重，数据集内部按时长
    set_group_weights(pairs, {}, printer=lambda s: None)
    assert all(p["w"] == 1.0 for p in pairs)
    try:                                                                  # 数据里有、权重里没给：报错
        set_group_weights(pairs, parse_mix("bones_seed=1"), printer=lambda s: None); assert False
    except SystemExit:
        pass
    notes = []                                                            # 权重里有、数据里没有：只提醒，按剩下的归一化
    set_group_weights(pairs, parse_mix("bones_seed=0.4,lafan=0.4,ground-motions=0.2"), printer=notes.append)
    w = np.array([p["w"] * p["t_h"][-1] for p in pairs]); w /= w.sum()
    assert np.allclose(w, [0.125, 0.375, 0.125, 0.375]) and any("ground-motions" in n for n in notes)


def test_frame_change_on_the_gpu_path_equals_decode_then_encode():
    import torch
    from pico2g1.train_rotonet import reframe
    rng = np.random.default_rng(0); B = 64
    fi = dict(origin=rng.normal(0, 1, (B, 2)), yaw=rng.uniform(-3, 3, B), leg=rng.uniform(0.7, 0.9, B))
    fj = dict(origin=fi["origin"] + rng.normal(0, 0.05, (B, 2)), yaw=fi["yaw"] + rng.normal(0, 0.2, B), leg=fi["leg"])
    y = rng.normal(0, 1, (B, RN.N_OUT)); k = 0.62
    ref = RN.encode_target(RN.decode_output(y, fi, k), fj, k)
    T = lambda a: torch.as_tensor(a, dtype=torch.float64)
    out = reframe(T(y), T(fi["origin"]), T(fi["yaw"]), T(fj["origin"]), T(fj["yaw"]), T(k / fi["leg"])).numpy()
    assert np.allclose(out, ref, atol=1e-12)


def test_training_batches_carry_labels_and_previous_frames_in_the_right_frames():
    from pico2g1.train_rotonet import ChainBatcher
    Bt = ChainBatcher(RN.ChainSampler([_toy_pair(8.0)], n_ticks=3, seed=0, augment=False), 0, p_no_prev=0.5)
    b = Bt.batch(40)
    F = RN.F_DIMS["v2"] * Bt.K
    assert b["X0"].shape == (40, F) and b["T2"].shape == (40, RN.N_OUT) and b["prev_a"].shape == (40, RN.N_PREV * RN.N_OUT + 1)
    assert b["origin"].shape == (3, 40, 2) and b["yaw"].shape == (3, 40) and b["c"].shape == (40,) and all(v.dtype == np.float32 for v in b.values())
    has = b["has"] > 0.5
    assert 5 < has.sum() < 35 and np.all(b["prev_a"][~has] == 0) and np.all(b["prev_a"][has, -1] == 1)
    # 标签里的关节角：三拍各隔 20 ms（玩具数据里关节角是时间的线性函数，斜率 0.5）
    assert np.allclose(b["T1"][:, 9] - b["T0"][:, 9], 0.5 * RN.STEP_S, atol=1e-5) and np.allclose(b["T2"][:, 9] - b["T1"][:, 9], 0.5 * RN.STEP_S, atol=1e-5)
    # 第一拍的前帧（带扰动）比第一拍的标签早一拍左右：关节角差在扰动范围内
    assert np.abs(b["prev_a"][has, 9] - (b["T0"][has, 9] - 0.5 * RN.STEP_S)).max() < 0.15


def test_planted_foot_fixes_the_root_and_a_moving_or_lifted_foot_does_not():
    import mujoco
    from pico2g1.train_rotonet import make_anchor
    xml = """<mujoco><worldbody><body name="pelvis" pos="0 0 0.8"><freejoint/><geom size="0.05"/>
      <body name="left_ankle_roll_link" pos="0 0.1 -0.75"><geom size="0.02"/></body>
      <body name="right_ankle_roll_link" pos="0 -0.1 -0.75"><geom size="0.02"/></body></body></worldbody></mujoco>"""
    m = mujoco.MjModel.from_xml_string(xml)
    anchor = make_anchor(m, z_stand=0.05, k=0.05)
    q0 = np.array([0, 0, 0.8, 1, 0, 0, 0.0])
    q1 = q0.copy(); q1[:2] += [0.0003, -0.0002]                         # 两脚都低，根只挪了零点几毫米（脚速约 1.8 cm/s）：应被拉回 95% 左右
    out = anchor(q0, q1)
    assert np.allclose(out[:2], q0[:2] + 0.05 * (q1[:2] - q0[:2]), atol=3e-5) and np.allclose(out[2:], q1[2:])
    q2 = q0.copy(); q2[0] += 0.004                                      # 脚在以 20 cm/s 移动：不是支撑，不动它
    assert np.allclose(anchor(q0, q2), q2, atol=1e-6)
    q3 = q1.copy(); q3[2] += 0.2                                        # 两脚离地 20 cm：不动它
    assert np.allclose(anchor(q0, q3), q3, atol=1e-6)


def test_per_sample_encoder_network_has_the_same_interface_and_shares_the_encoder():
    import torch
    from pico2g1.model import Pico2G1Seq, make_net
    K, F, extra = 12, RN.F_DIMS["v2"], RN.N_PREV * RN.N_OUT + 1
    net = make_net(K * F + extra, RN.N_OUT, 64, 2, dict(kind="seq", K=K, F=F, e=32, c=8, n_t=1))
    assert isinstance(net, Pico2G1Seq) and net(torch.randn(5, K * F + extra)).shape == (5, RN.N_OUT)
    n_enc = sum(p.numel() for p in net.enc.parameters())
    assert n_enc == F * 32 + 32 + 32 * 8 + 8                              # 编码器只有一份，不随样本数增加
    assert net.inp.in_features == K * 8 + extra
    assert type(make_net(10, 3, 16, 1)).__name__ == "Pico2G1"


def test_previous_frame_noise_scales_and_listed_joints_are_zeroed_in_labels():
    from pico2g1.train_rotonet import ChainBatcher, _noisy_prev
    rng = np.random.default_rng(0)
    Q = np.zeros((4000, 2, 36)); Q[:, :, 3] = 1.0
    a = _noisy_prev(Q, np.random.default_rng(1), mult=np.ones(4000)); b = _noisy_prev(Q, np.random.default_rng(1), mult=np.full(4000, 10.0))
    assert 0.015 < a[:, 0, 7:].std() < 0.026 and 9.0 < b[:, 0, 7:].std() / a[:, 0, 7:].std() < 11.0
    S = RN.ChainSampler([_toy_pair(8.0)], n_ticks=3, seed=0, augment=False, zero_joints=[0, 5])
    batch = ChainBatcher(S, 0, p_no_prev=0.0, prev_noise=(1.0, 15.0)).batch(64)
    assert np.all(batch["T0"][:, 9] == 0) and np.all(batch["T2"][:, 9 + 5] == 0)       # 第 0、5 个关节在标签里是 0（玩具数据里第 0 个关节本来随时间变化）
    assert np.abs(batch["prev_a"][:, 9]).max() < 0.8                                    # 前帧里这个关节只剩扰动


def test_level_wise_forward_kinematics_equals_the_body_by_body_version():
    import mujoco, torch
    from pico2g1.robot_fk import TorchFK, rot6d_to_mat
    xml = """<mujoco><compiler angle="radian"/><worldbody><body name="pelvis" pos="0 0 1"><freejoint/><geom size="0.05"/>
      <body name="a1" pos="0 0.1 -0.1" quat="0.9239 0 0.3827 0"><joint name="ja1" axis="0 1 0"/><geom size="0.02"/>
        <body name="a2" pos="0 0 -0.4"><joint name="ja2" axis="1 0 0"/><geom size="0.02"/>
          <body name="a3" pos="0.1 0 -0.4" quat="0.9659 0.2588 0 0"><geom size="0.02"/></body></body></body>
      <body name="b1" pos="0 -0.1 0.2"><joint name="jb1" axis="0 0 1"/><geom size="0.02"/>
        <body name="b2" pos="0.3 0 0"><joint name="jb2" axis="0 1 0"/><geom size="0.02"/></body></body></body></worldbody></mujoco>"""
    m = mujoco.MjModel.from_xml_string(xml); fk = TorchFK(m)
    y = torch.randn(40, 9 + 4, requires_grad=True)
    a = fk(y[:, :3], rot6d_to_mat(y[:, 3:9]), y[:, 9:], return_rot=True)
    b = fk.forward_slow(y[:, :3], rot6d_to_mat(y[:, 3:9]), y[:, 9:], return_rot=True)
    assert torch.allclose(a[0], b[0], atol=1e-6) and torch.allclose(a[1], b[1], atol=1e-6)
    ga = torch.autograd.grad(a[0].pow(2).sum() + a[1].sum(), y)[0]; gb = torch.autograd.grad(b[0].pow(2).sum() + b[1].sum(), y)[0]
    assert torch.allclose(ga, gb, atol=1e-4)
    # 和 MuJoCo 的正运动学一致
    d = mujoco.MjData(m); q = np.zeros(m.nq); q[:3] = [0.3, -0.2, 0.9]; q[3:7] = [0.8, 0.2, -0.3, 0.4690]; q[7:] = [0.5, -0.7, 1.1, 0.3]
    q[3:7] /= np.linalg.norm(q[3:7]); d.qpos[:] = q; mujoco.mj_kinematics(m, d)
    f32 = lambda v: torch.tensor(np.asarray(v), dtype=torch.float32)
    out = fk(f32(q[None, :3]), f32(RN.quat_to_mat(q[None, 3:7])), f32(q[None, 7:])).numpy()[0]
    assert np.allclose(out, d.xpos[1:], atol=1e-5)


def test_each_dataset_gets_its_own_standing_foot_height():
    import mujoco
    from pico2g1.train_rotonet import group_stance_heights
    xml = """<mujoco><worldbody><body name="pelvis" pos="0 0 0.8"><freejoint/><geom size="0.05"/>
      <body name="left_ankle_roll_link" pos="0 0.1 -0.76"><geom size="0.02"/></body>
      <body name="right_ankle_roll_link" pos="0 -0.1 -0.76"><geom size="0.02"/></body></body></worldbody></mujoco>"""
    m = mujoco.MjModel.from_xml_string(xml)
    def clip(group, root_z):
        q = np.zeros((30, 7)); q[:, 2] = root_z; q[:, 3] = 1.0
        return dict(group=group, qpos=q)
    pairs = [clip("100style", 0.764) for _ in range(50)] + [clip("bones_seed", 0.797) for _ in range(50)]      # 两个数据集的地面差 3.3 cm
    z = group_stance_heights(pairs, m)
    assert abs(z - 0.037) < 1e-6                                                                              # 返回的是 BONES-SEED 的
    assert abs(pairs[0]["z_stand"] - 0.004) < 1e-6 and abs(pairs[-1]["z_stand"] - 0.037) < 1e-6


def _rolling_person(seconds=6.0, fps=60.0):
    """站 1.5 秒 → 身体绕前后轴侧倒 180°（髋连线经过竖直，逐帧朝向在那一下翻 180°）→ 保持。返回 (t, P)。"""
    t = np.arange(0, seconds, 1 / fps); base = _person(np.random.default_rng(0), 1, 1)[0, 0]
    ang = np.pi * np.clip((t - 1.5) / 1.5, 0, 1)                           # 绕 x 轴（朝向 +x）转过的角度
    c, s = np.cos(ang), np.sin(ang); piv = np.array([0, 0, 0.87])
    v = np.repeat(base[None] - piv, len(t), 0)
    P = np.stack([v[..., 0], c[:, None] * v[..., 1] - s[:, None] * v[..., 2], s[:, None] * v[..., 1] + c[:, None] * v[..., 2]], -1) + piv
    return t, P


def test_continuous_heading_equals_the_per_frame_one_while_the_hip_line_is_level():
    t = np.arange(0, 4, 1 / 60.0); P = _person(np.random.default_rng(0), 1, 1)[0, 0][None].repeat(len(t), 0)
    yaw = 2.0 * np.sin(1.3 * t) + 3.0 * t                                    # 一边走一边转身，转过不止一圈
    c, s = np.cos(yaw), np.sin(yaw); Q = P.copy(); Q[..., 0] = c[:, None] * P[..., 0] - s[:, None] * P[..., 1]; Q[..., 1] = s[:, None] * P[..., 0] + c[:, None] * P[..., 1]
    psi, w = RN.stable_heading(Q, t)
    assert np.all(w == 1.0) and np.array_equal(psi, np.unwrap(RN.heading(Q))) and np.allclose(psi - psi[0], yaw - yaw[0], atol=1e-9)


def test_continuous_heading_holds_through_a_sideways_roll_and_then_turns_back_slowly():
    t, P = _rolling_person(); raw = np.unwrap(RN.heading(P)); psi, w = RN.stable_heading(P, t)
    assert abs(raw[-1] - raw[0]) > 2.5 and np.abs(np.diff(raw)).max() > 0.2 and w.min() == 0.0   # 逐帧朝向在髋连线过竖直的那几帧里翻了近 180°（每秒 700° 以上）
    step = np.abs(np.diff(psi)); dt = np.diff(t)
    assert step.max() <= 1.5 * RN.HEADING_RECOVER * dt.max() and step.max() < 0.4 * np.abs(np.diff(raw)).max()   # 每步约等于“追回”的限速（外加半可信时跟着走的一点），远小于逐帧朝向的那一下
    assert np.all(step[(t[1:] > 1.5) & (w[1:] == 0)] == 0)                     # 完全不可信的时候一动不动
    gap = np.abs((psi - raw + np.pi) % (2 * np.pi) - np.pi)
    assert gap[t < 1.5].max() < 1e-12 and gap[-1] < 1e-9 and gap.max() > 2.0   # 之前相同；中途差了一百多度；最后转回去了
    # 样本疏密不同，结果基本一样：30 帧/秒 对 60 帧/秒
    psi30, _ = RN.stable_heading(P[::2], t[::2])
    assert np.abs(psi30 - psi[::2]).max() < np.radians(6.0)


def test_world_pose_does_not_depend_on_which_way_the_frame_is_turned():
    """坐标系的朝向给多少都行：按它编码再按它解码，得到的世界系姿态不变；人体特征只是整体转了一个角度。"""
    rng = np.random.default_rng(0); P = _person(rng, 6, 8); tt = np.linspace(-0.2, 0, 8)[None].repeat(6, 0)
    q = np.zeros((6, 36)); q[:, :3] = rng.normal(0, 0.3, (6, 3)) + [0, 0, 0.75]; qq = rng.normal(0, 1, (6, 4)); q[:, 3:7] = qq / np.linalg.norm(qq, axis=1, keepdims=True); q[:, 7:] = rng.uniform(-1, 1, (6, 29))
    X0, f0 = RN.build_features(P, tt, np.zeros(6), np.full(6, 0.8)); yaw = f0["yaw"] + rng.uniform(-3, 3, 6)
    X1, f1 = RN.build_features(P, tt, np.zeros(6), np.full(6, 0.8), yaw=yaw)
    assert np.allclose(f1["yaw"], yaw) and not np.allclose(X0, X1)
    for f in (f0, f1):
        back = RN.decode_output(RN.encode_target(q, f, 0.6), f, 0.6)
        assert np.allclose(back[:, :3], q[:, :3], atol=1e-9) and np.allclose(back[:, 7:], q[:, 7:], atol=1e-9)
        assert np.allclose(np.abs((back[:, 3:7] * q[:, 3:7]).sum(1)), 1.0, atol=1e-9)


def test_chain_sampler_with_the_continuous_heading():
    import pico2g1.train_rotonet as TR
    t, P = _rolling_person(8.0); t_r = np.arange(0, 8.0, 0.03825); q = np.zeros((len(t_r), 36)); q[:, 2] = 0.75; q[:, 3] = 1.0
    pair = dict(t_h=t, P=P, t_r=t_r, qpos=q, scale=0.76, ground_z=0.08, leg=0.8, name="roll")
    walk = dict(_toy_pair(8.0), name="walk")
    assert TR.add_stable_heading([pair, walk]) == (1, 1)
    S = RN.ChainSampler([walk], n_ticks=3, seed=0, augment=False, heading="stable"); S0 = RN.ChainSampler([walk], n_ticks=3, seed=0, augment=False)
    b, b0 = S.batch(32), S0.batch(32)
    assert all(np.allclose(x, y, atol=1e-9) for x, y in zip(b["X"], b0["X"]))          # 髋连线一直水平的片段：和原来的取样完全一样
    S = RN.ChainSampler([pair], n_ticks=3, seed=1, augment=False, heading="stable"); b = S.batch(400)
    yaw = np.stack([f["yaw"] for f in b["F"]])                                         # (3, B)：三拍的坐标系朝向
    assert np.abs(np.diff(yaw, axis=0)).max() <= RN.HEADING_RECOVER * (RN.STEP_S + 0.06) + 1e-6      # 相邻两拍之间不会突然转（两拍的最新样本最多隔 80 ms）
    S = RN.ChainSampler([pair], n_ticks=3, seed=1, augment=True, heading="stable"); b = S.batch(400)
    yaw_a = np.stack([f["yaw"] for f in b["F"]])
    assert np.abs(np.diff(yaw_a, axis=0)).max() <= RN.HEADING_RECOVER * (RN.STEP_S + 0.06) + 1e-6   # 加的随机转角三拍共用，拍与拍之间仍然连续


def test_foot_calibration_makes_the_shanks_equal_and_the_standing_feet_flat():
    """PICO 的人体模型：右小腿短几毫米、脚尖比训练骨架的平放姿态更朝下。站立标定后两条小腿一样长、站立时脚的方向等于训练骨架的平放方向；修正跟着脚一起动。"""
    rng = np.random.default_rng(0); base = _person(rng, 1, 1)[0, 0]
    for n in list(A):                                                        # 先做成左右完全对称的人
        if n.startswith("l_"):
            base[A["r_" + n[2:]]] = base[A[n]] * [1, -1, 1]
        elif not n.startswith("r_"):
            base[A[n], 1] = 0.0
    base[A["r_ankle"], 2] += 0.008                                           # 右踝偏高 8 mm（右小腿短）
    base[A["l_toe"]] = base[A["l_ankle"]] + [0.12, 0.0, -0.056]              # 左脚尖朝下 25°
    base[A["r_toe"]] = base[A["r_ankle"]] + [0.12, 0.0, -0.066]              # 右脚尖朝下 28.8°
    stand = base[None] + rng.normal(0, 0.0003, (200, 17, 3))
    cal = RN.calibrate_feet(stand)
    assert 0.006 < cal["shank"][0] - cal["shank"][1] < 0.009 and cal["pitch"][0] > 0.03 and cal["pitch"][1] > cal["pitch"][0]
    Q = RN.apply_foot_calibration(stand, cal); l, r = RN.leg_asymmetry(Q)
    assert abs(l - r) < 1e-4
    down = lambda P, s: float(np.median(np.arcsin(-(P[:, A[s + "_toe"], 2] - P[:, A[s + "_ankle"], 2]) / np.linalg.norm(P[:, A[s + "_toe"]] - P[:, A[s + "_ankle"]], axis=1))))
    assert abs(down(Q, "l") - RN.FLAT_FOOT_DOWN) < 2e-3 and abs(down(Q, "r") - RN.FLAT_FOOT_DOWN) < 2e-3
    assert abs(np.median(Q[:, A["l_ankle"], 2] - Q[:, A["r_ankle"], 2])) < 0.0045   # 两只踝的高度差从 8 mm 降到一半以内（脚尖点不动，剩下的由脚的方向修正）
    # 整个人转个方向、再把腿抬起来：修正量不变（它是相对小腿和脚定义的），脚的长度不变，没有动过的点一个都不变
    th = 1.1; Rz = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])
    turned = stand @ Rz.T; Q2 = RN.apply_foot_calibration(turned, cal)
    assert np.allclose(Q2, Q @ Rz.T, atol=1e-9)
    keep = [i for n, i in A.items() if n not in ("l_ankle", "r_ankle", "l_toe", "r_toe")]
    assert np.array_equal(Q[:, keep], stand[:, keep])
    foot = lambda P, s: np.linalg.norm(P[:, A[s + "_toe"]] - P[:, A[s + "_ankle"]], axis=1)
    assert np.allclose(foot(Q2, "l"), foot(Q, "l"))


def test_mirrored_samples_are_the_mirror_image_of_the_plain_ones():
    """镜像的样本 = 原样本整体左右对调：人体点、机器人姿态、坐标系的朝向和原点都对得上；模型核对通过才允许用。"""
    import mujoco, tempfile, os
    import pico2g1.train_rotonet as TR
    arm = lambda s, y: f'<body name="{s}_hip_roll_link" pos="0 {y} -0.1"><joint name="{s}_hip_roll_joint" axis="1 0 0" range="-1 1"/><geom size="0.02"/>' \
                       f'<body name="{s}_hip_yaw_link" pos="0 {y / 2} -0.1"><joint name="{s}_hip_yaw_joint" axis="0 0 1" range="-1 1"/><geom size="0.02"/>' \
                       f'<body name="{s}_knee_link" pos="0.05 0 -0.3"><joint name="{s}_knee_joint" axis="0 1 0" range="0 2"/><geom size="0.02"/></body></body></body>'
    xml = '<mujoco><worldbody><body name="pelvis" pos="0 0 1"><freejoint/><geom size="0.05"/>%s%s<body name="torso_link" pos="0 0 0.2"><joint name="waist_yaw_joint" axis="0 0 1" range="-1 1"/><geom size="0.03"/></body></body></worldbody></mujoco>' % (arm("left", 0.1), arm("right", -0.1))
    f = os.path.join(tempfile.mkdtemp(), "m.xml"); open(f, "w").write(xml)
    spec = TR.mirror_spec(f); assert spec["error"] < 1e-9 and list(spec["sign"]) == [-1, -1, 1, -1, -1, 1, -1] and list(spec["perm"]) == [3, 4, 5, 0, 1, 2, 6]
    bad = xml.replace('name="right_knee_link" pos="0.05 0 -0.3"', 'name="right_knee_link" pos="0.05 0 -0.33"'); open(f, "w").write(bad)
    assert TR.mirror_spec(f)["error"] > 0.02                                 # 左右不对称的模型：核对能发现
    # 取样：同一个种子，全镜像的一批 = 不镜像的那一批的镜像
    rng = np.random.default_rng(3); pair = _toy_pair(8.0); pair["qpos"][:, 7:] = rng.normal(0, 0.3, (len(pair["qpos"]), 29)); pair["qpos"][:, 1] = 0.3 * np.sin(pair["t_r"])
    qq = rng.normal(0, 1, 4); pair["qpos"][:, 3:7] = qq / np.linalg.norm(qq); pair["P"][:, :, 1] += 0.4 * np.sin(pair["t_h"])[:, None]; pair["name"] = "a"
    full = dict(perm=np.r_[np.arange(15, 29), 14, np.arange(0, 14)][:29], sign=np.where(np.arange(29) % 3 == 1, 1.0, -1.0))     # 任意一张对应表：这里只核对取样时怎么用它
    TR.add_stable_heading([pair])
    for hd in ("raw", "stable"):
        b0 = RN.ChainSampler([pair], seed=5, augment=False, heading=hd).batch(40)
        b1 = RN.ChainSampler([pair], seed=5, augment=False, heading=hd, mirror=full, mirror_p=1.0).batch(40)
        assert np.allclose(b1["Q"], RN.mirror_qpos(b0["Q"], full["perm"], full["sign"]), atol=1e-12)
        for f0, f1 in zip(b0["F"], b1["F"]):
            assert np.allclose(np.sin(f1["yaw"]), -np.sin(f0["yaw"]), atol=1e-9) and np.allclose(np.cos(f1["yaw"]), np.cos(f0["yaw"]), atol=1e-9)
            assert np.allclose(f1["origin"], f0["origin"] * [1, -1], atol=1e-12)
        bh = RN.ChainSampler([pair], seed=5, augment=False, heading=hd, mirror=full, mirror_p=0.5).batch(400)
        same = np.isclose(bh["F"][0]["origin"][:, 1], RN.ChainSampler([pair], seed=5, augment=False, heading=hd).batch(400)["F"][0]["origin"][:, 1])
        assert 0.35 < same.mean() < 0.65                                      # 大约一半被镜像
    assert np.allclose(RN.mirror_points(RN.mirror_points(pair["P"])), pair["P"]) and np.allclose(RN.heading(RN.mirror_points(pair["P"])), -RN.heading(pair["P"]))


def test_hold_and_snap_heading_is_the_usual_one_except_while_the_hip_line_is_upright():
    import pico2g1.train_rotonet as TR
    t, P = _rolling_person(8.0); raw = np.unwrap(RN.heading(P)); h = RN.hip_level(P); psi, st = RN.held_heading(P)
    assert st[0] == 1 and st.min() == 0 and st[-1] == 1                        # 跟随 → 保持 → 又跟随
    hold = st == 0
    assert np.all(np.diff(psi)[hold[1:]] == 0)                                 # 保持的时候一动不动
    assert np.allclose(np.cos(psi[~hold]), np.cos(raw[~hold])) and np.allclose(np.sin(psi[~hold]), np.sin(raw[~hold]))   # 跟随的时候就是逐帧朝向
    k0, k1 = np.where(hold)[0][[0, -1]]
    assert h[k0] < RN.HEADING_LO <= h[k0 - 1] and h[k1 + 1] > RN.HEADING_HI >= h[k1]      # 降到下门限以下才保持，升过上门限才接回（中间不换状态）
    walk = dict(_toy_pair(8.0), name="walk"); roll = dict(t_h=t, P=P, t_r=np.arange(0, 8.0, 0.03825), scale=0.76, ground_z=0.08, leg=0.8, name="roll")
    roll["qpos"] = np.zeros((len(roll["t_r"]), 36)); roll["qpos"][:, 2] = 0.75; roll["qpos"][:, 3] = 1.0
    assert TR.add_stable_heading([walk, roll], mode="hold") == (1, 1)
    b, b0 = RN.ChainSampler([walk], seed=0, augment=True, heading="hold").batch(64), RN.ChainSampler([walk], seed=0, augment=True).batch(64)
    assert all(np.allclose(x, y, atol=1e-9) for x, y in zip(b["X"], b0["X"]))  # 从不进入保持状态的片段：连同扰动在内，和原来的取样完全一样
    for aug in (False, True):                                                  # 同一个种子：和原来的取样比，只有落在保持状态里的样本不一样
        bh, br = RN.ChainSampler([roll], seed=2, augment=aug, heading="hold").batch(600), RN.ChainSampler([roll], seed=2, augment=aug).batch(600)
        differ = np.abs(bh["X"][-1] - br["X"][-1]).max(1) > 1e-9
        assert 0.02 < differ.mean() < 0.6 and np.allclose(bh["Q"], br["Q"])
        assert np.allclose(bh["F"][-1]["yaw"][~differ], br["F"][-1]["yaw"][~differ], atol=1e-12)
    assert RN.ChainSampler([roll], heading="hold").yaw_p == 0.0 and RN.ChainSampler([roll], heading="stable").yaw_p == 0.05
