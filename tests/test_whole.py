"""整体版：真机参数表、评分表、自动调权重、断流片段"""
import json
import os
import sys
import types

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [ROOT, os.path.join(ROOT, "integration", "partymimic"), os.path.join(ROOT, "tools")]
from pico2g1 import robot_file as RF, score_card as SC  # noqa: E402

FILE, CARD = os.path.join(ROOT, "robot", "g1.json"), os.path.join(ROOT, "robot", "card.json"); NAMES = list(json.load(open(FILE, encoding="utf-8"))["joints"])


def test_drawn_robots_cover_ideal_and_measured():
    m = RF.load(FILE, NAMES); d = RF.draw(m, 20000, np.random.default_rng(0)); assert len(NAMES) == 29 and m["effort"].min() > .7
    for k, i in (("effort", 0), ("kp", 1), ("kd", 2)):
        lo, hi = np.percentile(d[k], [1, 99], axis=0)
        for s in (0.0, 1.0):                                                            # 理想电机和量出来的样子都在抽的范围里
            assert (lo <= RF.at(m, s)[i] + 1e-6).all() and (RF.at(m, s)[i] <= hi + 1e-6).all(), (k, s)
    assert (d["dry"] >= 0).all() and d["effort"].max() <= 1.08; c, h = RF.bounds(m)["kd"]; assert (np.abs((d["kd"] - c) / h) < 1.1).all()
    knee = [NAMES.index(s + "_knee_joint") for s in ("left", "right")]; assert np.allclose(d["effort"][:, knee[0]], d["effort"][:, knee[1]], atol=.02)      # 两条腿一起弱
    r = RF.load(FILE, NAMES[::-1]); assert np.array_equal(r["kd"], m["kd"][::-1])


def test_more_evidence_means_narrower_ranges():
    m = RF.load(FILE, NAMES); a, b = RF.plan(m), RF.plan(dict(m, walks=4, hung=1)); assert m["walks"] < 3 and a["lag"][0] <= 5 and a["lag"][1] >= 30 and b["kd"] < a["kd"] and b["s"][1] < a["s"][1] and b["lag"][1] < a["lag"][1]


def test_stalls_follow_the_file():
    m = RF.load(FILE, NAMES); x = RF.stalls(m, 60000, np.random.default_rng(0)); e = np.diff(np.r_[0, x, 0]); L = 20 * (np.flatnonzero(e == -1) - np.flatnonzero(e == 1)); assert .6 < len(L) / 20 / m["stall"]["per_min"] < 1.1 and L.max() <= max(m["stall"]["ms"]) + 20
    import stall_mix as SM
    import stress as ST
    q = np.zeros((400, 36)); q[:, 3] = 1; q[:, 0] = np.linspace(0, 4, 400); q[:, 7] = np.sin(np.arange(400) / 15); y, lost = ST.with_gaps(q, 200); assert np.array_equal(SM.apply(q, lost), y) and not np.allclose(y, q)
    y, lost = ST.with_gaps(q, -1); assert lost.any()


def card_module(balance=False, calm=False):
    pytest.importorskip("torch"); import whole
    text = whole.CARD
    if balance:
        import balance as BL
        for a, b in BL.SCORE:
            assert text.count(a) == 1, a[:50]; text = text.replace(a, b)
        text = text.replace("from .motion import CONTROL_DT\n", "CONTROL_DT = 0.02\n")
    if calm:
        import calm as CM
        for a, b in CM.SCORE:
            assert text.count(a) == 1, a[:50]; text = text.replace(a, b)
    x = types.ModuleType("scorecard"); exec(compile(text.replace("from . import footwork\n", "").replace("from .rotations import mv3, yaw_mat\n", ""), "scorecard", "exec"), x.__dict__); return x


def tuner(auto=1, iters=1000, ref=None, tmp=None):
    import torch
    M = card_module(); J = 2; act = types.SimpleNamespace(global_ctrl_ids=torch.arange(J), target_ids=torch.arange(J)); g = torch.tensor([[40.0] * 3] * J); mdp = types.SimpleNamespace(num_j=J, cfg=types.SimpleNamespace(), feet=[0, 1], wrists=[2, 3])
    env = types.SimpleNamespace(device="cpu", robot=types.SimpleNamespace(actuators=[act]), sim=types.SimpleNamespace(get_default_field=lambda k: dict(actuator_gainprm=g, actuator_biasprm=-g / 10, actuator_forcerange=torch.tensor([[-50.0, 50.0]] * J))[k]))
    p = tmp / "ref.json"; json.dump(dict(v={k: 100.0 for k in M.ITEMS}, fall=1.0), open(p, "w")); return M, M.Card(CARD, mdp, env, None, types.SimpleNamespace(card_auto=auto, iterations=iters, card_ref=str(p)), .02), mdp


def feed(M, C, it, metric, fall=1.0, share=.2):
    import torch
    n = len(M.ITEMS); C.acc[1] += 1.0; C.acc[0, :n] += torch.tensor([float(metric.get(k, 0.0)) for k in M.ITEMS]); C.acc[0, n] += fall; C.acc[0, n + 1] += share; return C.tick(it)


def run(M, C, mdp, metric, iters=1000, **k):
    for it in range(iters):
        if (it + 1) % 20 == 0:
            row = feed(M, C, it, metric, **k); assert len(row) == len(M.HEAD)
    return dict(zip(M.ITEMS, mdp.card_w.tolist()))


def test_weights_follow_the_targets(tmp_path):
    M, C, mdp = tuner(tmp=tmp_path); w0 = dict(zip(M.ITEMS, mdp.card_w.tolist())); t = dict(zip(M.ITEMS, C.target.tolist())); assert abs(t["lift"] - 100 * json.load(open(CARD, encoding="utf-8"))["训练"]["lift"]["goal"]) < 1e-3 and abs(mdp.card_on.item() - .1) < 1e-6
    w = run(M, C, mdp, dict(t, lift=2 * t["lift"], hand=.3 * t["hand"])); assert w["lift"] > 1.8 * w0["lift"] and w["hand"] < .7 * w0["hand"] and abs(w["sway"] / w0["sway"] - 1) < 1e-4 and mdp.card_on.item() == 1.0
    lo, hi = dict(zip(M.ITEMS, C.lo.tolist())), dict(zip(M.ITEMS, C.hi.tolist())); assert all(lo[k] - 1e-6 <= w[k] <= hi[k] + 1e-6 for k in w)


def test_weights_rest_at_the_start_and_the_end(tmp_path):
    M, C, mdp = tuner(tmp=tmp_path); bad = {k: 1000.0 for k in M.ITEMS}; W = {}
    for it in range(1000):
        if (it + 1) % 20 == 0:
            feed(M, C, it, bad); W[it + 1] = mdp.card_w.clone()
    assert W[20].equal(W[140]) and not W[140].equal(W[400]) and W[760].equal(W[1000]); M, C, mdp = tuner(auto=0, tmp=tmp_path); w = mdp.card_w.clone(); run(M, C, mdp, bad); assert mdp.card_w.equal(w)


def test_falls_come_first(tmp_path):
    M, C, mdp = tuner(tmp=tmp_path); w0 = mdp.card_w.clone(); run(M, C, mdp, {k: 1000.0 for k in M.ITEMS}, fall=5.0); assert (mdp.card_w[:9] < w0[:9]).all() and mdp.card_w[9] == w0[9]            # 摔得多：只减不加，两腿距离那项不动
    M, C, mdp = tuner(tmp=tmp_path); run(M, C, mdp, {k: 1000.0 for k in M.ITEMS}, share=.7); assert (mdp.card_w[:9] < w0[:9]).all()                                                                  # 扣太多：全部缩小


def test_patch_needs_the_earlier_ones(tmp_path):
    import whole
    with pytest.raises(SystemExit):
        whole.apply(str(tmp_path))


def test_extra_steps_are_counted():
    from pico2g1.gait_marks import extra_steps, wobbles
    n = 900; t = np.arange(n); hr = np.zeros((n, 2)); bump = .03 * np.sin(np.pi * np.arange(16) / 16)
    for s in (0, 1):
        for a in range(40 + 40 * s, n - 30, 80):
            hr[a: a + 16, s] = bump
    h, w = np.roll(hr, 3, 0), np.ones(n, bool); assert extra_steps(hr, h, w, t)[0] == 0           # 晚 3 拍照着走，不算多踩
    h[240:248, 0] = .02; h[525:533, 1] = .02; h[600 + 22: 600 + 28, 0] = .02; assert extra_steps(hr, h, w, t)[0] == 2 + (hr[600 + 7: 600 + 36, 0].max() <= .006)
    v = np.full(n, 5.0); v[h[:, 0].argmax() + 20] = 50; assert len(wobbles(h, v, w, t)) > 10 and extra_steps(hr, h, ~w, t) == (0, 0)


def test_card_verdict(capsys):
    assert SC.limit({"至多": "基准×1.05"}, 10) == ("至多", 10.5) and SC.limit({"至多": "基准+2"}, 10) == ("至多", 12) and SC.limit({"至少": 2.5}, None) == ("至少", 2.5) and SC.limit({"至多": "基准"}, 3) == ("至多", 3)
    good = {("robot", "fall"): 0, ("motor", "fall"): 5, "lift": 3.0, "low": 10, "kick": 90, "rock": .8, "bounce": 10, "flat": 60, "hop": 4, "width": 2, "tilt": 2, "wrist": 40, "ankle": 60, "extra": 2, "wob": 20.0, "acc": 40, "shake": 1, "full": 1, "hit": 0}
    base = dict(good, extra=4, wob=30.0, shake=1.5, flat=35, hop=6); assert SC.grade(good, base) == [] and SC.grade(dict(good, lift=1.0, kick=60, wrist=43, ankle=500), base) == ["高抬腿够到参考的 %", "手腕差 mm"] and SC.grade(dict(good, rock=None), base) == ["落地后脚掌晃 °（没测到）"] and [r["组"] for r in SC.rules() if r.get("set") != "run"][0] == "跟得快" and SC.rules()[0]["set"] == "run"; capsys.readouterr()


def test_a_policy_that_arrives_later_is_compared_in_step(tmp_path, capsys):
    c = lambda name, **k: dict(name=name, fall=0, n=9, steps=100, kicks=9, lands=100, sec=60.0, wsec=60.0, **{**dict(lift=3.0, low=10, kick=90, rock=.8, bounce=10, flat=40, hop=5, width=2, tilt=2.0, wrist=40, ankle=60.0, extra=2, wob=20.0, acc=40, shake=1.0, full=1, hit=0, ankle_own=30.0, tilt_own=1.5, late_leg=65.0, late_arm=65.0, slack=0), **k})
    late = dict(flat=60, wob=10.0, shake=.5, ankle=90.0, tilt=3.0, ankle_own=31.0, tilt_own=1.4, late_leg=105.0, slack=2); names = {"robot": "这台真机，晚 10", "motor": "理想电机"}; P = []
    for k, n in names.items():
        P.append(str(tmp_path / f"{k}.json")); json.dump(dict(T11=[c(n)], T17=[c(n, **late)], T18=[c(n, **dict(late, slack=0))]), open(P[-1], "w"))
    SC.main(["T11", *P]); a, b = capsys.readouterr().out.split("== T18"); assert "腿 105 ms（T11 65）" in a and "全部过了" in a and "身体倾斜差" in b.split("没过：")[1] and "脚踝差" not in b.split("没过：")[1]


def test_training_and_exam_items_exist():
    c = json.load(open(CARD, encoding="utf-8")); M = card_module(); assert set(c["训练"]) == set(M.ITEMS) | {"balance", "calm"} and all(x["lo"] <= x["w"] <= x["hi"] and x["goal"] > 0 for x in c["训练"].values())


def test_desk_simulator_uses_the_same_file():
    pytest.importorskip("mujoco"); from g1_live.robot_sim import SimRobot
    c = dict(joints=NAMES, default=[0.0] * 29, armature=[.01] * 29, effort=[50.0] * 29, kp=[40.0] * 29, kd=[2.0] * 29); R = SimRobot(os.path.join(ROOT, "assets", "g1_train_collision.xml"), c); a = R.m.actuator_forcerange.copy(); m = R.like(FILE); R.apply(np.zeros(29), np.array(c["kp"]), np.array(c["kd"])); e, kp, kd, dry = RF.at(m, 1.0)
    assert np.allclose(R.m.actuator_gainprm[:, 0], 40 * kp) and np.allclose(R.m.actuator_biasprm[:, 2], -2 * kd) and np.allclose(R.m.actuator_forcerange[:, 1], a[:, 1] * e) and np.allclose(R.m.dof_frictionloss[R.va], dry)


def test_robot_file_from_a_known_motor(tmp_path):
    """记录是编出来的：指令照办的倍数已知，参数表要能还原；没有慢动作时不许瞎填出力"""
    pytest.importorskip("mujoco"); import robot_from_logs as L
    from g1_live.record import COL
    n = 4000; t = np.arange(n) * .02; g = np.random.default_rng(0); c = dict(joints=NAMES, kp=[40.0] * 29, kd=[2.0] * 29); q = .3 * np.sin(t[:, None] * g.uniform(2, 6, 29) + g.uniform(0, 6, 29)); qd = np.gradient(q, .02, axis=0); cmd = q + .1 * g.normal(size=q.shape); X = np.zeros((n, 162)); X[:, 0], X[:, 1], X[:, COL["kp"]] = t, np.arange(n), 40.0; X[:, COL["q"]], X[:, COL["qd"]], X[:, COL["cmd"]], X[:, 90] = q, qd, cmd, 1.0
    sk, sd = 1.0, 1.5; X[1:, COL["tau"]] = 40 * sk * (cmd[:-1] - q[1:]) - 2 * sd * qd[1:]; p = tmp_path / "a.npz"; np.savez(p, X=X, mode=np.array(["follow"] * n), ahead=4); np.savez(tmp_path / "a_pico.npz", recv_mono_ns=np.cumsum(np.r_[np.full(5000, 11), 200, np.full(5000, 11)]).astype(np.int64) * 10 ** 6)
    o = L.build(c, [str(p)], say=lambda *_: None); assert all(abs(v["kp"] - 1) < .02 and abs(v["kd"] - 1.5) < .03 and v["effort"] == 1.0 and not v["出力量过"] for v in o["joints"].values()) and max(o["stall"]["ms"]) == 200 and any("没称重" in x for x in o["提醒"])


@pytest.mark.parametrize("balance,calm", [(False, False), (True, False), (True, True)])
def test_score_step_uses_nothing_from_the_host(balance, calm):
    """显卡把采集的一步录成固定流程时，不许从内存搬数据：列表下标、布尔下标、torch.tensor、.item() 都会让训练在第四步报错（2026-12-30 在 A 上出过）。CPU 上没有这个限制，所以专门查"""
    torch = pytest.importorskip("torch"); from torch.overrides import TorchFunctionMode, resolve_name
    M = card_module(balance, calm); hits, n = [], 6; eye = torch.eye(3).expand(n, 3, 3); body = lambda: (torch.rand(n, 4, 3), torch.eye(3).expand(n, 4, 3, 3), torch.rand(n, 4, 3), torch.rand(n, 4, 3))  # noqa: E731
    M.footwork = types.SimpleNamespace(height=lambda p, R, pts, r: p[..., 2] - r); M.mv3 = lambda R, x: (R @ x.unsqueeze(-1)).squeeze(-1); M.yaw_mat = lambda R: R; J = 3; one = torch.ones(J)
    lib = types.SimpleNamespace(root_p=torch.rand(9, 3), root_R=torch.eye(3).expand(9, 3, 3), sole_h=torch.rand(9, 2), ref_contact=torch.ones(9, 2), qd=torch.rand(9, J), root_v=torch.rand(9, 3), landed=torch.rand(9, 2)); mdp = types.SimpleNamespace(motion=lib, card_feet=torch.tensor([0, 1]), card_wrists=torch.tensor([2, 3]), feet=[0, 1], wrists=[2, 3], sole=(torch.zeros(2, 1, 1, 3), .005), card_kp=one, card_kd=one, card_lim=one, default_q=one, alpha=one, card_dt=.02, step_lo=torch.full((2, 2), -.1), step_hi=torch.full((2, 2), .1), card_legs=torch.tensor([0, 2]))

    class Watch(TorchFunctionMode):
        def __torch_function__(self, fn, t, a=(), k=None):
            name = resolve_name(fn) or str(fn); i = (a[1] if isinstance(a[1], tuple) else (a[1],)) if "item__" in name else ()
            if name.rsplit(".", 1)[-1] in ("tensor", "as_tensor", "from_numpy", "item", "tolist", "cpu", "numpy", "nonzero", "masked_select", "__bool__", "__float__") or any(isinstance(x, (list, np.ndarray)) or (isinstance(x, torch.Tensor) and x.dtype == torch.bool) for x in i):
                hits.append(name)
            return fn(*a, **(k or {}))
    S = (torch.rand(n, 3), eye, torch.rand(n, 3), torch.rand(n, 3), torch.rand(n, J), torch.rand(n, J)); f = torch.arange(n); x = torch.rand(n, J); B, R = body(), body()
    with Watch():
        c, u, d = M.parts(mdp, S, f, x, x * 0, B, R)
    assert c.shape == u.shape == d.shape == (n, 9) and not hits, hits


def test_own_foothold_follows_the_speed_error():
    """身体比人快 0.2 m/s：还在空中的脚该往前多踩 5.5 厘米；踩稳了的脚不挪；刚落地的脚 5 厘米以内不罚；平衡项在正好接住时为 0"""
    torch = pytest.importorskip("torch"); M = card_module(True); M.mv3 = lambda R, x: (R @ x.unsqueeze(-1)).squeeze(-1); M.yaw_mat = lambda R: R; eye = torch.eye(3)[None]; ref = torch.tensor([[[0.0, .1, -.75], [0.0, -.1, -.75]]])
    lib = types.SimpleNamespace(root_p=torch.zeros(1, 3), root_R=eye, root_v=torch.zeros(1, 3), ref_contact=torch.tensor([[0.0, 1.0]]), landed=torch.zeros(1, 2)); mdp = types.SimpleNamespace(motion=lib, step_lo=torch.tensor([[-.1, -.03], [-.1, -.1]]), step_hi=torch.tensor([[.1, .1], [.1, .03]])); f = torch.tensor([0]); S = lambda *v: (torch.zeros(1, 3), eye, torch.tensor([v]))  # noqa: E731
    err = lambda v, dx=0.0, dy=0.0: M.feet_err(mdp, S(*v, 0.0), f, ref + torch.tensor([dx, dy, 0.0]), ref)[0].norm(dim=-1)  # noqa: E731
    assert err((.2, 0.0), .0553)[0] < 1e-3 and abs(err((.2, 0.0))[0] - .0553) < 1e-3 and err((0.0, 0.0)).max() < 1e-4 and abs(err((.2, 0.0), .0553)[1] - .0553) < 1e-3
    assert err((0.0, -.5), 0.0, -.03)[0] < 1e-3 and err((3.0, 0.0), .10)[0] < 1e-3                 # 向里最多 3 厘米，向前最多 10 厘米
    lib.landed = torch.tensor([[0.0, 1.0]]); assert err((0.0, 0.0), .04)[1] < 1e-3 and abs(err((0.0, 0.0), .07)[1] - .02) < 1e-3
    e, on = M.catch_err(mdp, S(.3, 0.0, 0.0), f, ref + torch.tensor([.3 * M.T0, 0.0, 0.0]), ref); assert e.item() < 1e-3 and on.item() == 1 and abs(M.catch_err(mdp, S(.3, 0.0, 0.0), f, ref, ref)[0].item() - .3 * M.T0) < 1e-3


def test_landing_window():
    torch = pytest.importorskip("torch"); M = card_module(True); rc = torch.zeros(120, 2); rc[:10] = 1; rc[30:, 0] = 1; rc[50:60, 1] = 1; lib = types.SimpleNamespace(ref_contact=rc, clip_start=torch.tensor([0, 100]), clip_id=(torch.arange(120) >= 100).long()); L = M.prepare(lib)
    assert (L[:30] == 0).all() and (L[30:50, 0] == 1).all() and (L[61:, 0] == 0).all() and (L[50:60, 1] == 1).all() and (L[60:, 1] == 0).all() and (L[100:] == 0).all()                    # 片段开头站着不算落地，窗口不跨片段
