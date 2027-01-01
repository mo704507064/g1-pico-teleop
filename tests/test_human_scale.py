"""T18 的“真人尺度”（human_scale.py）和新的考试规则。需要 PartyMimic 的部分：PARTY_HUMAN=打过 human_scale.py 的拷贝（没有就跳过）。"""
import os
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, ".."); P = os.path.join(ROOT, "integration", "partymimic"); sys.path[:0] = [P, ROOT]; X = os.environ.get("PARTY_HUMAN")
CODE = r'''
import sys, os, shutil, tempfile, traceback, numpy as np, torch
from torch.overrides import TorchFunctionMode, resolve_name
import partymimic.env
from partymimic import footwork as FW
from partymimic.buffer import ReplayBuffer
from partymimic.humanscale import HumanScale, W, K, BINS
from partymimic.kinematics import Kinematics
from partymimic.mdp import flatten_state, unflatten_state
from partymimic.motion import MotionLib
from partymimic.robot import get_robot
torch.manual_seed(0); r = get_robot("g1mj"); kin = Kinematics(r, "cpu"); t = tempfile.mkdtemp()
for x in ("exam_real/real00", "exam_real/real05", "exam_cross/jog_0", "exam_new/walk29_0"):
    shutil.copy(os.path.join(sys.argv[1], x + ".npz"), t)
m = MotionLib.from_dir(t, r, kin, "cpu"); F = [r.tracked_bodies.index(b) for b in FW.NAMES]; H = HumanScale(m, kin, r, F, FW.sole_points(r, "cpu"), "cpu")
state = lambda f: tuple(x[f].clone() for x in (m.root_p, m.root_R, m.root_v, m.root_w, m.q, m.qd)); st, ln = m.clip_start.tolist(), m.clip_len.tolist(); n = len(H.J); at = lambda k: H.J.tolist().index(r.joint_names.index(k))
f = torch.cat([torch.arange(s + W, s + n_ - 40, 23) for s, n_ in zip(st, ln)]); near = lambda a, b: float((a - b).abs().max())
# 1. 照着参考走 = 满分；胯固定歪 3 度也一样（姿势归跟踪奖励管）
def win(bias): return torch.stack([H.feats(*(lambda S: (S[0], S[1], S[4] + bias))(state(f - W + 1 + k)), f - W + 1 + k) for k in range(W)], 1)
ref = H.ref_window(f); assert H.cost(win(0.0), ref).max() < 1e-4 and abs(float(H.reward(ref, ref).min()) - 1) < 1e-6
b = torch.zeros(29); b[r.joint_names.index("left_hip_roll_joint")] = 0.05; assert near(H.coef(win(b))[..., :n], H.coef(ref)[..., :n]) < 1e-5
# 2. 刚重开的一段：前面用参考补上，接缝处没有台阶；上一段的历史不混进来；想象的窗口、参考的窗口对得上
B = ReplayBuffer(60, 1, "cpu", 29, 4); B.use_device_ptr(device_size=True); ep, fr = 0, st[0] + 100
for i in range(50):
    s = flatten_state(state(torch.tensor([fr]))); B.add(dict(s=s, s1=s, a=s[:, :29], a_prev=s[:, :29], xi=torch.zeros(1, 4), r=torch.zeros(1), f=torch.tensor([fr]), ep_step=torch.tensor([ep]), done=torch.zeros(1).bool(), cut=torch.zeros(1).bool())); ep, fr = ep + 1, fr + 1
    if i == 30:
        ep, fr = 0, st[1] + 200
age = torch.tensor([3, 25, 31, 36, 49]); q = dict(age=age, env=torch.zeros(5, dtype=torch.long)); q["f"] = B.data["f"][B._row(age), q["env"]]; p = H.past(B, q, unflatten_state); assert near(H.coef(p), H.coef(H.ref_window(q["f"]))) < 1e-3
N = 4; F1 = q["f"].view(1, -1) + torch.arange(1, N + 1).view(-1, 1); w, v = H.windows(p, H.ref(F1)), H.ref_windows(q["f"], N); assert w.shape == v.shape == (N, 5, W, H.D) and near(v, torch.stack([H.ref_window(x) for x in F1])) < 1e-6 and H.cost(w, v).max() < 1e-4
# 3. 采集那一步滚出来的窗口：重开的那一台不带旧的历史；其余接着滚
g = torch.tensor([st[1] + 50, st[2] + 60]); H.hist = H.ref_window(g + 7); assert (1 - H.collect(state(g), state(g + 1), g, torch.tensor([True, True]))).max() < 1e-4 and (1 - H.collect(state(g + 1), state(g + 2), g + 1, torch.tensor([False, False]))).max() < 1e-4 and near(H.coef(H.hist), H.coef(H.ref_window(g + 2))) < 1e-3
# 4. 尺子：安静的动作尺子小；同样抖 1 度，站着扣得多、跑起来扣得少；意见的方向正好是把抖去掉；离得很远时照样有梯度、分数不为负
assert (H.scale[0, 3:, :n] <= H.scale[-1, 3:, :n] + 1e-6).all() and H.scale[-1, 0, at("left_knee_joint")] > 5 * H.scale[0, 0, at("left_knee_joint")]
def shaky(f, deg):
    y = H.ref_window(f).clone(); y[..., at("left_ankle_pitch_joint")] += np.radians(deg) * torch.sin(6.28 * torch.rand(len(f), 1) + 7 * 0.02 * 6.283 * torch.arange(W)); return y
pick = lambda c: torch.randint(st[c] + W, st[c] + ln[c] - 1, (200,)); names = [str(x) for x in m.names]; still, run = names.index("real00"), names.index("jog_0")
def loss(i, d): x = pick(i); return float(H.cost(shaky(x, d), H.ref_window(x)).mean())
assert loss(still, 1) > 2 * loss(run, 1) and loss(still, 2) > 1.5 * loss(still, 1)
x = pick(still); y = shaky(x, 2.0).requires_grad_(); H.reward(y, H.ref_window(x)).sum().backward(); e = (y.detach() - H.ref_window(x)); e = e - e.mean(1, keepdim=True); cos = -(y.grad * e).sum() / (y.grad.norm() * e.norm()); assert cos > 0.6, cos
y = shaky(x, 40.0).requires_grad_(); z = H.reward(y, H.ref_window(x)); z.sum().backward(); assert (z > 0).all() and y.grad.abs().max() > 0
# 5. 显卡把一步录成固定流程时不许从内存搬数据（2026-12-30 在 A 上出过）：这里每一步用到的都查一遍
BAD = {"torch.tensor", "torch.as_tensor", "torch.from_numpy", "torch.Tensor.item", "torch.Tensor.tolist", "torch.Tensor.cpu", "torch.Tensor.numpy", "torch.Tensor.__bool__", "torch.Tensor.__float__", "torch.Tensor.__int__", "torch.nonzero", "torch.Tensor.nonzero", "torch.masked_select", "torch.Tensor.cuda", "torch.unique", "torch.Tensor.__index__", "torch.bucketize", "torch.quantile"}; hit = []; count = [0]
bad = lambda i: isinstance(i, (list, np.ndarray)) or (isinstance(i, torch.Tensor) and i.dtype == torch.bool)
class Watch(TorchFunctionMode):
    def __torch_function__(self, fn, ty, a=(), k=None):
        name = resolve_name(fn) or str(fn); count[0] += 1; fr = [x for x in traceback.extract_stack() if "partymimic" in x.filename]
        if fr and (name in BAD or (("__getitem__" in name or "__setitem__" in name) and any(bad(x) for x in (a[1] if isinstance(a[1], tuple) else (a[1],))))):
            hit.append((name, fr[-1].filename.split("/")[-1], fr[-1].lineno))
        return fn(*a, **(k or {}))
S = state(q["f"]); H.hist = H.ref_window(q["f"]); fresh = torch.tensor([True, False, False, True, False])
with Watch():
    p, v = H.past(B, q, unflatten_state), H.ref_windows(q["f"], 1); H.reward(H.windows(p, H.feats(S[0], S[1], S[4], q["f"]).unsqueeze(0)), v); H.collect(S, S, q["f"], fresh)
assert not hit and count[0] > 500, hit
print("OK")
'''


@pytest.mark.skipif(not X, reason="没有给 PARTY_HUMAN")
def test_human_scale():
    r = subprocess.run([sys.executable, "-c", CODE, P], env={**os.environ, "PYTHONPATH": os.path.join(X, "src")}, capture_output=True, text=True); assert "OK" in r.stdout, r.stdout[-500:] + r.stderr[-2500:]


def test_patch_needs_the_plain_whole_copy(tmp_path):
    import human_scale
    with pytest.raises(SystemExit):
        human_scale.apply(str(tmp_path))
    (tmp_path / ".whole").write_text("whole.py v2"); (tmp_path / ".balance").write_text("x")
    with pytest.raises(SystemExit):
        human_scale.apply(str(tmp_path))
    assert sum("args.v_clip += args.human * 0.02 / (1 - args.gamma)" in b for _, b in human_scale.TRAIN) == 1                    # 评论家的上限要跟着抬，否则总分顶在 10 上，没有梯度


def test_exam_rules_follow_the_order():
    """2026-12-30 定的次序：跟得快、腿不抖、走跑跳稳；脚踝误差只记录。12-31 晚把“真走真跑”放到最前面，老考题的抬脚（参考有飘的）只记录"""
    from pico2g1 import score_card as SC
    R = SC.rules(); assert [g for i, g in enumerate(r["组"] for r in R) if i == 0 or R[i - 1]["组"] != g][:5] == ["真走真跑", "跟得快", "腿不抖", "走得稳", "跑跳稳"] and sorted(r["key"] for r in R if "只记录" in r) == ["ankle", "lift", "low", "width"]
    c = lambda n, **k: dict(name=n, fall=0, n=3, sec=10.0, late_leg=60.0, fullness=90.0, shake=1.0, rock=1.0, bounce=30.0, flown=0.0, fly=.1, **k)                  # noqa: E731
    v = SC.by_kind([c("走，电机晚 10"), c("跑，电机晚 10"), c("跳，电机晚 10")]); assert v["跑.shake"] == 1.0 and v["fall"] == 0; m = {("move", k): x for k, x in v.items()}
    bad = SC.grade(m, m, say=lambda *_: None); assert "跳：真的跳起来 %" in bad and "走：腿比人晚多少 ms" not in bad and not any("脚踝" in x for x in bad)
