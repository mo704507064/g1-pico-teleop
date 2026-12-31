"""T19 的平着落地（flat_foot.py）。需要 PartyMimic 的部分：PARTY_FLAT=打过 flat_foot.py 的拷贝（没有就跳过）。"""
import os
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, ".."); P = os.path.join(ROOT, "integration", "partymimic"); sys.path[:0] = [P, ROOT]; X = os.environ.get("PARTY_FLAT")
CODE = r'''
import sys, os, shutil, tempfile, traceback, numpy as np, torch
from torch.overrides import TorchFunctionMode, resolve_name
import partymimic.env
from partymimic import footwork as FW, flatfoot as FF
from partymimic.humanscale import HumanScale, W
from partymimic.kinematics import Kinematics
from partymimic.mdp import MDP
from partymimic.motion import MotionLib
from partymimic.robot import get_robot
torch.manual_seed(0); r = get_robot("g1mj"); kin = Kinematics(r, "cpu"); t = tempfile.mkdtemp(); N = ("exam_real/real00", "exam_real/real06", "exam_cross/jog_0", "exam_new/walk0912_0", "exam_new/kick0912_0")
for x in N:
    shutil.copy(os.path.join(sys.argv[1], x + ".npz"), t)
q0 = torch.tensor(r.default_joint_pos_list()); z = np.load(os.path.join(sys.argv[1], N[0] + ".npz"))
def still(name, pelvis, ankle, tilt=0.0, n=200):                                                     # 一直不动的姿势：站着、踮脚、趴着
    p, w, j = z["body_pos_w"][:1].repeat(n, 0), z["body_quat_w"][:1].repeat(n, 0), np.tile(q0.numpy(), (n, 1)).astype(np.float32); w[:] = 0; w[..., 0], w[..., 2] = np.cos(tilt / 2), np.sin(tilt / 2)
    for s in ("left", "right"):
        j[:, r.joint_names.index(s + "_ankle_pitch_joint")] = ankle
    p[..., 2] = pelvis; np.savez(os.path.join(t, name + ".npz"), fps=z["fps"], joint_pos=j, body_pos_w=p, body_quat_w=w)
still("tiptoe", 0.9, 0.5); still("lying", 0.3, 0.3, 1.5)
m = MotionLib.from_dir(t, r, kin, "cpu"); F = [r.tracked_bodies.index(b) for b in FW.NAMES]; sole = FW.sole_points(r, "cpu"); H = HumanScale(m, kin, r, F, sole, "cpu"); f = torch.arange(m.num_frames)
d = MDP(kin, m, q0, 4); g0, w0, R0 = m.goal(f, 3).clone(), H.ref_window(f, goal=True).clone(), m.bodies(f)[1].clone(); S = tuple(x[f].clone() for x in (m.root_p, m.root_R, m.root_v, m.root_w, m.q, m.qd)); a = torch.zeros(len(f), 29); r0 = d.reward(S, f, a, a).clone()
line = FF.prepare(m, r, F, sole); print(line); q1 = FF.joints(m, f, m.q[f]); R1 = FF.turn(m, f, m.bodies(f)[1]); near = lambda x, y: float((x - y).abs().max())
# 1. 策略看到的参考、自己的历史不变；目标只换两个踝关节和两只脚的朝向，而且两处换的是同一只脚
other = [i for i in range(29) if i not in m.flat_J.tolist()]; nf = [i for i in range(R0.shape[1]) if i not in F]
assert near(m.goal(f, 3), g0) == 0 and near(H.ref_window(f), w0) == 0 and near(q1[:, other], m.q[:, other]) == 0 and near(R1[:, nf], R0[:, nf]) == 0
_, Q = kin.pose(m.root_R[f], q1, F); assert near(Q, R1[:, F]) < 1e-4, near(Q, R1[:, F])
ch = (q1 != m.q)[:, m.flat_J]; assert ((q1 >= kin.q_lo - 1e-5) & (q1 <= kin.q_hi + 1e-5))[:, m.flat_J][ch].all() and ch.any()
# 2. 着地那一刻：和地面的夹角在 5 度以内的多了很多；踮脚站着、趴着不动
nums = [float(x) for x in __import__("re").search(r"5 deg (\d+)% -> (\d+)%", line).groups()]; assert nums[1] >= max(80, nums[0] + 20), line
name = [str(x) for x in m.names]
for k in ("tiptoe", "lying"):
    c = name.index(k); s = slice(int(m.clip_start[c]), int(m.clip_end[c]) + 1); assert near(q1[s], m.q[s]) == 0, k
# 3. 刚重开的机器人摆的是人的姿势：它的历史用人的，拿来比的是放平的；历史里没有台阶
c = name.index("walk0912_0") if "walk0912_0" in name else 0; assert near(H.ref_window(f, goal=True)[..., len(H.J):], w0[..., len(H.J):]) == 0 and near(H.ref_window(f, goal=True), w0) > 0.05
# 4. 照着人的脚走要扣分，照着放平的脚走是满分；别的一样
G = tuple(x.clone() for x in S[:4]) + (q1, S[5]); r1, r2 = d.reward(S, f, a, a), d.reward(G, f, a, a); k = (q1 - m.q).abs().max(-1).values > 0.1; assert k.any() and (r1[k] < r0[k]).float().mean() > 0.95 and r2[k].mean() > r1[k].mean() and near(r1[~k & ((q1 - m.q).abs().max(-1).values == 0)], r0[~k & ((q1 - m.q).abs().max(-1).values == 0)]) < 1e-7
x = H.ref_window(f, goal=True); assert H.cost(x, x).max() < 1e-6 and H.cost(w0, x)[k].mean() > 0.02
# 5. 显卡把一步录成固定流程时不许从内存搬数据
BAD = {"torch.tensor", "torch.as_tensor", "torch.from_numpy", "torch.Tensor.item", "torch.Tensor.tolist", "torch.Tensor.cpu", "torch.Tensor.numpy", "torch.Tensor.__bool__", "torch.Tensor.__float__", "torch.Tensor.__int__", "torch.nonzero", "torch.Tensor.nonzero"}; hit, count = [], [0]
bad = lambda i: isinstance(i, (list, np.ndarray)) or (isinstance(i, torch.Tensor) and i.dtype == torch.bool)
class Watch(TorchFunctionMode):
    def __torch_function__(self, fn, ty, a=(), k=None):
        nm = resolve_name(fn) or str(fn); count[0] += 1; fr = [x for x in traceback.extract_stack() if "flatfoot" in x.filename or "humanscale" in x.filename]
        if fr and (nm in BAD or (("__getitem__" in nm or "__setitem__" in nm) and any(bad(x) for x in (a[1] if isinstance(a[1], tuple) else (a[1],))))):
            hit.append((nm, fr[-1].filename.split("/")[-1], fr[-1].lineno))
        return fn(*a, **(k or {}))
e = torch.tensor([300, 400]); s = tuple(x[e].clone().requires_grad_() for x in (m.root_p, m.root_R, m.root_v, m.root_w, m.q, m.qd)); H.hist = H.ref_window(e); fresh = torch.tensor([True, False])
with Watch():
    v = d.reward(s, e, a[:2], a[:2]); w = H.ref_windows(e, 3); H.collect(tuple(x.detach() for x in s), tuple(x.detach() for x in s), e, fresh)
with torch.autocast("cpu", torch.bfloat16):                                                          # 训练开着半精度：类型对得上
    assert near(d.reward(tuple(x.detach() for x in s), e, a[:2], a[:2]).float(), v.detach()) < 0.01
v.sum().backward(); assert not hit and count[0] > 200 and torch.isfinite(s[4].grad).all(), hit
# 6. 平滑的那个方程：和直接解一样；离落地 0.4 秒以外和人逐位相同；目标里踝的快动作不比人多（放平不能变成要它抖）
n = [40, 9, 75]; st = torch.tensor([0, 40, 49]); ln = torch.tensor(n); T = sum(n); a = torch.cat([torch.full((k,), int(b)) for k, b in zip(n, st)]); b = torch.cat([torch.full((k,), int(b) + k - 1) for k, b in zip(n, st)])
h, L = torch.randn(T, 2, 2).cumsum(0) * 0.05, torch.randn(T, 2, 2).cumsum(0) * 0.05; on = torch.zeros(T, 2); on[10:14, 0] = 1; on[42:45] = 1; on[60:70, 1] = 1; on[100:103, 1] = 1
x = FF.blend(h, L, on, a, b, st, ln, cells=100)
for i, k in zip(st.tolist(), n):
    for s in (0, 1):
        o = on[i:i + k, s].double(); w = torch.flatten(torch.nonzero(o)); dist = torch.full((k,), 10**9) if not len(w) else (torch.arange(k)[:, None] - w).abs().min(1).values; c = torch.where(dist >= FF.EARLY + FF.FREE, 1.0, ((dist - FF.EARLY).clamp(min=0) / FF.FREE).clamp(max=1).double() ** 2 * (1 - o) + 1e-4 * (1 - o)); D2 = torch.zeros(k - 2, k, dtype=torch.double)
        for t in range(k - 2):
            D2[t, t:t + 3] = torch.tensor([1.0, -2.0, 1.0], dtype=torch.double)
        A = torch.diag(o + c) + FF.SMOOTH * D2.T @ D2; y = o[:, None] * L[i:i + k, s].double() + c[:, None] * h[i:i + k, s].double() + FF.SMOOTH * D2.T @ (c[1:-1, None] * (D2 @ h[i:i + k, s].double())); y = torch.linalg.solve(A, y) if len(w) else h[i:i + k, s].double()
        assert near(torch.where((dist >= FF.EARLY + FF.FREE)[:, None], h[i:i + k, s].double(), y).float(), x[i:i + k, s]) < 1e-4, (i, s)
from numpy.fft import rfft
def fast(z):                                                                                         # 踝俯仰 4–12 Hz 的大小（64 帧一段）
    o = []
    for i, k in zip(m.clip_start.tolist(), m.clip_len.tolist()):
        for t in range(i, i + k - 63, 32):
            y = z[t:t + 64, [0, 2]].numpy(); y = y - np.linspace(y[0], y[-1], 64); o.append(np.abs(rfft(y * np.hanning(64)[:, None], axis=0))[5:16] ** 2)
    return float(np.sqrt(np.mean(o)))
u, v = fast(m.q[:, m.flat_J]), fast(m.flat_q); print("fast", u, v); assert v < 1.05 * u
print("OK")
'''


@pytest.mark.skipif(not X, reason="没有给 PARTY_FLAT")
def test_flat_foot():
    r = subprocess.run([sys.executable, "-c", CODE, P], env={**os.environ, "PYTHONPATH": os.path.join(X, "src")}, capture_output=True, text=True); assert "OK" in r.stdout, r.stdout[-700:] + r.stderr[-2500:]


def test_patch_needs_the_human_scale_copy(tmp_path):
    import flat_foot
    with pytest.raises(SystemExit):
        flat_foot.apply(str(tmp_path))


def test_only_bounces_nobody_asked_for_count():
    """快步：参考自己 0.2 秒后又抬脚，不算弹；参考站住了、机器人又跳起来，才算。斜着落的不算平"""
    import numpy as np
    from pico2g1.gait_marks import touches
    n = 400; hr = np.zeros((n, 2)); h = np.zeros((n, 2)); tip = np.zeros((n, 2, 2)); w, f = np.ones(n, bool), np.arange(n); hump = lambda x, a, b: x.__setitem__((slice(a, b), 0), 0.03)
    for x in (hr, h):
        hump(x, 60, 75); hump(x, 83, 98); hump(x, 200, 215)                                                                     # 第一步落地后 8 拍参考又抬；第三步踩住
    assert touches(hr, h, tip, w, f) == [(True, False)] * 3
    hump(h, 220, 224); tip[215, 0, 0] = 9.0; o = touches(hr, h, tip, w, f); assert [tuple(map(bool, x)) for x in o] == [(True, False), (True, False), (False, True), (True, False)]
    assert touches(hr, h, tip, ~w, f) == []
