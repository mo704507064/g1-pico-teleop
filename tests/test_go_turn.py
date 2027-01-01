"""T22 的打分（go_turn.py）：多一组“走了多远、朝哪转”。需要 PartyMimic 的部分：PARTY_GO=打过 go_turn.py 的拷贝（没有就跳过）。"""
import os
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, ".."); P = os.path.join(ROOT, "integration", "partymimic"); sys.path[:0] = [P, ROOT]; X = os.environ.get("PARTY_GO")
CODE = r'''
import sys, os, shutil, tempfile, traceback, math, numpy as np, torch
from torch.overrides import TorchFunctionMode, resolve_name
import partymimic.env
from partymimic import footwork as FW
from partymimic.humanscale import HumanScale, W, K
from partymimic.kinematics import Kinematics
from partymimic.motion import MotionLib
from partymimic.robot import get_robot
torch.manual_seed(0); r = get_robot("g1mj"); kin = Kinematics(r, "cpu"); t = tempfile.mkdtemp()
for x in ("exam_real/real00", "exam_real/real06", "exam_cross/jog_0", "exam_new/walk0912_0", "exam_new/walk29_0"):
    shutil.copy(os.path.join(sys.argv[1], x + ".npz"), t)
m = MotionLib.from_dir(t, r, kin, "cpu"); F = [r.tracked_bodies.index(b) for b in FW.NAMES]; mk = lambda go: HumanScale(m, kin, r, F, FW.sole_points(r, "cpu"), "cpu", go=go); O, H = mk(False), mk(True); n = len(H.J); near = lambda a, b: float((a - b).abs().max())
f = torch.cat([torch.arange(s + W + 4, s + k - 30, 7) for s, k in zip(m.clip_start.tolist(), m.clip_len.tolist())]); ref = H.ref_window(f); old = O.ref_window(f)
# 1. 不开时和 T20 一样；和人一样 = 0；收集时、想象时、参考三处的行一致
assert O.D == n + 10 and H.D == n + 14 and near(ref[..., : O.D], old) == 0 and len(O.parts_of) == 4 and near(O.local(old, old), old) == 0
assert H.cost(ref, ref).max() < 1e-4; fe = torch.stack([H.feats(m.root_p[g], m.root_R[g], m.q[g], g) for g in (f - W + 1 + k for k in range(W))], 1); assert near(fe, ref) < 1e-4
go = lambda x, y: (lambda p: p[0] + p[1] + H.fast * p[2])([5 * v - 4 * w for v, w in zip(H.parts(x, y), O.parts(x[..., : O.D], y[..., : O.D]))])                              # 新的那一组单独扣多少
# 2. 整体换个朝向、换个地方：扣分不变（没有 ±180° 的跳）
def turn(x, a, dx=0.0, dy=0.0):
    x = x.clone(); c, s = math.cos(a), math.sin(a); px, py, hc, hs = x[..., -4:].unbind(-1); x[..., -4:] = torch.stack((c * px - s * py + dx, s * px + c * py + dy, c * hc - s * hs, s * hc + c * hs), -1); return x
y = H.ref_window(f + torch.randint(-3, 4, f.shape)); c0 = H.cost(y, ref)
for a in (0.5, 1.7, 3.1, -2.9):
    assert near(H.cost(turn(y, a), turn(ref, a)), c0) < 2e-3, a
assert near(H.cost(turn(y, 0, 5.0, -3.0), ref), c0) < 2e-3                                                                                      # 早先攒下的位置偏差不算
# 3. 走得少、转得少都要扣，带着时间误差时也是走足、转足最划算
v = (H.local(ref, ref)[:, -1, -3] - H.local(ref, ref)[:, 0, -3]) / 3 / 0.3; w = (H.local(ref, ref)[:, -1, -1] - H.local(ref, ref)[:, 0, -1]) / 0.3; fast, spin = v > 0.4, w.abs() > 1.0; assert fast.sum() > 30 and spin.sum() > 15, (int(fast.sum()), int(spin.sum()))
def less(x, a, b):
    """走的路、转的角度各乘 a、b（绕这一段的中间）"""
    x = x.clone(); p = x[..., -4:-2]; q = p[:, W // 2 : W // 2 + 1]; yaw = torch.atan2(x[..., -1], x[..., -2]); y0 = yaw[:, W // 2 : W // 2 + 1]; d = torch.atan2(torch.sin(yaw - y0), torch.cos(yaw - y0)); x[..., -4:-2] = q + a * (p - q); x[..., -2] = torch.cos(y0 + b * d); x[..., -1] = torch.sin(y0 + b * d); return x
A = (0.0, 0.3, 0.6, 0.8, 0.9, 1.0, 1.1, 1.3); walk = [float(go(less(y, a, 1), ref)[fast].mean()) for a in A]; round_ = [float(go(less(y, 1, a), ref)[spin].mean()) for a in A]; print("走", [round(x, 3) for x in walk]); print("转", [round(x, 3) for x in round_])
assert 0.85 < A[int(np.argmin(walk))] < 1.2 and 0.85 < A[int(np.argmin(round_))] < 1.2 and walk[0] > walk[2] > walk[4] and round_[0] > round_[2] > round_[4] and walk[0] > walk[5] + 0.4
# 4. 转身慢半拍要扣，越慢扣得越多
def late(k):
    x = ref.clone(); z = H.ref_window(f - k); x[..., -4:] = z[..., -4:]; return float(go(x, ref)[spin].mean())
e = [late(k) for k in (0, 1, 2, 4)]; print("慢", [round(x, 3) for x in e]); assert all(b > a for a, b in zip(e, e[1:]))
# 5. 不动、趴着没有坏数，梯度往前推；收集和想象算的一样；录流程时不从内存搬数据
x = torch.zeros_like(ref[:4]).requires_grad_(); H.cost(x, ref[:4]).sum().backward(); assert torch.isfinite(x.grad).all()
a = torch.tensor(0.5, requires_grad=True); z = ref[fast]; q = z[:, W // 2 : W // 2 + 1, -4:-2]; H.cost(torch.cat((z[..., :-4], q + a * (z[..., -4:-2] - q), z[..., -2:]), -1), z).mean().backward(); assert a.grad < -0.02
g = f[:3]; S = lambda i: tuple(v[i].clone() for v in (m.root_p, m.root_R, m.root_v, m.root_w, m.q, m.qd)); S1 = S(g + 1); S1[4][:, 3] += 0.2; S1[0][:, 0] += 0.01; H.hist = H.ref_window(g)
BAD = {"torch.tensor", "torch.as_tensor", "torch.from_numpy", "torch.Tensor.item", "torch.Tensor.tolist", "torch.Tensor.cpu", "torch.Tensor.numpy", "torch.Tensor.__bool__", "torch.Tensor.__float__", "torch.Tensor.__int__", "torch.nonzero", "torch.Tensor.nonzero"}; hit, count = [], [0]
bad = lambda i: isinstance(i, (list, np.ndarray)) or (isinstance(i, torch.Tensor) and i.dtype == torch.bool)
class Watch(TorchFunctionMode):
    def __torch_function__(self, fn, ty, a=(), k=None):
        nm = resolve_name(fn) or str(fn); count[0] += 1; fr = [x for x in traceback.extract_stack() if "humanscale" in x.filename]
        if fr and (nm in BAD or (("__getitem__" in nm or "__setitem__" in nm) and any(bad(x) for x in (a[1] if isinstance(a[1], tuple) else (a[1],))))):
            hit.append((nm, fr[-1].lineno))
        return fn(*a, **(k or {}))
with Watch():
    o = H.collect(S(g), S1, g, torch.zeros(3, dtype=torch.bool)); u = H.reward(H.windows(H.ref_window(g), H.feats(S1[0], S1[1], S1[4], g + 1).unsqueeze(0)), H.ref_windows(g, 1))
assert not hit and count[0] > 60, hit
assert near(o, u.flatten()) < 1e-4 and bool((o < 1).all())
print("OK")
'''


@pytest.mark.skipif(not X, reason="没有给 PARTY_GO")
def test_going_and_turning_count():
    r = subprocess.run([sys.executable, "-c", CODE, P], env={**os.environ, "PYTHONPATH": os.path.join(X, "src")}, capture_output=True, text=True, timeout=600); print(r.stdout); assert r.returncode == 0 and r.stdout.rstrip().endswith("OK"), r.stdout[-1500:] + r.stderr[-2500:]


def test_patch_needs_the_right_copy(tmp_path):
    import go_turn as G
    (tmp_path / "src" / "partymimic").mkdir(parents=True)
    with pytest.raises(SystemExit):
        G.apply(str(tmp_path))
