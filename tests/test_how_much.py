"""T20 的打分（how_much.py）：少动不许占便宜。需要 PartyMimic 的部分：PARTY_MUCH=打过 how_much.py 的拷贝（没有就跳过）。"""
import os
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, ".."); P = os.path.join(ROOT, "integration", "partymimic"); sys.path[:0] = [P, ROOT]; X = os.environ.get("PARTY_MUCH")
CODE = r'''
import sys, os, shutil, tempfile, traceback, numpy as np, torch
from torch.overrides import TorchFunctionMode, resolve_name
import partymimic.env
from partymimic import footwork as FW
from partymimic.humanscale import HumanScale, W, K
from partymimic.kinematics import Kinematics
from partymimic.motion import MotionLib
from partymimic.robot import get_robot
torch.manual_seed(0); r = get_robot("g1mj"); kin = Kinematics(r, "cpu"); t = tempfile.mkdtemp()
for x in ("exam_real/real00", "exam_real/real05", "exam_real/real06", "exam_cross/jog_0", "exam_new/walk0912_0", "exam_new/kick0912_0"):
    shutil.copy(os.path.join(sys.argv[1], x + ".npz"), t)
m = MotionLib.from_dir(t, r, kin, "cpu"); F = [r.tracked_bodies.index(b) for b in FW.NAMES]; H = HumanScale(m, kin, r, F, FW.sole_points(r, "cpu"), "cpu"); n = len(H.J); at = lambda k: H.J.tolist().index(r.joint_names.index(k))
f = torch.cat([torch.arange(s + W + 4, s + k - 30, 7) for s, k in zip(m.clip_start.tolist(), m.clip_len.tolist())]); ref = H.ref_window(f); mu = ref.mean(1, keepdim=True); near = lambda a, b: float((a - b).abs().max())
old = lambda x, ref: (lambda h: ((1 + ((H.coef(x) - h) / H.scale[H.bin(H.lively(h))])[..., : n + 6] ** 2).sqrt() - 1).mean((-2, -1)))(H.coef(ref))          # T18 的尺子
# 1. 和人一样 = 0；整段固定歪几度也是 0（姿势归跟踪管）
assert H.cost(ref, ref).max() < 1e-4 and abs(float(H.reward(ref, ref).min()) - 1) < 1e-4; b = ref.clone(); b[..., 3] += 0.05; assert H.cost(b, ref).max() < 1e-3
fe = torch.stack([H.feats(m.root_p[g], m.root_R[g], m.q[g], g) for g in (f - W + 1 + k for k in range(W))], 1); assert near(fe, ref) < 1e-4
# 2. 时间没对准（前后差 0–60 毫秒）、还带着跟动作一样比例的误差：新的打分，幅度和人一样最划算；T18 的是越小越好
live = H.lively(H.coef(ref)) > H.edges[3]; d = torch.randint(-3, 4, f.shape); y = H.ref_window((f + d)); y0 = y.mean(1, keepdim=True); A = (0.2, 0.4, 0.6, 0.8, 0.9, 1.0, 1.1, 1.25, 1.6); w = y - y0
new_, old_ = [[float(c(y0 + a * w, ref)[live].mean()) for a in A] for c in (H.cost, old)]; print("new", [round(v, 3) for v in new_]); print("old", [round(v, 3) for v in old_]); assert 0.85 < A[int(np.argmin(new_))] < 1.2 and A[int(np.argmin(old_))] < 0.95, (new_, old_)
still = H.cost(torch.zeros_like(ref), ref)[live].mean(); assert still > 2 and still > 3 * new_[5]
# 3. 人抬脚时机器人不抬：要多扣；抬得越低扣得越多，梯度往上推
s = n + 4; lift = (ref[..., s] .max(1).values - ref[..., s].min(1).values) / 3 > 0.03; z = lambda a: (lambda x: (x.__setitem__((..., s), mu[..., s] + a * (ref - mu)[..., s]), x)[1])(ref.clone()); c = [float(H.cost(z(a), ref)[lift].mean()) for a in (1, 0.7, 0.4, 0.1, 0)]; print("lift", [round(v, 3) for v in c], int(lift.sum())); assert lift.sum() > 50 and all(q > p + 0.02 for p, q in zip(c, c[1:])) and c[-1] > 0.3
a = torch.tensor(0.3, requires_grad=True); x = torch.cat((ref[lift][..., :s], (mu + a * (ref - mu))[lift][..., s:s + 1], ref[lift][..., s + 1:]), -1); H.cost(x, ref[lift]).mean().backward(); assert a.grad < -0.05
# 4. 抖：比人多的扣，抖得越大扣越多；快的部分比人少不扣
k = torch.arange(W) * 0.02; q = [at(j) for j in ("left_knee_joint", "right_knee_joint", "left_ankle_pitch_joint", "right_ankle_pitch_joint")]; calm = ~live
def shake(deg):
    x = ref.clone(); x[..., q] += (np.radians(deg) * torch.sin(6.283 * (torch.rand(len(ref), 1) + 7 * k)))[..., None]; return float(H.cost(x, ref)[calm].mean())
e = [shake(v) for v in (0, 0.5, 1, 2)]; print("shake", [round(v, 3) for v in e]); assert all(b > a + 0.02 for a, b in zip(e, e[1:]))
h = H.coef(ref); C = H.C; quiet = ref - torch.einsum("bkd,tk->btd", h[:, 3:], C[:, 3:]); p = H.parts(quiet, ref); assert p[2].max() < 1e-4 and p[0].max() < 1e-3
# 5. 完全不动、趴着、刚重开都没有坏数；收集时和想象时算的是同一个数
x = torch.zeros_like(ref[:4]).requires_grad_(); H.cost(x, ref[:4]).sum().backward(); assert torch.isfinite(x.grad).all()
g = f[:3] ; S = lambda i: tuple(v[i].clone() for v in (m.root_p, m.root_R, m.root_v, m.root_w, m.q, m.qd)); S1 = S(g + 1); S1[4][:, 3] += 0.2; H.hist = H.ref_window(g); o = H.collect(S(g), S1, g, torch.zeros(3, dtype=torch.bool)); x = H.windows(H.ref_window(g), H.feats(S1[0], S1[1], S1[4], g + 1).unsqueeze(0))[0]; assert near(o, H.reward(x, H.ref_window(g + 1))) < 1e-6 and "much" in H.line()
# 6. 显卡把一步录成固定流程时不许从内存搬数据
BAD = {"torch.tensor", "torch.as_tensor", "torch.from_numpy", "torch.Tensor.item", "torch.Tensor.tolist", "torch.Tensor.cpu", "torch.Tensor.numpy", "torch.Tensor.__bool__", "torch.Tensor.__float__", "torch.Tensor.__int__", "torch.nonzero", "torch.Tensor.nonzero"}; hit, count = [], [0]
bad = lambda i: isinstance(i, (list, np.ndarray)) or (isinstance(i, torch.Tensor) and i.dtype == torch.bool)
class Watch(TorchFunctionMode):
    def __torch_function__(self, fn, ty, a=(), k=None):
        nm = resolve_name(fn) or str(fn); count[0] += 1; fr = [x for x in traceback.extract_stack() if "humanscale" in x.filename]
        if fr and (nm in BAD or (("__getitem__" in nm or "__setitem__" in nm) and any(bad(x) for x in (a[1] if isinstance(a[1], tuple) else (a[1],))))):
            hit.append((nm, fr[-1].lineno))
        return fn(*a, **(k or {}))
with Watch():
    H.collect(S(g), S1, g, torch.zeros(3, dtype=torch.bool)); wn = H.windows(H.ref_window(g), H.feats(S1[0], S1[1], S1[4], g + 1).unsqueeze(0)); H.reward(wn, H.ref_windows(g, 1))
assert not hit and count[0] > 60, hit
p = H.parts(y, ref); c1 = H.cost(y, ref); H.fast = 2.0; assert near(H.cost(y, ref), c1 + p[2]) < 1e-5 and H.cost(ref, ref).max() < 1e-4 and 0.85 < A[int(np.argmin([float(H.cost(y0 + a * w, ref)[live].mean()) for a in A]))] < 1.2
print("OK")
'''


@pytest.mark.skipif(not X, reason="没有给 PARTY_MUCH")
def test_moving_less_never_pays():
    r = subprocess.run([sys.executable, "-c", CODE, P], env={**os.environ, "PYTHONPATH": os.path.join(X, "src")}, capture_output=True, text=True); assert "OK" in r.stdout, r.stdout[-900:] + r.stderr[-2500:]


def test_patch_needs_the_flat_foot_copy(tmp_path):
    import how_much
    with pytest.raises(SystemExit):
        how_much.apply(str(tmp_path))
