"""改进版补丁：全部已知 = 原版；外推 = short_lookahead 的外推；脚踝打分只在给权重时生效。需要 PartyMimic 的拷贝：PARTY_IMPROVED=目录（没有就跳过）。"""
import os
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "..", "integration", "partymimic"); X = os.environ.get("PARTY_IMPROVED")
CODE = r'''
import sys, dataclasses, torch
sys.path.insert(0, sys.argv[1])
import partymimic.buffer, short_lookahead as SL
from partymimic.kinematics import Kinematics
from partymimic.mdp import MDP, RewardCfg
from partymimic.motion import MotionLib
from partymimic.robot import get_robot
from partymimic.rotations import mat_to_6d, mat_to_quat, mm3, mv3, quat_to_mat, quat_to_rotvec, yaw_mat
torch.manual_seed(0); r = get_robot("g1mj"); kin = Kinematics(r, "cpu"); lib = MotionLib.from_dir(sys.argv[2], r, kin, "cpu"); lib.set_interface("joint", r.tracked_bodies, "none"); K = 3
f = torch.randint(lib.num_frames, (4000,)); g0 = lib.goal(f, K); assert lib.goal_dim(K) == g0.shape[1] == 219
lib.set_known(K, "4:1"); g = lib.goal(f, K); assert lib.goal_dim(K) == g.shape[1] == 220 and torch.equal(g[:, :-1], g0) and (g[:, -1] == 0).all()
end = lib.clip_end[lib.clip_id[f]]; f = f[f + 5 <= end]; rng = torch.stack((kin.q_lo, kin.q_hi), -1)
for W in (3, 2, 1):
    lib.set_known(K, f"{W}:1"); g = lib.goal(f, K); i = f[:, None] + torch.arange(W + 1)
    jp, rr = SL.extend(lib.q[i], torch.cat((lib.root_p[i], mat_to_quat(lib.root_R[i])), -1), K + 1 - W); jp = torch.cat((jp[:, : W + 1], torch.minimum(torch.maximum(jp[:, W + 1:], rng[:, 0]), rng[:, 1])), 1)
    p, q = rr[..., :3], rr[..., 3:]; R = quat_to_mat(q); Rf = R[:, 1: K + 1]; Rt = Rf.transpose(-1, -2); v = (p[:, 2:] - p[:, :-2]) / 0.04; o = quat_to_rotvec(SL.qmul(q[:, 2:], q[:, :-2] * q.new_tensor([1.0, -1.0, -1.0, -1.0]))) / 0.04; Y = yaw_mat(R[:, 0]).transpose(-1, -2).unsqueeze(1)
    h = torch.cat((mv3(Y, p[:, 1: K + 1] - p[:, :1]), mat_to_6d(mm3(Y, Rf)), mv3(Rt, v), mv3(Rt, o), jp[:, 1: K + 1], (jp[:, 2:] - jp[:, :-2]) / 0.04 * 0.1), -1).reshape(len(f), -1)
    e = (g[:, :-1] - h).abs(); assert e.max() < 2e-2 and e.mean() < 1e-4, (W, e.max(), e.mean()); assert torch.allclose(g[:, -1], torch.tensor((K + 1 - W) / K)) and torch.equal(g[:, 15:44], lib.q[f + 1])
lib.set_known(K, "4:0.5,3:0.2,2:0.2,1:0.1"); a = lib.known.clone(); s = torch.stack([(lib.known == k).float().mean() for k in (4, 3, 2, 1)]); lib.reroll_known(); assert lib.num_frames < 5000 or (not torch.equal(a, lib.known) and s[0] > 0.2)
lib.known = None; q0 = torch.tensor(r.default_joint_pos_list()); B = 64; f = f[:B]; S = [lib.root_p[f], lib.root_R[f], lib.root_v[f], lib.root_w[f], lib.q[f].clone(), lib.qd[f]]; z = torch.zeros(B, 29)
mk = lambda **k: MDP(kin, lib, q0, 1, r.sensing, RewardCfg(**k)); m0, m1 = mk(), mk(w_ankle=0.5); d = lambda S: (m1.reward(S, f, z, z) - m0.reward(S, f, z, z)) / 0.02
assert torch.allclose(d(S), torch.full((B,), 0.5), atol=1e-4); names = list(r.joint_names); S[4][:, names.index("left_knee_joint")] += 0.1; x = d(S); assert (x < 0.45).all() and (x > 0.25).all()
S[4] = lib.q[f].clone(); S[4][:, names.index("left_elbow_joint")] += 0.3; assert torch.allclose(d(S), torch.full((B,), 0.5), atol=1e-4)
# 手臂提前：提前 0 帧和不提前一样；手臂目标是原动作晚 s 帧的值；手脚的已知范围都不能超过最新一帧
ar = [i for i, n in enumerate(names) if any(k in n for k in ("shoulder", "elbow", "wrist"))]; new = lambda: MotionLib.from_dir(sys.argv[2], r, kin, "cpu")
A = new(); A.set_arm_lead("0:1", ar); A.set_interface("joint", r.tracked_bodies, "none"); A.set_known(K, "3:1"); B0 = new(); B0.set_interface("joint", r.tracked_bodies, "none"); B0.set_known(K, "3:1"); f = torch.randint(100, 400, (64,)); x, y = A.goal(f, K), B0.goal(f, K)
assert x.shape[1] == A.goal_dim(K) == 221 and torch.allclose(x[:, :-1], y, atol=1e-6) and torch.equal(x[:, -1], x[:, -2])
for W, s, K in ((4, 2, 3), (4, 3, 3), (4, 4, 3), (3, 3, 3), (2, 4, 3), (6, 2, 5), (6, 0, 5), (5, 2, 5), (4, 0, 5), (3, 2, 5)):       # K = 5 是 T17：多看 2 帧，腿晚 40 ms 到
    A = new(); q = A.q.clone(); A.set_arm_lead(f"{s}:1", ar); A.set_interface("joint", r.tracked_bodies, "none"); A.set_known(K, f"{W}:1"); f0 = 200; g = A.goal(torch.tensor([f0]), K)[0]
    assert torch.allclose(A.q[f0, ar], q[f0 + s, ar]) and torch.equal(A.q[f0, :15], q[f0, :15]); body = kin.forward(A.root_p[:9], A.root_R[:9], A.root_v[:9], A.root_w[:9], A.q[:9], A.qd[:9])[0]; assert torch.allclose(A.body_p[:9], body, atol=1e-5)
    if W - s >= 1:
        assert torch.allclose(g[15:44][ar], q[f0 + 1 + s, ar])                       # 要跟的那一帧手臂已经到了：必须是真值
    else:
        n = f0 + W; e = q[n, ar] + (1 + s - W) * (q[n, ar] - q[n - 1, ar]); assert torch.allclose(g[15:44][ar], torch.minimum(torch.maximum(e, kin.q_lo[ar]), kin.q_hi[ar]), atol=1e-5)
    assert abs(g[-1] - (K + 1 - W + s) / K) < 1e-6
    # 把原动作里最新一帧（f0+W）之后的内容全改掉，策略看到的必须一点不变
    C = new(); C.q[f0 + W + 1:] += 0.5; C.root_p[f0 + W + 1:] += 1.0; C.qd[f0 + W:] = 9.0; C.root_v[f0 + W:] = 9.0; C.root_v_local[f0 + W:] = 9.0; C.root_w_local[f0 + W:] = 9.0; C.set_arm_lead(f"{s}:1", ar); C.set_interface("joint", r.tracked_bodies, "none"); C.set_known(K, f"{W}:1"); h = C.goal(torch.tensor([f0]), K)[0]; assert torch.allclose(g, h, atol=1e-5), (W, s, (g - h).abs().max())
print("OK")
'''


@pytest.mark.skipif(not X, reason="没有给 PARTY_IMPROVED")
def test_patch():
    r = subprocess.run([sys.executable, "-c", CODE, ROOT, os.path.join(ROOT, "exam_real")], env={**os.environ, "PYTHONPATH": os.path.join(X, "src")}, capture_output=True, text=True); assert "OK" in r.stdout, r.stdout[-500:] + r.stderr[-2500:]
