"""把两个模型导出成 ONNX（在有 torch 的机器上跑一次；G1 上只需要 onnxruntime）。

    PYTHONPATH=<打过 improve.py 的 PartyMimic>/src:<PartyMimic>/tools:<本仓库> python -m g1_live.export_models --retarget rotonet_v7_hand.pt --policy T10.pt --motions <放几段 npz 的文件夹> --out models/

retarget.onnx + retarget.json   重定向网络（输入特征在 motion_core.py 里算）
policy.onnx + policy.json       策略。一个文件覆盖 75 / 55 / 35 / 15 ms 四档：输入 5 帧参考和“已知几帧” known（4 / 3 / 2 / 1），没到的帧在图里匀速外推，和训练时相同
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, ".."), os.path.join(HERE, "..", "integration", "partymimic")]


def check(path, feed, want):
    import onnxruntime as ort
    s = ort.InferenceSession(path, providers=["CPUExecutionProvider"]); o = s.run(None, feed)[0]; e = float(np.abs(o - want).max()); assert e < 1e-3, (path, e); return e


def retarget(path, out):
    from pico2g1 import rotonet as RN
    from pico2g1.model import make_net
    c = torch.load(path, map_location="cpu", weights_only=True); n = int(c["K"]) * RN.F_DIMS[c["feat"]] + c["n_prev"] * RN.N_OUT + 1
    net = make_net(n, RN.N_OUT, c["d"], c["layers"], c.get("arch")); net.load_state_dict(c["state"]); net.eval(); x = torch.randn(1, n) * .3; p = os.path.join(out, "retarget.onnx")
    torch.onnx.export(net, (x,), p, input_names=["x"], output_names=["y"], opset_version=17, dynamo=False)
    with torch.no_grad():
        e = check(p, {"x": x.numpy()}, net(x).numpy())
    json.dump({k: v for k, v in c.items() if k != "state"}, open(os.path.join(out, "retarget.json"), "w"), ensure_ascii=False, indent=1); return e


class AnyKnown(nn.Module):
    """dep：官方 DeployBlink（K = 3）。known 之后的帧按最后两帧匀速外推，再告诉策略缺多少（motion._goal_known 的做法）"""

    def __init__(self, dep, lo, hi):
        super().__init__(); self.dep = dep; self.register_buffer("lo", lo); self.register_buffer("hi", hi)

    def forward(self, proprio, root_quat_hist, ref_joint_pos, ref_root, known):
        import short_lookahead as SL
        K, J = self.dep.K, self.dep.J; jp, rr = ref_joint_pos.view(K + 2, J), ref_root.view(K + 2, 7); q = [rr[0, 3:]]
        for i in range(1, K + 2):                                                      # 四元数正负号统一
            q.append(rr[i, 3:] * torch.where((rr[i, 3:] * q[-1]).sum() < 0, -1.0, 1.0))
        q = torch.stack(q); p = rr[:, :3]; W = known.view(()); a, b = (W - 1).view(1), W.view(1); at = lambda x, i: x.index_select(0, i)
        step = SL.qmul(at(q, b), at(q, a) * torch.tensor([1.0, -1.0, -1.0, -1.0])); x = at(q, b); jo, po, qo = [], [], []
        for k in range(K + 2):
            n = torch.clamp(k - W, min=0); real = n == 0; jk, pk, qk = jp[k: k + 1], p[k: k + 1], q[k: k + 1]
            je = torch.minimum(torch.maximum(at(jp, b) + n * (at(jp, b) - at(jp, a)), self.lo), self.hi); pe = at(p, b) + n * (at(p, b) - at(p, a))
            y = SL.qmul(step, x); y = y / y.norm(dim=-1, keepdim=True); x = torch.where(n > 0, y, x)
            jo.append(torch.where(real, jk, je)); po.append(torch.where(real, pk, pe)); qo.append(torch.where(real, qk, x))
        jf = torch.cat(jo).reshape(-1); rf = torch.cat((torch.cat(po), torch.cat(qo)), -1).reshape(-1); d = self.dep
        goal = d.goal(jf, rf); goal = torch.cat((goal, ((K + 1 - W).to(goal.dtype) / K).view(1, 1)), -1) if d.own_known else goal
        return d.pi(d.obs(proprio, root_quat_hist, jf, rf), goal).reshape(d.J)


def policy(path, motions, out):
    from pathlib import Path

    import mujoco
    import partymimic.buffer                                                     # noqa: F401  先导入它，避免循环导入
    import export_deploy_onnx as E
    import short_lookahead as SL
    from deploy_yaml import build_blink
    E.networks.AMP_DTYPE = None; pi, args = SL.load(E, path); S = E.SPEC; J, K, H = len(S.joint_names), args["goal_frames"], args["hist"]; own = bool(args.get("known_future"))
    assert K == 3 and args.get("interface", "joint") == "joint" and args.get("obs_err", "none") == "none"
    kin = E.Kinematics(S, "cpu"); motion = E.MotionLib([str(f) for f in sorted(Path(motions).glob("*.npz"))[:8]], kin, "cpu", E.load_npz); motion.set_interface("joint", S.tracked_bodies, "none")
    q0 = S.default_joint_pos_list(); dep = E.DeployBlink(pi, H, K, J, "none", kin, motion.kp, q0).eval(); dep.own_known = own; m = mujoco.MjModel.from_xml_path(str(S.mjcf_path)); r = torch.tensor(np.array([m.joint(n).range for n in S.joint_names]), dtype=torch.float32)
    net = AnyKnown(dep, r[:, 0], r[:, 1]).eval(); g = torch.Generator().manual_seed(0); err = 0.0; feeds = []
    with torch.no_grad():
        for i in range(60):
            W = 1 + i % 4; c = i % len(motion.names); f = int(motion.clip_start[c]) + 1 + (37 * i) % max(int(motion.clip_len[c]) - K - 3, 1); jp, rr = E.window(motion, f, K); prop = torch.randn(H * E.P, generator=g) * .3
            rq = torch.nn.functional.normalize(torch.randn(H, 4, generator=g), dim=-1); rq = torch.cat((rq, rr.view(K + 2, 7)[0, 3:].expand(H, 4)), -1).reshape(-1); jz, rz = jp.clone(), rr.clone()
            if W < K + 1:                                                             # 没到的帧填乱数：不许影响结果
                jz.view(K + 2, J)[W + 1:] = 9.0; rz.view(K + 2, 7)[W + 1:] = 9.0
            if own:
                motion.set_known(K, f"{W}:1"); want = pi(dep.obs(prop, rq, jp, rr), motion.goal(torch.tensor([f]), K)).reshape(-1)
            else:
                want = SL.ShortLookahead(dep, W, r[:, 0], r[:, 1])(prop, rq, jp.view(K + 2, J)[: W + 1].reshape(-1), rr.view(K + 2, 7)[: W + 1].reshape(-1)) if W > 1 else None
            y = net(prop, rq, jz, rz, torch.tensor([W])); err = max(err, float((y - want).abs().max()) if want is not None else 0.0); feeds.append(((prop, rq, jz, rz, torch.tensor([W])), y))
        names = ["proprio", "root_quat_hist", "ref_joint_pos", "ref_root", "known"]; p = os.path.join(out, "policy.onnx"); torch.onnx.export(net, feeds[0][0], p, input_names=names, output_names=["action"], opset_version=17, dynamo=False)
    e = max(check(p, {n: x.numpy() for n, x in zip(names, a)}, y.numpy()) for a, y in feeds[:16]); assert err < 1e-4, err
    c = build_blink("policy.onnx", K); from mjlab.asset_zoo.robots.unitree_g1.g1_constants import G1_ARTICULATION as GA                  # noqa: E702
    import re
    full = lambda d: [next(float(v) for k, v in d.items() if re.fullmatch(k, n)) for n in S.joint_names]; act = lambda at: [next(float(getattr(x, at)) for x in GA.actuators for k in x.target_names_expr if re.fullmatch(k, n)) for n in S.joint_names]
    json.dump(dict(joints=list(S.joint_names), default=list(map(float, q0)), action_scale=full(c["action_scale"]), kp=full(c["joint_kp"]), kd=full(c["joint_kd"]), effort=act("effort_limit"), armature=act("armature"), lower=r[:, 0].tolist(), upper=r[:, 1].tolist(), hist=H, frames=K + 2,
                   iteration=int(torch.load(path, map_location="cpu", weights_only=True)["iteration"]), known_future=args.get("known_future") or ""), open(os.path.join(out, "policy.json"), "w"), ensure_ascii=False, indent=1)
    return err, e


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("--retarget", required=True); ap.add_argument("--policy", required=True); ap.add_argument("--motions", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); print("重定向网络：ONNX 和 PyTorch 最大差", retarget(a.retarget, a.out)); print("策略：和训练时的目标最大差、ONNX 和 PyTorch 最大差", policy(a.policy, a.motions, a.out))
