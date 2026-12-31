"""官方 PartyMimic 策略（看未来 10 帧）改成只要前 W 帧真实参考，其余匀速外推。策略的参数不变，不用重训。

原版导出的模型要参考帧 f..f+K+1（K = 10，再多一帧算速度），总缓冲 = 最大步数 K × 20 ms + 容错。
这里只输入 f..f+W（步数 −1..W−1），缓冲 = (W − 1) × 20 ms + 容错：W = 4 时 60 + 15 = 75 ms，W = 3 时 55，W = 2 时 35。
后面的帧在图里补：关节、根位置按最后两帧的速度外推，根朝向按最后一步的转动继续转。然后照原版的公式算目标，所以第 W 帧的速度就是后向差分。

    cd <partymimic> && PYTHONPATH=src:tools .venv/bin/python <本仓库>/integration/partymimic/short_lookahead.py checkpoints/g1_mlp.pt out/g1_w4.onnx --frames 4 --motions <任意几段 npz 的目录>
会写出 .onnx、.yaml（sim2real 的部署配置，步数已改成 −1..W−1）、.check.npz（一组输入输出），并核对：给足真实帧时和官方策略一致；ONNX 和 PyTorch 一致。
"""
import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn

DT = 0.02


def qmul(a, b):
    aw, ax, ay, az = a.unbind(-1); bw, bx, by, bz = b.unbind(-1)
    return torch.stack((aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw), -1)


def extend(jp, rr, n):
    """jp (..., W+1, J)、rr (..., W+1, 7)（位置 + wxyz）→ 各补上 n 帧。四元数正负号先统一。"""
    p, q = rr[..., :3], rr[..., 3:]; a, b = q[..., -2, :], q[..., -1, :]; b = b * torch.where((a * b).sum(-1, keepdim=True) < 0, -1.0, 1.0)
    step = qmul(b, a * torch.tensor([1.0, -1.0, -1.0, -1.0], dtype=q.dtype, device=q.device))              # 世界系里最后一步转了多少
    P, Q, J, x = [p], [q], [jp], q[..., -1, :]
    for k in range(1, n + 1):
        x = qmul(step, x); x = x / x.norm(dim=-1, keepdim=True)
        P.append((p[..., -1, :] + k * (p[..., -1, :] - p[..., -2, :])).unsqueeze(-2)); Q.append(x.unsqueeze(-2)); J.append((jp[..., -1, :] + k * (jp[..., -1, :] - jp[..., -2, :])).unsqueeze(-2))
    return torch.cat(J, -2), torch.cat((torch.cat(P, -2), torch.cat(Q, -2)), -1)


class ShortLookahead(nn.Module):
    """dep：官方 export_deploy_onnx.DeployBlink。lo / hi：关节限位，外推出来的关节角不越过它。"""

    def __init__(self, dep, W, lo, hi):
        super().__init__(); self.dep, self.W = dep, W; self.register_buffer("lo", lo); self.register_buffer("hi", hi)

    def full(self, ref_joint_pos, ref_root):
        W, K, J = self.W, self.dep.K, self.dep.J; jp, rr = extend(ref_joint_pos.view(W + 1, J), ref_root.view(W + 1, 7), K + 1 - W)
        jp = torch.cat((jp[: W + 1], torch.minimum(torch.maximum(jp[W + 1:], self.lo), self.hi)), 0)
        return jp.reshape(-1), rr.reshape(-1)

    def forward(self, proprio, root_quat_hist, ref_joint_pos, ref_root):
        full = self.full(ref_joint_pos, ref_root)
        if not self.dep.__dict__.get("own_known"):
            return self.dep(proprio, root_quat_hist, *full)
        d = self.dep; goal = torch.cat((d.goal(*full), full[0].new_full((1, 1), (d.K + 1 - self.W) / d.K)), -1)        # 练过已知帧数可变的策略（T7）：再告诉它缺多少
        return d.pi(d.obs(proprio, root_quat_hist, *full), goal).reshape(d.J)


def load(E, path):
    """官方的 E.load；T7 这类策略（known_future）的目标多一个数，官方工具不认识，这里补上"""
    ck = torch.load(path, map_location="cpu", weights_only=True); n = ck["pi"]["goal_norm.mean"].numel()
    if ck["args"].get("arm_lead"):
        raise SystemExit("手臂提前的策略（T8）还不能导出")
    if not ck["args"].get("known_future"):
        return E.load(path)
    P = E.Policy
    try:
        E.Policy = lambda o, g, *k, **kw: P(o, n, *k, **kw); return E.load(path)
    finally:
        E.Policy = P


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ckpt"); ap.add_argument("out"); ap.add_argument("--frames", type=int, default=4); ap.add_argument("--motions", required=True); a = ap.parse_args(); W = a.frames
    import numpy as np, onnxruntime as ort, yaml
    import partymimic.buffer                                                    # noqa: F401  先导入它，避免循环导入
    import export_deploy_onnx as E
    from deploy_yaml import build_blink, build_blink_robot
    E.networks.AMP_DTYPE = None; pi, args = load(E, a.ckpt); S = E.SPEC; own = bool(args.get("known_future")); J, K, H = len(S.joint_names), args["goal_frames"], args["hist"]
    if args.get("interface", "joint") != "joint" or not 2 <= W <= K + 1:
        raise SystemExit("只支持关节接口；--frames 在 2 到 K+1 之间")
    kin = E.Kinematics(S, "cpu"); files = sorted(Path(a.motions).glob("*.npz"))[:8]; motion = E.MotionLib([str(f) for f in files], kin, "cpu", E.load_npz); motion.set_interface("joint", S.tracked_bodies, args.get("obs_err", "none"))
    dep = E.DeployBlink(pi, H, K, J, args.get("obs_err", "none"), kin, motion.kp, S.default_joint_pos_list()).eval()
    import mujoco
    m = mujoco.MjModel.from_xml_path(str(S.mjcf_path)); r = torch.tensor(np.array([m.joint(n).range for n in S.joint_names]), dtype=torch.float32); dep.own_known = own; net = ShortLookahead(dep, W, r[:, 0], r[:, 1]).eval()
    if own:
        motion.set_known(K, f"{W}:1")
    g = torch.Generator().manual_seed(0); cut = lambda x, n: x.view(K + 2, -1)[:n].reshape(-1); e_same = d_max = 0.0; first = None
    with torch.no_grad():
        for i in range(40):
            c = i % len(motion.names); f = int(motion.clip_start[c]) + 1 + (37 * i) % max(int(motion.clip_len[c]) - K - 3, 1); jp, rr = E.window(motion, f, K); prop = torch.randn(H * E.P, generator=g) * 0.3
            rq = torch.nn.functional.normalize(torch.randn(H, 4, generator=g), dim=-1); rq = torch.cat((rq, rr.view(K + 2, 7)[0, 3:].expand(H, 4)), -1).reshape(-1)
            x = pi(dep.obs(prop, rq, jp, rr), motion.goal(torch.tensor([f]), K)).reshape(-1) if own else dep(prop, rq, jp, rr); allf = net if own else ShortLookahead(dep, K + 1, r[:, 0], r[:, 1]); e_same = max(e_same, (allf(prop, rq, *((cut(jp, W + 1), cut(rr, W + 1)) if own else (jp, rr))) - x).abs().max().item())      # 全给真实帧必须和官方一样；T7 则和训练时同一档的目标一样
            y = net(prop, rq, cut(jp, W + 1), cut(rr, W + 1)); d_max = max(d_max, (y - x).abs().max().item()); first = first or (prop, rq, cut(jp, W + 1), cut(rr, W + 1))
        out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True); names = ["proprio", "root_quat_hist", "ref_joint_pos", "ref_root"]
        torch.onnx.export(net, first, str(out), input_names=names, output_names=["action"], opset_version=17, dynamo=False); y = net(*first).numpy()
    s = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"]); o = s.run(None, {n: x.numpy() for n, x in zip(names, first)})[0]; np.savez(out.with_suffix(".check.npz"), **{n: x.numpy() for n, x in zip(names, first)}, action=y)
    cfg = build_blink(out.name, K) if S.name in ("g1", "g1mj") else build_blink_robot(out.name, K, S); steps = list(range(-1, W)); cfg["motion"]["future_steps"] = steps
    for n in ("ref_joint_pos", "ref_root"):
        cfg["observation"][n][n]["future_steps"] = steps
    out.with_suffix(".yaml").write_text(yaml.safe_dump(cfg, sort_keys=False)); res = dict(onnx=str(out), real_frames=W, future_steps=steps, lookahead_ms=(W - 1) * 20, same_as_official_with_all_frames=e_same, onnx_vs_torch=float(np.abs(o - y).max()), action_change_from_extrapolation_max=d_max)
    print(json.dumps(res)); assert e_same < 1e-5 and res["onnx_vs_torch"] < 1e-3


if __name__ == "__main__":
    main()
