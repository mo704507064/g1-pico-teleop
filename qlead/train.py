"""训练预测器。python -m qlead.train --data <any4hdmi 数据集根目录> --val <验证集> --mjcf <G1 MJCF> --out runs/qlead"""
import argparse
import dataclasses
import json
import os
import time

import numpy as np
import torch

from pico2g1.model import Pico2G1
from pico2g1.robot_fk import TorchFK, load_kinematic_model, rot6d_to_mat

from .dataset import AugConfig, LeadData
from .features import HIST, HORIZONS, feature_dim, target_dim
from .motionlib import MotionLib


def huber(e, d):
    a = e.abs()
    return torch.where(a < d, 0.5 * a * a / d, a - 0.5 * d)


def wmean(e, w):
    """e (B, ...)，w (B,) → 按样本加权平均。"""
    return (e.reshape(len(w), -1).mean(1) * w).sum() / w.sum()


def split_pose(p):
    return p[..., :3], p[..., 3:12].reshape(p.shape[:-1] + (3, 3)), p[..., 12:]


def window_loss(model, fk, b, a):
    nh = len(HORIZONS)
    B = b["x"].shape[0]
    y = model(b["x"]).view(B, nh, -1)
    pn, Rn, qn = split_pose(b["now_obs"])
    pt, Rt, qt = split_pose(b["fut_true"])
    p = pn[:, None] + b["base_p"] + y[..., :3]
    Rm = Rn[:, None] @ rot6d_to_mat(y[..., 3:9])
    q = qn[:, None] + b["base_j"] + y[..., 9:]
    pc, Rc, qc = split_pose(b["now_true"])
    L = {}
    if fk is not None:
        f = lambda P, RR, Q: fk(P.reshape(-1, 3), RR.reshape(-1, 3, 3), Q.reshape(-1, Q.shape[-1])).view(P.shape[:-1] + (-1, 3))
        xp, xt, xc = f(p, Rm, q), f(pt, Rt, qt), f(pc, Rc, qc)
        d = xt - xc[:, None]                                                  # 真实位移 (B, nh, nb, 3)
        dn = d.norm(dim=-1)
        speed = dn[:, 0].amax(-1) / HORIZONS[0]                               # 最快连杆的速度（m/s）
        w = 1.0 + (speed / 1.5).clamp(max=3.0)                                # 快动作加权
        e = xp - xt
        L["link"] = wmean(e.norm(dim=-1), w)
        along = (e * d / dn.clamp(min=1e-4)[..., None]).sum(-1)               # 沿真实运动方向的误差：< 0 是落后
        h = torch.tensor(HORIZONS, device=y.device).view(1, nh, 1)
        gate = (dn / (0.5 * h)).clamp(max=1.0)                                # 慢动作时方向不可靠，不加偏置
        pin = a.lead_q * (-along).clamp(min=0) + (1 - a.lead_q) * along.clamp(min=0)
        L["lead"] = wmean(pin * gate, w)
    else:
        w = torch.ones(B, device=y.device)
        dq = qt - qc[:, None]
        e = q - qt
        along = e * torch.sign(dq)
        L["lead"] = (a.lead_q * (-along).clamp(min=0) + (1 - a.lead_q) * along.clamp(min=0)).mean()
    L["joint"] = wmean(huber(q - qt, 0.03), w)
    L["root"] = wmean(huber(p - pt, 0.01), w)
    L["rot"] = wmean((Rm - Rt).flatten(-2).norm(dim=-1), w)
    return L, q, p[..., 2]


def total_loss(model, fk, batch, a):
    LA, qA, zA = window_loss(model, fk, batch["A"], a)
    LB, qB, zB = window_loss(model, fk, batch["B"], a)
    L = {k: 0.5 * (LA[k] + LB[k]) for k in LB}
    # A 在 t−20 ms 做的 +40/+60/+80 预测，与 B 在 t 做的 +20/+40/+60 预测指向同一时刻，应当一致
    L["cons"] = (qA[:, 1:] - qB[:, :-1]).abs().mean() + (zA[:, 1:] - zB[:, :-1]).abs().mean()
    wts = dict(joint=1.0, root=2.0, rot=1.0, link=5.0, lead=a.w_lead, cons=a.w_cons)
    return sum(wts[k] * v for k, v in L.items()), L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, nargs="+", help="any4hdmi 数据集根目录（含 manifest.json），可以给多个")
    ap.add_argument("--val", default=None, nargs="+"); ap.add_argument("--mjcf", default=None, help="机器人 MJCF；给了才有连杆位置损失（建议给）")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=30000); ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--d", type=int, default=512); ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lead_q", type=float, default=0.8, help="落后的惩罚权重 q，超前为 1−q；0.5 = 对称")
    ap.add_argument("--w_lead", type=float, default=5.0); ap.add_argument("--w_cons", type=float, default=2.0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--eval_every", type=int, default=1000); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_motions", type=int, default=None, help="每个数据集最多随机取多少条动作")
    ap.add_argument("--no_base", action="store_true", help="不用线性外推基线，网络直接输出相对当前观测的变化量")
    ap.add_argument("--init", default=None, help="从已有检查点继续训练（例如换成真机录的数据微调）")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(a.seed); torch.manual_seed(a.seed)
    aug = AugConfig()
    tr = LeadData(MotionLib.from_any4hdmi(a.data, a.max_motions), aug, not a.no_base)
    va = LeadData(MotionLib.from_any4hdmi(a.val), aug, not a.no_base) if a.val else None
    nj = tr.lib.nj
    fk = TorchFK(load_kinematic_model(a.mjcf)).to(a.device) if a.mjcf else None
    if fk is not None:
        assert fk.nj == nj, f"MJCF 关节数 {fk.nj} 与数据 {nj} 不一致"
    d_in, d_out = feature_dim(nj), target_dim(nj)
    model = Pico2G1(d_in, d_out, a.d, a.layers).to(a.device)
    xs, ys = [], []
    for _ in range(20):
        b = tr.sample(1024, rng); xs.append(b["B"]["x"]); ys.append(b["B"]["y"])
    xs, ys = np.concatenate(xs), np.concatenate(ys)
    model.x_mean.copy_(torch.tensor(xs.mean(0))); model.x_std.copy_(torch.tensor(xs.std(0) + 1e-3))
    model.y_mean.copy_(torch.tensor(ys.mean(0))); model.y_std.copy_(torch.tensor(ys.std(0) + 1e-3))
    meta = dict(version="0.1", kind="qlead", base=not a.no_base, nj=nj, hist=HIST, horizons=list(HORIZONS), d=a.d, layers=a.layers,
                d_in=d_in, d_out=d_out, aug=dataclasses.asdict(aug), lead_q=a.lead_q, w_lead=a.w_lead, w_cons=a.w_cons)
    print(f"motions {len(tr.lib.len)}, hours {tr.lib.duration().sum() / 3600:.2f}, nj {nj}, d_in {d_in}, d_out {d_out}, "
          f"params {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M", flush=True)
    if a.init:
        ck = torch.load(a.init, map_location="cpu", weights_only=False)
        assert ck["meta"]["d_in"] == d_in and ck["meta"]["d_out"] == d_out, "--init 的检查点与当前数据的维度不一致"
        model.load_state_dict(ck["model"])                       # 输入输出的归一化参数沿用旧检查点的
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=0.05)
    to = lambda b: {w: {k: torch.from_numpy(v).to(a.device) for k, v in d.items()} for w, d in b.items()}
    best, t0 = 1e9, time.time()
    for step in range(1, a.steps + 1):
        loss, L = total_loss(model, fk, to(tr.sample(a.batch, rng)), a)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
        if step % a.eval_every == 0 or step == a.steps:
            msg = f"[{step}] {time.time() - t0:.0f}s loss {loss.item():.4f} " + " ".join(f"{k}={v.item():.4f}" for k, v in L.items())
            if va is not None:
                model.eval()
                with torch.no_grad():
                    _, Lv = total_loss(model, fk, to(va.sample(4096, np.random.default_rng(123))), a)
                model.train()
                score = Lv.get("link", Lv["joint"]).item()
                msg += " | val " + " ".join(f"{k}={v.item():.4f}" for k, v in Lv.items())
                if score < best:
                    best = score
                    torch.save(dict(model=model.state_dict(), meta=meta), f"{a.out}/best.pt")
            print(msg, flush=True)
    torch.save(dict(model=model.state_dict(), meta=meta), f"{a.out}/last.pt")
    if va is None:
        torch.save(dict(model=model.state_dict(), meta=meta), f"{a.out}/best.pt")
    json.dump(meta, open(f"{a.out}/meta.json", "w"))


if __name__ == "__main__":
    main()
