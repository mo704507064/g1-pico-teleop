"""训练。python -m pico2g1.train --data pairs/train --val pairs/val --mjcf g1_29dof.xml --out runs/p2g"""
import argparse
import dataclasses
import json
import os
import time

import numpy as np
import torch

from .dataset import AugConfig, PairData
from .features import feature_dim
from .model import Pico2G1
from .robot_fk import TorchFK, load_kinematic_model, rot6d_to_mat


def huber(e, d):
    a = e.abs()
    return torch.where(a < d, 0.5 * a * a / d, a - 0.5 * d)


def losses(model, fk, batch, w):
    xA, yA, xB, yB = batch
    x, y = torch.cat([xA, xB]), torch.cat([yA, yB])
    p = model(x)
    L = {}
    L["joint"] = huber(p[:, 9:] - y[:, 9:], 0.05).mean()
    L["root"] = huber(p[:, :3] - y[:, :3], 0.01).mean()
    Rp, Rt = rot6d_to_mat(p[:, 3:9]), rot6d_to_mat(y[:, 3:9])
    L["rot"] = (Rp - Rt).flatten(1).norm(dim=-1).mean()
    if fk is not None:
        bp, bt = fk(p[:, :3], Rp, p[:, 9:]), fk(y[:, :3], Rt, y[:, 9:])
        L["link"] = (bp - bt).norm(dim=-1).mean()
    pA, pB = p.chunk(2)
    L["vel"] = ((pB - pA)[:, 9:] - (yB - yA)[:, 9:]).abs().mean() + ((pB - pA)[:, 2] - (yB - yA)[:, 2]).abs().mean()
    return sum(w[k] * v for k, v in L.items()), L, p, y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--val", default=None)
    ap.add_argument("--mjcf", default=None, help="机器人 MJCF；给了才有连杆位置损失（建议给）")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=30000); ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--K", type=int, default=8, help="输入的样本数（含最新）；越多越平滑")
    ap.add_argument("--d", type=int, default=512); ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--eval_every", type=int, default=1000); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--w_vel", type=float, default=5.0, help="相邻帧一致性的权重：越大输出越平滑")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(a.seed); torch.manual_seed(a.seed)
    aug = AugConfig()
    tr = PairData(a.data, a.K, aug)
    va = PairData(a.val, a.K, aug, s=tr.s) if a.val else None
    fk = TorchFK(load_kinematic_model(a.mjcf)).to(a.device) if a.mjcf else None
    if fk is not None:
        assert fk.nj == tr.nj, f"MJCF 关节数 {fk.nj} 与数据 {tr.nj} 不一致"
    d_in, d_out = feature_dim(a.K), 9 + tr.nj
    model = Pico2G1(d_in, d_out, a.d, a.layers).to(a.device)
    xs, ys = [], []
    for _ in range(20):
        _, _, x, y = tr.sample(1024, rng); xs.append(x); ys.append(y)
    xs, ys = np.concatenate(xs), np.concatenate(ys)
    model.x_mean.copy_(torch.tensor(xs.mean(0))); model.x_std.copy_(torch.tensor(xs.std(0) + 1e-3))
    model.y_mean.copy_(torch.tensor(ys.mean(0))); model.y_std.copy_(torch.tensor(ys.std(0) + 1e-3))
    w = dict(joint=1.0, root=2.0, rot=1.0, link=5.0, vel=a.w_vel)
    meta = dict(version="0.1", K=a.K, d=a.d, layers=a.layers, d_in=d_in, d_out=d_out, s=tr.s, names=tr.names,
                idx=list(tr.idx), nj=tr.nj, aug=dataclasses.asdict(aug), weights=w,
                joint_range=fk.joint_range.tolist() if fk is not None else None)
    print(f"train samples {len(tr.valid)}, segments {len(tr.starts)}, scale s = {tr.s:.4f}, d_in {d_in}, d_out {d_out}, "
          f"params {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=0.05)
    to = lambda b: [torch.from_numpy(v).to(a.device) for v in b]
    best, t0 = 1e9, time.time()
    for step in range(1, a.steps + 1):
        loss, L, _, _ = losses(model, fk, to(tr.sample(a.batch, rng)), w)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
        if step % a.eval_every == 0 or step == a.steps:
            msg = f"[{step}] {time.time() - t0:.0f}s loss {float(loss):.4f} " + " ".join(f"{k}={float(v):.4f}" for k, v in L.items())
            if va is not None:
                model.eval()
                vr = np.random.default_rng(123)
                with torch.no_grad():
                    _, Lv, p, y = losses(model, fk, to(va.sample(4096, vr, stride=1)), w)
                model.train()
                jd = float(np.degrees(float((p[:, 9:] - y[:, 9:]).abs().mean())))
                score = float(Lv.get("link", Lv["joint"]))
                msg += f" | val joint {jd:.2f} deg" + (f", link {1000 * float(Lv['link']):.1f} mm" if "link" in Lv else "")
                if score < best:
                    best = score
                    torch.save(dict(model=model.state_dict(), meta=meta), f"{a.out}/best.pt")
            print(msg, flush=True)
    torch.save(dict(model=model.state_dict(), meta=meta), f"{a.out}/last.pt")
    json.dump(meta, open(f"{a.out}/meta.json", "w"))


if __name__ == "__main__":
    main()
