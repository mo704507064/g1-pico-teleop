"""评估预测器：按顺序回放验证集，在带噪观测上预测，与真值比较。

python -m qlead.evaluate --ckpt runs/qlead/best.pt --data <验证集> --mjcf <G1 MJCF> --leads 0.02 0.04

对每个提前量 L，比较三种输出在 t 时刻与真值 q(t) 的差距：
  hold   ：不预测，直接用 t − L 的观测（等价于参考延迟 L）
  linear ：用最近 40 ms 的观测做线性外推
  model  ：预测器
指标：关节误差、连杆位置误差（给了 MJCF 才有）、幅度比（预测位移对真实位移的回归斜率，1 = 幅度足够）、
      剩余延迟（输出与真值在时间上最匹配的偏移；hold 等于 L，完全补偿等于 0）、
      抖动比（输出的二阶差分 / 真值的二阶差分）。
"""
import argparse
import time

import numpy as np

from .dataset import AugConfig, add_noise
from .make_library import lead_motion
from .motionlib import MotionLib
from .runtime import LeadPredictor


def _linear(lib_obs, i, lead):
    T = lib_obs.len[i]
    t = np.arange(T) * lib_obs.dt - lead
    mid = np.full(T, i)
    q0, q1 = lib_obs.at(mid, t[:, None] - 0.04)[:, 0], lib_obs.at(mid, t[:, None])[:, 0]
    out = q1 + (q1 - q0) * (lead / 0.04)
    out[:, 3:7] = q1[:, 3:7]
    return out


def _residual_lag(lib, i, out, sel, grid):
    T = lib.len[i]
    t = np.arange(T) * lib.dt
    errs = [np.abs(out[sel, 7:] - lib.at(np.full(T, i), (t - tau)[:, None])[sel, 0, 7:]).mean() for tau in grid]
    return np.array(errs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True); ap.add_argument("--data", required=True, nargs="+"); ap.add_argument("--mjcf", default=None)
    ap.add_argument("--leads", type=float, nargs="+", default=[0.02, 0.04])
    ap.add_argument("--noise_joint", type=float, default=0.005); ap.add_argument("--noise_pos", type=float, default=0.0015)
    ap.add_argument("--noise_rot_deg", type=float, default=0.25)
    ap.add_argument("--fast_q", type=float, default=0.75, help="每条动作里“最快关节速度”排在该分位数以上的帧算“快动作”")
    ap.add_argument("--max_motions", type=int, default=None); ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    pred = LeadPredictor.load(a.ckpt, a.device)
    lib = MotionLib.from_any4hdmi(a.data, a.max_motions)
    noise = AugConfig(joint_white=(a.noise_joint,) * 2, root_pos_white=(a.noise_pos,) * 2,
                      root_rot_white_deg=(a.noise_rot_deg,) * 2) if a.noise_joint > 0 else None
    fk = None
    if a.mjcf:
        import torch
        from pico2g1.robot_fk import TorchFK, load_kinematic_model
        from .features import quat_to_mat
        tfk = TorchFK(load_kinematic_model(a.mjcf))
        fk = lambda q: tfk(torch.tensor(q[:, :3], dtype=torch.float32), torch.tensor(quat_to_mat(q[:, 3:7]), dtype=torch.float32),
                           torch.tensor(q[:, 7:], dtype=torch.float32)).numpy()
    skip = 15
    print(f"motions {len(lib.len)}, {lib.duration().sum() / 60:.1f} min, noise joint {a.noise_joint} rad")
    for lead in a.leads:
        rng = np.random.default_rng(0)
        acc = {k: dict(je=[], le=[], fast=[], num=0.0, den=0.0, jit=[], lag=[]) for k in ("hold", "linear", "model")}
        grid = np.arange(-0.02, lead + 0.0201, 0.005)
        jit_true = []
        for i in range(len(lib.len)):
            truth = lib.motion(i)
            obs_m = add_noise(truth[None], rng, noise)[0] if noise is not None else truth
            obs_lib = MotionLib([obs_m], lib.dt)
            T = lib.len[i]
            hold = obs_lib.at(np.zeros(T, int), (np.arange(T) * lib.dt - lead)[:, None])[:, 0]
            lin = _linear(obs_lib, 0, lead)
            t = np.arange(T) * lib.dt
            grid_h = (t - lead)[:, None] - 0.02 * np.arange(pred.meta["hist"] - 1, -1, -1)[None]
            mod = pred.predict_batch(obs_lib.at(np.zeros(T, int), grid_h), lead)
            v = np.abs(np.gradient(truth[:, 7:], lib.dt, axis=0)).max(1)
            fast = v > np.quantile(v, a.fast_q)
            past = lib.at(np.full(T, i), (t - lead)[:, None])[:, 0]
            d_true = (truth - past)[skip:, 7:]
            jit_true.append(np.abs(np.diff(truth[skip:, 7:], 2, axis=0)).mean())
            xt = fk(truth) if fk else None
            for k, out in (("hold", hold), ("linear", lin), ("model", mod)):
                A = acc[k]
                A["je"].append(np.abs(out[skip:, 7:] - truth[skip:, 7:]).mean(1)); A["fast"].append(fast[skip:])
                if fk:
                    A["le"].append(np.linalg.norm(fk(out) - xt, axis=-1).mean(1)[skip:])
                d_out = (out - past)[skip:, 7:]
                m = fast[skip:]
                A["num"] += (d_out[m] * d_true[m]).sum(); A["den"] += (d_true[m] ** 2).sum()
                A["jit"].append(np.abs(np.diff(out[skip:, 7:], 2, axis=0)).mean())
                sel = np.zeros(T, bool); sel[skip:] = fast[skip:]
                A["lag"].append(_residual_lag(lib, i, out, sel, grid) * sel.sum())
        print(f"\n== lead {lead * 1000:.0f} ms ==  (fast frames: {100 * np.concatenate(acc['hold']['fast']).mean():.0f}%)")
        print(f"{'':8s} {'joint deg':>10s} {'fast deg':>9s} {'link mm':>8s} {'fast mm':>8s} {'gain':>6s} {'lag ms':>7s} {'jitter':>7s}")
        for k, A in acc.items():
            je, f = np.degrees(np.concatenate(A["je"])), np.concatenate(A["fast"])
            le = np.concatenate(A["le"]) * 1000 if A["le"] else np.full(len(je), np.nan)
            lag = grid[np.argmin(np.sum(A["lag"], 0))] * 1000
            print(f"{k:8s} {je.mean():10.2f} {je[f].mean():9.2f} {le.mean():8.1f} {le[f].mean():8.1f} "
                  f"{A['num'] / max(A['den'], 1e-12):6.2f} {lag:7.0f} {np.mean(A['jit']) / np.mean(jit_true):7.2f}")
    q = lib.motion(0)[: pred.meta["hist"]][None]
    ts = []
    for _ in range(300):
        t0 = time.perf_counter(); pred.predict_batch(q, a.leads[0]); ts.append(time.perf_counter() - t0)
    ts = np.array(ts[20:]) * 1000
    print(f"\ninference (batch 1, {a.device}): mean {ts.mean():.2f} ms, p99 {np.percentile(ts, 99):.2f} ms")


if __name__ == "__main__":
    main()
