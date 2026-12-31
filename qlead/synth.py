"""合成动作库（any4hdmi 格式），只用于测试流程。关节运动由两类组成：带启停的正弦摆动，和点到点的快速移动
（最小加加速度轨迹 + 停顿），所以数据里有起动、急停这些预测不了的时刻。"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from pico2g1.robot_fk import load_kinematic_model


def _minjerk(u):
    u = np.clip(u, 0, 1)
    return 10 * u ** 3 - 15 * u ** 4 + 6 * u ** 5


def make_motion(model, seconds, rng, dt=0.02):
    nj = model.njnt - 1
    T = int(seconds / dt)
    t = np.arange(T) * dt
    lo, hi = model.jnt_range[1:, 0], model.jnt_range[1:, 1]
    mid, half = (lo + hi) / 2, (hi - lo) / 2
    q = np.zeros((T, nj))
    for j in range(nj):
        if rng.random() < 0.5:                                   # 带启停的正弦
            env, k, on = np.zeros(T), 0.0, rng.random() < 0.5
            edges = np.cumsum(rng.uniform(0.6, 2.5, 40))
            cur = 1.0 if on else 0.0
            for e in edges:
                nxt = 1.0 - cur
                env += (nxt - cur) * _minjerk((t - e) / 0.15)
                cur = nxt
            env += 1.0 if on else 0.0
            q[:, j] = rng.uniform(0.1, 0.35) * env * np.sin(2 * np.pi * rng.uniform(0.3, 2.5) * t + rng.uniform(0, 6))
        else:                                                    # 点到点移动 + 停顿
            x, cur, tt = np.zeros(T), 0.0, 0.0
            x[:] = cur
            while tt < seconds:
                hold, dur, tgt = rng.uniform(0.2, 1.0), rng.uniform(0.25, 0.6), rng.uniform(-0.45, 0.45)
                s = tt + hold
                x += (tgt - cur) * _minjerk((t - s) / dur)
                cur, tt = tgt, s + dur
            q[:, j] = x
    q = mid + np.clip(q, -0.9, 0.9) * half
    rate = sum(rng.uniform(0.1, 0.5) * np.sin(2 * np.pi * rng.uniform(0.1, 0.8) * t + rng.uniform(0, 6)) for _ in range(3))
    yaw = np.cumsum(rate) * dt + rng.uniform(-3, 3)                # 平滑的转向（rad/s 的角速度积分）
    speed = 0.7 * np.clip(np.sin(2 * np.pi * 0.08 * t + rng.uniform(0, 6)) + 0.3, 0, None)
    xy = np.cumsum(np.stack([np.cos(yaw), np.sin(yaw)], 1) * speed[:, None] * dt, 0)
    z = 0.75 + 0.03 * np.sin(2 * np.pi * 0.8 * t)
    rp = 0.06 * np.sin(2 * np.pi * rng.uniform(0.3, 1.2, 2) * t[:, None] + rng.uniform(0, 6, 2))
    quat = Rotation.from_euler("ZYX", np.stack([yaw, rp[:, 0], rp[:, 1]], 1)).as_quat()[:, [3, 0, 1, 2]]
    return np.concatenate([xy, z[:, None], quat, q], 1).astype(np.float32)


def write_dataset(root, model, n, seconds, seed, mjcf="", dt=0.02):
    root = Path(root)
    (root / "motions").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    for k in range(n):
        np.savez_compressed(root / "motions" / f"synth_{k:04d}.npz", qpos=make_motion(model, seconds, rng, dt))
    man = dict(format_version=2, dataset_name=f"synth-{seed}", mjcf=str(mjcf), motions_subdir="motions", timestep=dt,
               qpos_dim=int(model.nq), qpos_names=[f"q{i}" for i in range(model.nq)], num_motions=n,
               source=dict(kind="synthetic"), total_hours=n * seconds / 3600)
    (root / "manifest.json").write_text(json.dumps(man, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mjcf", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=40); ap.add_argument("--seconds", type=float, default=20)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    write_dataset(a.out, load_kinematic_model(a.mjcf), a.n, a.seconds, a.seed, a.mjcf)
    print("wrote", a.n, "motions to", a.out)
