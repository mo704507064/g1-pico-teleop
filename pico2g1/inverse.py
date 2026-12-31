"""从机器人姿态反推人体 17 点，给“只有机器人姿态”的数据集补上人体那一侧，做成和 BONES-SEED 同样格式的配对。

为什么要这样做：训练重定向网络（rotonet）需要“人体点 → 机器人姿态”成对的数据。BONES-SEED 两边都有；
策略训练用的其他数据集（LAFAN、100STYLE、地面、极限动作、真实 PICO 等，any4hdmi 格式）只存了机器人的 qpos。

做法（两步）：

    # 1. 用 BONES-SEED 的配对训练反方向的小网络：机器人姿态 → 人体 17 点
    python -m pico2g1.inverse train --pairs ~/roto_pairs --mjcf g1_retarget.xml --out inverse.pt --device cuda

    # 2. 用它给其他数据集的每一帧生成人体点，写成配对
    python -m pico2g1.inverse apply --model inverse.pt --out ~/roto_pairs_other \\
        --dataset PKG/datasets/lafan --dataset PKG/datasets/amass-hard:views/train_dynamic.txt ...

网络的输入不含朝向和水平位置：根的高度、重力方向在根坐标系里的分量（等价于俯仰和侧倾）、29 个关节角。
输出是 17 个点在机器人根坐标系里的位置（人体尺度，原点是 根位置 / s），所以机器人怎么转、躺着还是站着都有定义。
生成的人体点以“站立时脚踝的高度”为 0（和配对数据里 ground_z 的含义一致），所以生成的配对 ground_z = 0。

要清楚的局限：生成的人体点不是真人数据。BONES-SEED 里没有的机器人姿态，反推只是外推；apply 会报每个数据集里
“超出 BONES-SEED 姿态范围”的帧占多少，作为外推程度的提示。
"""
import argparse
import glob
import json
import os
import time

import numpy as np
import torch

from . import rotonet as RN
from .model import Pico2G1

N_IN, N_PTS = 1 + 3 + 29, len(RN.ANAT)
SEG_IDX = np.array([[RN.A[a], RN.A[b]] for a, b in RN.SEGS])


def robot_features(q):
    """qpos (N, 36) → 特征 (N, 33) 和根的旋转矩阵 (N, 3, 3)。"""
    q = np.asarray(q, np.float64)
    R = RN.quat_to_mat(q[:, 3:7])
    return np.concatenate([q[:, 2:3], R[:, 2, :], q[:, 7:]], 1), R        # R 的第三行 = 重力反方向在根坐标系里的分量


def encode_points(P, q, R, scale, ground_z):
    """人体点 (N, 17, 3) → 根坐标系里的位置 (N, 51)。ground_z：标量或 (N,)。"""
    g = np.zeros((len(P), 1, 3)); g[:, 0, 2] = ground_z
    rel = np.asarray(P, np.float64) - g - np.asarray(q, np.float64)[:, None, :3] / scale
    return np.einsum("nji,nkj->nki", R, rel).reshape(len(P), -1)


def decode_points(y, q, R, scale):
    """encode_points 的逆：得到世界系里的人体点（站立时脚踝的高度为 0）。"""
    return np.asarray(q, np.float64)[:, None, :3] / scale + np.einsum("nij,nkj->nki", R, np.asarray(y, np.float64).reshape(len(y), N_PTS, 3))


class FrameSampler:
    """从配对里随机取单帧：每批取若干段，每段取若干个时刻，两边插值到同一时刻。"""

    def __init__(self, pairs, seed=0, per_clip=32):
        self.pairs, self.rng, self.per_clip = pairs, np.random.default_rng(seed), per_clip
        self.lo = np.array([max(p["t_h"][0], p["t_r"][0]) for p in pairs]); self.hi = np.array([min(p["t_h"][-1], p["t_r"][-1]) for p in pairs])
        self.w = (self.hi - self.lo) / (self.hi - self.lo).sum()

    def batch(self, B):
        n = max(1, B // self.per_clip)
        X, Y = [], []
        for c in self.rng.choice(len(self.pairs), n, p=self.w):
            p = self.pairs[c]
            t = self.rng.uniform(self.lo[c], self.hi[c], self.per_clip)
            q = RN.interp_qpos(p["t_r"], p["qpos"], t); P = RN.interp_points(p["t_h"], p["P"], t)
            x, R = robot_features(q)
            X.append(x); Y.append(encode_points(P, q, R, p["scale"], p["ground_z"]))
        return np.concatenate(X), np.concatenate(Y)


def fit_inverse(pairs, steps=20000, batch=2048, lr=1e-3, d=512, layers=3, seed=0, device="cpu", w_len=10.0, joint_names=None, printer=print, log_every=1000):
    torch.manual_seed(seed)
    S = FrameSampler(pairs, seed)
    dev = torch.device(device)
    net = Pico2G1(N_IN, N_PTS * 3, d, layers).to(dev)
    T = lambda a: torch.as_tensor(a, dtype=torch.float32, device=dev)
    X0, Y0 = S.batch(64000)
    with torch.no_grad():
        net.x_mean.copy_(T(X0.mean(0))); net.x_std.copy_(T(X0.std(0) + 1e-3))
        net.y_mean.copy_(T(Y0.mean(0))); net.y_std.copy_(T(Y0.std(0) + 1e-3))
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=min(0.5, max(0.05, 3.0 / steps)))
    seg = torch.as_tensor(SEG_IDX, device=dev)
    length = lambda y: (y.view(-1, N_PTS, 3)[:, seg[:, 1]] - y.view(-1, N_PTS, 3)[:, seg[:, 0]]).norm(dim=-1)
    t0 = time.time()
    for it in range(steps):
        x, y = S.batch(batch); x, y = T(x), T(y)
        out = net(x)
        l_pos = ((out - y) ** 2).sum(-1).view(len(x), -1).mean() / N_PTS            # 每个点的位置误差平方（米²）
        l_len = ((length(out) - length(y)) ** 2).mean()                             # 骨长
        loss = (((out - y) / net.y_std) ** 2).mean() + 400.0 * l_pos + 400.0 * w_len * l_len
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0); opt.step(); sched.step()
        if log_every and (it % log_every == 0 or it == steps - 1):
            printer(f"step {it:6d}  loss {loss.item():.4f}  point rms {1000 * (l_pos.item() * 3 / 3) ** 0.5:.1f} mm  bone length rms {1000 * l_len.item() ** 0.5:.1f} mm  {time.time() - t0:.0f}s")
    scales = np.array([p["scale"] for p in pairs]); legs = np.array([p["leg"] for p in pairs])
    return dict(state={k: v.detach().cpu() for k, v in net.state_dict().items()}, kind="inverse", d=d, layers=layers, scale=float(np.median(scales)), leg=float(np.median(legs)),
                x_lo=np.percentile(X0, 0.1, axis=0), x_hi=np.percentile(X0, 99.9, axis=0), joint_names=list(joint_names) if joint_names is not None else None)


def load_inverse(ck, device="cpu"):
    ck = torch.load(ck, map_location="cpu", weights_only=False) if isinstance(ck, str) else ck
    net = Pico2G1(N_IN, N_PTS * 3, ck["d"], ck["layers"]); net.load_state_dict(ck["state"]); net.eval()
    return ck, net.to(device)


def apply_inverse(ck, net, q, device="cpu", chunk=65536):
    """qpos (T, 36)（关节顺序同训练数据）→ 人体点 (T, 17, 3)，以及每帧是否超出训练数据的姿态范围。"""
    x, R = robot_features(q)
    out = []
    with torch.no_grad():
        for i in range(0, len(x), chunk):
            out.append(net(torch.as_tensor(x[i:i + chunk], dtype=torch.float32, device=device)).cpu().numpy())
    P = decode_points(np.concatenate(out), q, R, ck["scale"])
    outside = ((x < ck["x_lo"] - 0.05) | (x > ck["x_hi"] + 0.05)).any(1)
    return P, outside


def eval_inverse(ck, pairs, n_per_clip=64, seed=0):
    """留出片段上的反推精度：全部点和脚踝的位置误差（均方根，毫米），以及骨长的相对误差。"""
    ck, net = load_inverse(ck)
    rng = np.random.default_rng(seed); err, ank, dl = [], [], []
    ai = [RN.A["l_ankle"], RN.A["r_ankle"]]
    for p in pairs:
        lo, hi = max(p["t_h"][0], p["t_r"][0]), min(p["t_h"][-1], p["t_r"][-1])
        t = rng.uniform(lo, hi, n_per_clip)
        q = RN.interp_qpos(p["t_r"], p["qpos"], t); P = RN.interp_points(p["t_h"], p["P"], t).astype(np.float64); P[..., 2] -= p["ground_z"]
        ck1 = dict(ck); ck1["scale"] = p["scale"]
        Ph, _ = apply_inverse(ck1, net, q)
        e = np.linalg.norm(Ph - P, axis=-1); err.append(e); ank.append(e[:, ai])
        L = lambda X: np.linalg.norm(X[:, SEG_IDX[:, 1]] - X[:, SEG_IDX[:, 0]], axis=-1)
        dl.append(L(Ph) / L(P) - 1)
    rms = lambda a: float(np.sqrt(np.mean(np.concatenate(a) ** 2)))
    return dict(point_rms_mm=1000 * rms(err), ankle_rms_mm=1000 * rms(ank), point_p99_mm=1000 * float(np.percentile(np.concatenate(err), 99)), bone_length_rel_rms=rms(dl), n_clips=len(pairs))


# ---------------------------------------------------------------- any4hdmi 数据集 → 配对

ROOT_NAMES = ["root_tx", "root_ty", "root_tz", "root_qw", "root_qx", "root_qy", "root_qz"]


def qpos_order(manifest_names, joint_names):
    """any4hdmi 清单里的 qpos_names → 取成 [根位置, 根四元数 wxyz, 按 joint_names 排的 29 个关节] 所需的下标。"""
    idx = {n: i for i, n in enumerate(manifest_names)}
    missing = [n for n in ROOT_NAMES + list(joint_names) if n not in idx]
    if missing:
        raise ValueError(f"数据集的 qpos_names 里没有：{missing[:5]}{'…' if len(missing) > 5 else ''}")
    return np.array([idx[n] for n in ROOT_NAMES + list(joint_names)])


def list_motions(root, view=None):
    """数据集目录下的动作文件（相对 motions 目录的路径）。view：清单文件（每行一个相对路径），相对数据集目录。"""
    man = json.load(open(os.path.join(root, "manifest.json"), encoding="utf-8"))
    sub = str(man.get("motions_subdir", "motions")); mroot = os.path.join(root, sub)
    if view:
        rel = []
        for ln in open(os.path.join(root, view), encoding="utf-8"):
            ln = ln.strip()
            if ln:
                rel.append(ln[len(sub) + 1:] if ln.startswith(sub + "/") else ln)
    else:
        rel = sorted(os.path.relpath(f, mroot) for f in glob.glob(os.path.join(mroot, "**", "*.npz"), recursive=True))
    return man, mroot, rel


def convert_dataset(ck, net, root, out_dir, view=None, name=None, device="cpu", min_seconds=0.7, limit=None, printer=print):
    """给一个 any4hdmi 数据集生成配对（每段一个 npz，文件名 <数据集名>__<原路径>.npz）。返回统计。"""
    man, mroot, rel = list_motions(root, view)
    name = name or os.path.basename(os.path.normpath(root))
    dt = float(man["timestep"]) if float(man.get("timestep", 0) or 0) > 0 else 1.0 / float(man["fps"])
    order = qpos_order(man["qpos_names"], ck["joint_names"])
    up = 2 if dt > 1.0 / 45 else 1                                        # 帧率低于 45 的，人体点按两倍帧率生成（和 BONES-SEED 的 60 帧/秒接近）
    os.makedirs(out_dir, exist_ok=True)
    n_ok = n_short = 0; frames = out_frames = 0; hours = 0.0; t0 = time.time()
    with open(os.path.join(out_dir, "summary.jsonl"), "a", encoding="utf-8") as log:
        for r in rel[:limit]:
            q = np.load(os.path.join(mroot, r))["qpos"].astype(np.float64)[:, order]
            q[:, 3:7] /= np.linalg.norm(q[:, 3:7], axis=1, keepdims=True)
            if (len(q) - 1) * dt < min_seconds:
                n_short += 1; continue
            t_r = np.arange(len(q)) * dt
            t_h = np.arange((len(q) - 1) * up + 1) * (dt / up)
            P, outside = apply_inverse(ck, net, RN.interp_qpos(t_r, q, t_h) if up > 1 else q, device)
            d_ = lambda a, b: np.linalg.norm(P[:, RN.A[a]] - P[:, RN.A[b]], axis=-1)
            leg = float(np.median(0.5 * (d_("l_hip", "l_knee") + d_("l_knee", "l_ankle") + d_("r_hip", "r_knee") + d_("r_knee", "r_ankle"))))
            dst = os.path.join(out_dir, f"{name}__{r[:-4].replace(os.sep, '__')}.npz")
            np.savez_compressed(dst, P=P.astype(np.float32), dt_h=np.float64(dt / up), qpos=q.astype(np.float32), dt_r=np.float64(dt), scale=np.float64(ck["scale"]),
                                ground_z=np.float64(0.0), leg=np.float64(leg), ankle_check_mm=np.float64(np.nan), group=np.str_(name))
            log.write(json.dumps(dict(stem=os.path.basename(dst)[:-4], group=name, frames=int(len(q)), outside_share=float(outside.mean()))) + "\n")
            n_ok += 1; frames += len(outside); out_frames += int(outside.sum()); hours += (len(q) - 1) * dt / 3600.0
    res = dict(dataset=name, clips=n_ok, too_short=n_short, hours=round(hours, 2), timestep=dt, outside_share=round(out_frames / max(frames, 1), 4), seconds=round(time.time() - t0, 1))
    printer(f"{name}：{n_ok} 段，{hours:.2f} 小时（太短的 {n_short} 段没有用）；超出 BONES-SEED 姿态范围的帧占 {100 * res['outside_share']:.1f}%")
    return res


def main(argv=None):
    from .train_rotonet import load_pairs, split_by_motion
    ap = argparse.ArgumentParser(description="从机器人姿态反推人体点，给只有机器人姿态的数据集生成配对")
    sub = ap.add_subparsers(dest="cmd", required=True)
    tr = sub.add_parser("train")
    tr.add_argument("--pairs", required=True); tr.add_argument("--mjcf", required=True, help="配对数据里 qpos 用的机器人模型（取关节名和顺序）")
    tr.add_argument("--out", required=True); tr.add_argument("--clips", type=int, default=20000, help="随机取这么多段来训练（反推网络很小，不需要全部数据）")
    tr.add_argument("--steps", type=int, default=20000); tr.add_argument("--batch", type=int, default=2048); tr.add_argument("--max-check-mm", type=float, default=20.0)
    tr.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu"); tr.add_argument("--seed", type=int, default=0)
    apx = sub.add_parser("apply")
    apx.add_argument("--model", required=True); apx.add_argument("--out", required=True)
    apx.add_argument("--dataset", action="append", required=True, help="any4hdmi 数据集目录；只用其中一个清单时写成 目录:清单的相对路径")
    apx.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu"); apx.add_argument("--limit", type=int, default=None)
    a = ap.parse_args(argv)
    if a.cmd == "train":
        import mujoco
        m = mujoco.MjModel.from_xml_path(os.path.expanduser(a.mjcf))
        names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(1, m.njnt)]
        pairs = load_pairs(a.pairs, max_check_mm=a.max_check_mm, qpos_dtype=np.float32, printer=print, sample=(a.clips, a.seed))
        train, val = split_by_motion(pairs, 0.05, a.seed)
        print(f"训练 {len(train)} 段，留出 {len(val)} 段；设备 {a.device}", flush=True)
        ck = fit_inverse(train, steps=a.steps, batch=a.batch, seed=a.seed, device=a.device, joint_names=names, printer=lambda s: print(s, flush=True))
        os.makedirs(os.path.dirname(os.path.abspath(os.path.expanduser(a.out))), exist_ok=True); torch.save(ck, os.path.expanduser(a.out))
        print("留出片段上的反推精度：", json.dumps({k: round(v, 4) for k, v in eval_inverse(ck, val).items()}) if val else "片段太少，没有留出，不评", flush=True)
    else:
        ck, net = load_inverse(os.path.expanduser(a.model), a.device)
        if not ck.get("joint_names"):
            raise SystemExit("这个反推模型里没有关节名，用 train 重新训练（要给 --mjcf）")
        out = os.path.expanduser(a.out); rows = []
        for spec in a.dataset:
            root, _, view = spec.partition(":")
            rows.append(convert_dataset(ck, net, os.path.expanduser(root), out, view or None, device=a.device, limit=a.limit))
        json.dump(rows, open(os.path.join(out, "datasets.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(f"完成：共 {sum(r['clips'] for r in rows)} 段，{sum(r['hours'] for r in rows):.1f} 小时，结果在 {out}")


if __name__ == "__main__":
    main()
