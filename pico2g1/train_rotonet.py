"""训练和评估 roto 风格的重定向网络（见 rotonet.py）。

    python -m pico2g1.train_rotonet --pairs PAIRS_DIR --mjcf g1_retarget.xml --out runs/rotonet [--steps 20000]

PAIRS_DIR 里每段动作一个 npz（make_pairs() 生成）。损失 = 输出的均方误差（标准化后）
+ 连杆位置误差（对预测做正运动学，脚踝连杆加权）+ 相邻两个样本之间的连杆速度误差
+ 三项专门针对脚的损失，都只在“标签里脚踩实”的时刻起作用或针对脚的连杆：
  防滑（脚的水平速度应为 0）、贴地（脚的高度）、脚掌朝向。
触地的判定取自标签（roto 的结果）：脚的连杆水平速度 < 5 cm/s 且高度在站立高度以上 3 cm 以内。
这是 PHUMA 的 PhySINK（贴地、防滑两项损失）和 roto（按源动作判触地、约束切向不滑）的做法在网络训练里的对应。
"""
import argparse
import glob
import os
import re
import time

import numpy as np
import torch

from . import rotonet as RN
from .model import Pico2G1, make_net
from .robot_fk import TorchFK, load_kinematic_model, rot6d_to_mat

ANKLE_KEYS = ("ankle",)                      # 名字里带这些字样的连杆算“脚踝/脚”
LEG_KEYS = ("hip", "knee", "ankle")


def make_pairs(bvh_dir, roto_dir, out_dir, rig=None, printer=print):
    """把 BVH 和 roto 结果配成对，存成每段一个 npz。两边按文件名（不含扩展名）对应，roto 结果可以在子目录里。"""
    os.makedirs(out_dir, exist_ok=True)
    roto = {os.path.splitext(os.path.basename(f))[0]: f for f in glob.glob(os.path.join(roto_dir, "**", "*.npz"), recursive=True)}
    n = 0
    for f in sorted(glob.glob(os.path.join(bvh_dir, "**", "*.bvh"), recursive=True)):
        stem = os.path.splitext(os.path.basename(f))[0]
        if stem not in roto:
            continue
        p = RN.load_pair(f, roto[stem], rig)
        np.savez_compressed(os.path.join(out_dir, stem + ".npz"), **{k: v for k, v in p.items()})
        n += 1
    printer(f"配对 {n} 段，存到 {out_dir}")
    return n


def load_pairs(pairs_dir, limit=None, max_check_mm=None, min_seconds=0.6, qpos_dtype=np.float64, printer=None, sample=None):
    """读配对数据。两种文件都认：make_pairs() 写的（带完整时间轴），和 tools/make_roto_pairs.py、pico2g1/inverse.py 写的（只存两个帧间隔）。

    pairs_dir：一个目录，或几个目录的列表。max_check_mm：只留“脚踝核对”不超过这个值的片段（没有这一项或为空的不筛）。
    qpos_dtype：全量数据（十几万段）用 float32 省一半内存。printer：给了就每 10000 段报一次进度。
    sample=(n, seed)：随机抽 n 段（limit 是取排在前面的，会偏向名字靠前的动作）。
    每段带 group：文件里有就用文件里的（inverse.py 写的是数据集名），没有的是 "bones_seed"。
    """
    dirs = [pairs_dir] if isinstance(pairs_dir, (str, os.PathLike)) else list(pairs_dir)
    files = [f for d_ in dirs for f in sorted(glob.glob(os.path.join(os.path.expanduser(d_), "*.npz")))][:limit]
    if sample is not None and len(files) > sample[0]:
        files = [files[i] for i in sorted(np.random.default_rng(sample[1]).permutation(len(files))[:sample[0]])]
    out, t0, n_short, n_check = [], time.time(), 0, 0
    for k, f in enumerate(files):
        d = np.load(f)
        q = d["qpos"].astype(qpos_dtype)
        t_h = d["t_h"] if "t_h" in d.files else np.arange(len(d["P"])) * float(d["dt_h"])
        t_r = d["t_r"] if "t_r" in d.files else np.arange(len(q)) * float(d["dt_r"])
        if printer and (k + 1) % 10000 == 0:
            printer(f"  已读 {k + 1}/{len(files)} 段，{time.time() - t0:.0f} 秒")
        if min(t_h[-1], t_r[-1]) < min_seconds:
            n_short += 1; continue
        if max_check_mm is not None and "ankle_check_mm" in d.files and float(d["ankle_check_mm"]) > max_check_mm:
            n_check += 1; continue
        out.append(dict(name=os.path.basename(f)[:-4], t_h=t_h, P=d["P"], t_r=t_r, qpos=q, scale=float(d["scale"]), ground_z=float(d["ground_z"]), leg=float(d["leg"]),
                        group=str(d["group"]) if "group" in d.files else "bones_seed",
                        pseudo="ankle_check_mm" in d.files and not np.isfinite(float(d["ankle_check_mm"])),   # 人体点是从机器人姿态反推的（inverse.py 写的没有脚踝核对值）
                        joint_names=[str(n) for n in d["joint_names"]] if "joint_names" in d.files else []))
    if printer:
        printer(f"读到 {len(out)} 段（太短的 {n_short} 段、脚踝核对超限的 {n_check} 段没有用）")
    return out


def repair_pairs(pairs, leg_tol=0.06, min_seconds=1.5, printer=None):
    """训练前修两样“人体这边”的量，返回新的列表（机器人姿态不动）。

    1. 反推出来的人体点（没有脚踝核对值的数据集）：腿长一律用真人数据的（反推网络生成的就是同一副骨架，按整段取中位数会被趴着的帧带偏，
       如 Take_045 是 0.585 m，应为 0.863 m，位置比例因此错 48%）；腿长偏离超过 leg_tol 的帧是反推失败的，切掉，只留 min_seconds 以上的连续段。
    2. 地面高度（站立时脚踝的高度）：只用站着的时刻算；整段没站着的，用同一次录制（文件名去掉 _pNN）的，再没有就用这个数据集的中位数。
    """
    real = [p for p in pairs if not p.get("pseudo")]
    leg0 = float(np.median([p["leg"] for p in real])) if real else None
    out, n_cut, s_cut = [], 0, 0.0
    for p in pairs:
        if not p.get("pseudo") or leg0 is None:
            out.append(p); continue
        t = np.asarray(p["t_h"]); ok = np.abs(RN.leg_length(np.asarray(p["P"], np.float64)) / leg0 - 1) < leg_tol
        if ok.all():
            out.append(dict(p, leg=leg0)); continue
        n_cut += 1; s_cut += float((~ok).sum() * (t[1] - t[0]))
        d = np.diff(np.r_[0, ok.astype(int), 0])
        for a, b in zip(np.where(d == 1)[0], np.where(d == -1)[0]):       # [a, b) 是连续可用的帧
            if t[b - 1] - t[a] >= min_seconds:
                m = (p["t_r"] >= t[a] - 1e-9) & (p["t_r"] <= t[b - 1] + 1e-9); mh = slice(a, b)
                out.append(dict(p, leg=leg0, name=f"{p['name']}__{t[a]:.0f}s", t_h=t[mh] - t[a], P=p["P"][mh], t_r=np.asarray(p["t_r"])[m] - t[a], qpos=p["qpos"][m]))
    # 地面高度
    rec = lambda n: re.sub(r"_p\d+$", "", n)
    st = [None if p.get("pseudo") else RN.standing_ground_height(np.asarray(p["P"], np.float64), p["leg"], float(p["t_h"][1] - p["t_h"][0])) for p in out]
    by_rec, by_grp = {}, {}
    for p, g in zip(out, st):
        if g is not None:
            by_rec.setdefault((p["group"], rec(p["name"])), []).append(g); by_grp.setdefault(p["group"], []).append(g)
    n_g, big = 0, 0
    for i, (p, g) in enumerate(zip(out, st)):
        if p.get("pseudo"):
            continue                                                      # 反推的人体点以站立脚踝高度为 0，本来就对
        if g is None:
            v = by_rec.get((p["group"], rec(p["name"]))) or by_grp.get(p["group"])
            if not v:
                continue
            g = float(np.median(v)); n_g += 1
        big += abs(g - p["ground_z"]) > 0.01
        out[i] = dict(p, ground_z=g)
    if printer:
        printer(f"修正人体这边的量：{n_cut} 段反推的人体点里切掉 {s_cut:.0f} 秒腿长不对的帧；地面高度改动超过 1 cm 的 {big} 段；全程没站着、改用同次录制或同数据集数值的 {n_g} 段")
    return out


def crop_pair(p, seconds, rng):
    """从一段里随机截取不超过 seconds 的一截（评估长片段时用，免得逐拍回放太久）。两条时间轴都等间隔。"""
    T = min(p["t_h"][-1], p["t_r"][-1])
    if T <= seconds:
        return p
    t0 = rng.uniform(0, T - seconds)
    out = dict(p)
    for tk, xk in (("t_h", "P"), ("t_r", "qpos")):
        t = np.asarray(p[tk]); m = (t >= t0) & (t <= t0 + seconds)
        out[tk], out[xk] = t[m] - t[m][0], np.asarray(p[xk])[m]
    return out


def split_by_motion(pairs, val_frac=0.02, seed=0):
    """按动作名分训练和留出。镜像片段（名字以 _M 结尾）和原片段分在同一边，免得留出集里的动作其实在训练集里见过。"""
    import hashlib
    tr, va = [], []
    for p in pairs:
        base = p["name"].partition("__cut")[0]; base = base[:-2] if base.endswith("_M") else base      # 同一段剪出来的几截也在同一边
        h = int(hashlib.md5(f"{seed}:{base}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
        (va if h < val_frac else tr).append(p)
    return tr, va


def _fk_heading(fk, y):
    """输出编码 y (B, 38) → 各连杆在“朝向系”里的位置 (B, nb−1, 3)（原点是 c·骨盆水平位置）。"""
    return fk(y[:, :3], rot6d_to_mat(y[:, 3:9]), y[:, 9:])


def _to_world(p, origin, yaw, c):
    """朝向系里的点 (B, N, 3) → 世界系。"""
    cy, sy = torch.cos(yaw)[:, None], torch.sin(yaw)[:, None]
    x = cy * p[..., 0] - sy * p[..., 1] + (c * origin[:, 0])[:, None]
    yy = sy * p[..., 0] + cy * p[..., 1] + (c * origin[:, 1])[:, None]
    return torch.stack([x, yy, p[..., 2]], -1)


def stance_height(pairs, mjcf_model, n=40):
    """机器人站立时脚的连杆（ankle_roll_link）的高度：标签里两只脚高度的第 5 百分位。"""
    import mujoco
    names = [mujoco.mj_id2name(mjcf_model, mujoco.mjtObj.mjOBJ_BODY, b) for b in range(1, mjcf_model.nbody)]
    ank = [i for i, x in enumerate(names) if "ankle_roll" in x]
    z = np.concatenate([body_positions(mjcf_model, p["qpos"][::3])[:, ank, 2].ravel() for p in pairs[:n]])
    return float(np.percentile(z, 5))


def fit(train, mjcf, steps=6000, batch=512, K=8, lr=1e-3, seed=0, ankle_w=10.0, w_fk=400.0, w_vel=0.05, w_slide=20.0, w_ground=4000.0, w_rot=1.0,
        feat="v2", d=512, layers=3, printer=print, log_every=500):
    """feat：特征版本（rotonet.F_DIMS）。w_slide、w_ground、w_rot 设为 0 就是不带脚部专项损失的旧做法。"""
    torch.manual_seed(seed)
    S = RN.PairSampler(train, K=K, seed=seed, version=feat)
    m = load_kinematic_model(mjcf)
    fk = TorchFK(m)
    names = fk.body_names[1:]
    wb = torch.tensor([ankle_w if any(k in n for k in ANKLE_KEYS) else 1.0 for n in names])
    wb = wb / wb.mean()
    foot = [i for i, n in enumerate(names) if "ankle_roll" in n]
    z_stand = stance_height(train, m)
    net = Pico2G1(RN.feature_dim(K, feat), RN.N_OUT, d, layers)
    b = S.batch(20000)
    X, Y = np.concatenate([b["Xa"], b["Xb"]]), np.concatenate([b["ya"], b["yb"]])
    with torch.no_grad():
        net.x_mean.copy_(torch.tensor(X.mean(0), dtype=torch.float32)); net.x_std.copy_(torch.tensor(X.std(0) + 1e-3, dtype=torch.float32))
        net.y_mean.copy_(torch.tensor(Y.mean(0), dtype=torch.float32)); net.y_std.copy_(torch.tensor(Y.std(0) + 1e-3, dtype=torch.float32))
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.05)
    T = lambda a: torch.as_tensor(a, dtype=torch.float32)
    t0 = time.time()
    for it in range(steps):
        b = S.batch(batch)
        ya, yb = net(T(b["Xa"])), net(T(b["Xb"]))
        ta, tb = T(b["ya"]), T(b["yb"])
        l_out = (((ya - ta) / net.y_std) ** 2).mean() + (((yb - tb) / net.y_std) ** 2).mean()
        (pa, Ra), (pb, Rb) = (fk(y[:, :3], rot6d_to_mat(y[:, 3:9]), y[:, 9:], return_rot=True) for y in (ya, yb))
        (la, Qa), (lb, Qb) = (fk(y[:, :3], rot6d_to_mat(y[:, 3:9]), y[:, 9:], return_rot=True) for y in (ta, tb))
        l_fk = (wb[None, :, None] * ((pa - la) ** 2 + (pb - lb) ** 2)).mean()
        c = T(S.k_len / b["fa"]["leg"]); dt = T(b["dt"])[:, None, None]
        wa = lambda p, f: _to_world(p, T(f["origin"]), T(f["yaw"]), c)
        v_pred = (wa(pb, b["fb"]) - wa(pa, b["fa"])) / dt
        v_true = (wa(lb, b["fb"]) - wa(la, b["fa"])) / dt
        l_vel = (wb[None, :, None] * (v_pred - v_true) ** 2).mean()
        # 脚的专项损失。触地 = 标签里这只脚水平速度 < 5 cm/s 且高度在站立高度以上 3 cm 以内
        con = ((v_true[:, foot, :2].norm(dim=-1) < 0.05) & (lb[:, foot, 2] < z_stand + 0.03)).float()      # (B, 2)
        nc = con.sum().clamp_min(1.0)
        l_slide = (con * (v_pred[:, foot, :2] ** 2).sum(-1)).sum() / nc
        l_ground = (con * ((pa[:, foot, 2] - la[:, foot, 2]) ** 2 + (pb[:, foot, 2] - lb[:, foot, 2]) ** 2)).sum() / nc
        l_rot = ((Ra[:, foot] - Qa[:, foot]) ** 2).sum((-1, -2)).mean() + ((Rb[:, foot] - Qb[:, foot]) ** 2).sum((-1, -2)).mean()
        ramp = min(1.0, it / max(1.0, 0.15 * steps))                    # 脚的专项损失在前 15% 的步数里逐渐加上：刚开始网络的输出还是乱的，速度项会非常大
        loss = l_out + w_fk * l_fk + w_vel * l_vel + ramp * (w_slide * l_slide + w_ground * l_ground + w_rot * l_rot)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0); opt.step(); sched.step()
        if log_every and (it % log_every == 0 or it == steps - 1):
            printer(f"step {it:5d}  loss {loss.item():.4f}  out {l_out.item():.4f}  link rms {1000 * l_fk.item() ** 0.5:.1f} mm  vel rms {l_vel.item() ** 0.5:.3f} m/s  "
                    f"stance slide {100 * l_slide.item() ** 0.5:.1f} cm/s  stance height {1000 * (l_ground.item() / 2) ** 0.5:.1f} mm  contact share {con.mean().item():.2f}  {time.time() - t0:.0f}s")
    return dict(state=net.state_dict(), K=K, k_len=S.k_len, d=d, layers=layers, feat=feat, z_stand=z_stand, joint_names=train[0]["joint_names"])


def stream(pair, rng, pico_like=False, shift=0.0, noise=0.0):
    """按 PICO 的节奏把一段动作变成样本序列：时刻 t (N,)、点 (N, 17, 3)、标签 qpos (N, 36)。

    shift：输入比标签晚多少秒（时间对齐检验用）。pico_like：把骨架改成 PICO 的比例（髋宽 0.53、前臂 1.45、大腿略短）。
    """
    lo, hi = max(pair["t_h"][0], pair["t_r"][0]) + abs(shift), min(pair["t_h"][-1], pair["t_r"][-1]) - abs(shift) - 0.01
    g = np.clip(rng.normal(RN.PICO_GAP_S, RN.PICO_GAP_SD, int((hi - lo) / 0.004)), 0.004, 0.03)
    g = g + RN.PICO_GAP_S * (rng.random(len(g)) < RN.PICO_DROP_P)
    t = lo + np.cumsum(g); t = t[t < hi]
    P = RN.interp_points(pair["t_h"], pair["P"], t + shift)
    if pico_like:
        fixed = np.random.default_rng(0)
        P = RN.augment_skeleton(P[None], fixed, hip_w=(0.53, 0.53), limb=(0.96, 0.96), forearm=(1.45, 1.45), noise=(0, 0))[0]
    if noise:
        P = P + rng.normal(0, noise, P.shape)
    return t, P, RN.interp_qpos(pair["t_r"], pair["qpos"], t)


def predict(ckpt, t, P, ground_z, leg):
    """整段批量推理（和逐样本推理等价：每个样本用它之前的 K−1 个样本，开头用第一个样本补齐）。返回 qpos (N, 36)。"""
    K, ver = int(ckpt["K"]), ckpt.get("feat", "v1")
    idx = np.maximum(np.arange(len(t))[:, None] + np.arange(-K + 1, 1)[None], 0)
    X, fr = RN.build_features(P[idx], t[idx], np.full(len(t), ground_z), np.full(len(t), leg), ver)
    net = Pico2G1(RN.feature_dim(K, ver), RN.N_OUT, ckpt.get("d", 512), ckpt.get("layers", 3)); net.load_state_dict(ckpt["state"]); net.eval()
    with torch.no_grad():
        y = net(torch.as_tensor(X, dtype=torch.float32)).numpy()
    return RN.decode_output(y, fr, float(ckpt["k_len"]))


def body_positions(mjcf_model, qpos):
    """用 MuJoCo 算各连杆的世界位置 (N, nbody−1, 3)。"""
    import mujoco
    d = mujoco.MjData(mjcf_model); out = np.zeros((len(qpos), mjcf_model.nbody - 1, 3))
    for i, q in enumerate(qpos):
        d.qpos[:] = q; mujoco.mj_kinematics(mjcf_model, d); out[i] = d.xpos[1:]
    return out


def evaluate(ckpt, pairs, mjcf, seed=0, pico_like=False, shift=0.0, noise=0.0, calib_from_input=True):
    """留出片段上的指标。返回 dict，长度单位毫米，角度单位度。"""
    import mujoco
    m = load_kinematic_model(mjcf)
    names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) for b in range(1, m.nbody)]
    jn = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(1, m.njnt)]
    ank = [i for i, n in enumerate(names) if "ankle_roll" in n]
    legs = [i for i, n in enumerate(jn) if any(k in n for k in LEG_KEYS)]
    rng = np.random.default_rng(seed)
    acc = {k: [] for k in ("jerr", "jerr_legs", "ank_world", "ank_rel", "ank_h", "body_rel", "root_xy", "root_z", "slide_pred", "slide_true", "jit_pred", "jit_true",
                           "con_h", "agree", "near_h")}
    z_stand = stance_height(pairs, m)
    for p in pairs:
        t, P, q = stream(p, rng, pico_like=pico_like, shift=shift, noise=noise)
        g, leg = (RN.ground_height(P), float(np.median(RN.leg_length(P)))) if calib_from_input else (p["ground_z"], p["leg"])
        qp = predict(ckpt, t, P, g, leg)
        bp, bt = body_positions(m, qp), body_positions(m, q)
        e = np.degrees(np.abs(qp[:, 7:] - q[:, 7:]))
        acc["jerr"].append(e.ravel()); acc["jerr_legs"].append(e[:, legs].ravel())
        acc["ank_world"].append(np.linalg.norm(bp[:, ank] - bt[:, ank], axis=-1).ravel())
        rel = lambda b, qq: b - qq[:, None, :3]
        acc["ank_rel"].append(np.linalg.norm(rel(bp, qp)[:, ank] - rel(bt, q)[:, ank], axis=-1).ravel())
        acc["ank_h"].append(np.abs(bp[:, ank, 2] - bt[:, ank, 2]).ravel())
        acc["body_rel"].append(np.linalg.norm(rel(bp, qp) - rel(bt, q), axis=-1).ravel())
        acc["root_xy"].append(np.linalg.norm(qp[:, :2] - q[:, :2], axis=1)); acc["root_z"].append(np.abs(qp[:, 2] - q[:, 2]))
        dt = np.diff(t)[:, None]
        vt = np.linalg.norm(np.diff(bt[:, ank, :2], axis=0), axis=-1) / dt; vp = np.linalg.norm(np.diff(bp[:, ank, :2], axis=0), axis=-1) / dt
        st = (vt < 0.05) & (bt[1:, ank, 2] < z_stand + 0.03)                         # 标签里脚踩实的时刻
        acc["slide_pred"].append(vp[st]); acc["slide_true"].append(vt[st])
        acc["con_h"].append(np.abs(bp[1:, ank, 2] - bt[1:, ank, 2])[st])             # 踩实时脚的高度误差
        hp, ht = bp[:, ank, 2] - z_stand, bt[:, ank, 2] - z_stand                    # 脚离“站立高度”多高
        acc["agree"].append(((hp < 0.035) == (ht < 0.035)).ravel())                  # 按 3.5 cm 分界，预测和标签是否同在界内/界外
        near = ht < 0.06
        acc["near_h"].append(np.abs(hp - ht)[near])                                  # 离地 6 cm 以内时的高度误差
        acc["jit_pred"].append(np.abs(np.diff(qp[:, 7:], 2, axis=0)).ravel()); acc["jit_true"].append(np.abs(np.diff(q[:, 7:], 2, axis=0)).ravel())
    c = {k: np.concatenate(v) for k, v in acc.items()}
    rms = lambda x: float(np.sqrt(np.mean(x ** 2)))
    return dict(joint_rms_deg=rms(c["jerr"]), joint_legs_rms_deg=rms(c["jerr_legs"]), joint_p99_deg=float(np.percentile(c["jerr"], 99)),
                ankle_world_rms_mm=1000 * rms(c["ank_world"]), ankle_rel_rms_mm=1000 * rms(c["ank_rel"]), ankle_rel_p99_mm=1000 * float(np.percentile(c["ank_rel"], 99)),
                ankle_height_rms_mm=1000 * rms(c["ank_h"]), body_rel_rms_mm=1000 * rms(c["body_rel"]), root_xy_rms_mm=1000 * rms(c["root_xy"]),
                root_z_rms_mm=1000 * rms(c["root_z"]), stance_slide_pred_cm_s=100 * float(np.mean(c["slide_pred"])) if len(c["slide_pred"]) else float("nan"),
                stance_slide_label_cm_s=100 * float(np.mean(c["slide_true"])) if len(c["slide_true"]) else float("nan"),
                jitter_ratio=float(np.mean(c["jit_pred"]) / np.mean(c["jit_true"])), n_samples=int(len(c["root_z"])),
                stance_share=float(len(c["slide_pred"]) / max(1, 2 * (len(c["root_z"]) - len(pairs)))),
                stance_slide_rms_cm_s=100 * rms(c["slide_pred"]) if len(c["slide_pred"]) else float("nan"),
                non_skating_under_10cm_s=float(np.mean(c["slide_pred"] < 0.10)) if len(c["slide_pred"]) else float("nan"),
                non_skating_under_2cm_s=float(np.mean(c["slide_pred"] < 0.02)) if len(c["slide_pred"]) else float("nan"),
                stance_height_err_rms_mm=1000 * rms(c["con_h"]) if len(c["con_h"]) else float("nan"),
                near_ground_height_err_rms_mm=1000 * rms(c["near_h"]) if len(c["near_h"]) else float("nan"),
                contact_band_agreement=float(np.mean(c["agree"])))


# ---------------------------------------------------------------- 窗口版（rotonet.WindowSampler）：每拍输出参考窗口的 7 帧

def fit_window(train, mjcf, steps=5000, batch=256, lr=1e-3, seed=0, ankle_w=10.0, w_fk=400.0, w_vel=0.05, w_slide=20.0, w_ground=4000.0, w_rot=1.0,
               feat="v2", d=768, layers=3, arrivals=None, printer=print, log_every=500):
    """损失和逐样本版相同，只是对 7 帧都算；速度和防滑用窗口里相隔 20 ms 的相邻帧（0、+1、+2、+3）。"""
    torch.manual_seed(seed)
    S = RN.WindowSampler(train, seed=seed, version=feat, arrivals=arrivals)
    m = load_kinematic_model(mjcf); fk = TorchFK(m)
    names = fk.body_names[1:]
    wb = torch.tensor([ankle_w if any(k in n for k in ANKLE_KEYS) else 1.0 for n in names]); wb = wb / wb.mean()
    foot = [i for i, n in enumerate(names) if "ankle_roll" in n]
    z_stand = stance_height(train, m)
    nw = len(S.off); pairs_idx = [(j, j + 1) for j in range(nw - 1) if abs((S.off[j + 1] - S.off[j]) - RN.STEP_S) < 1e-9]
    net = Pico2G1(S.K * RN.F_DIMS[feat], nw * RN.N_OUT, d, layers)
    b = S.batch(20000)
    with torch.no_grad():
        Y = b["Y"].reshape(len(b["Y"]), -1)
        net.x_mean.copy_(torch.tensor(b["X"].mean(0), dtype=torch.float32)); net.x_std.copy_(torch.tensor(b["X"].std(0) + 1e-3, dtype=torch.float32))
        net.y_mean.copy_(torch.tensor(Y.mean(0), dtype=torch.float32)); net.y_std.copy_(torch.tensor(Y.std(0) + 1e-3, dtype=torch.float32))
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.05)
    T = lambda a: torch.as_tensor(a, dtype=torch.float32)
    ja, jb = [a for a, _ in pairs_idx], [b_ for _, b_ in pairs_idx]
    t0 = time.time()
    for it in range(steps):
        b = S.batch(batch)
        y, t = net(T(b["X"])), T(b["Y"]).reshape(batch, -1)
        l_out = (((y - t) / net.y_std) ** 2).mean() * 2
        yy, tt = y.reshape(batch * nw, RN.N_OUT), t.reshape(batch * nw, RN.N_OUT)
        p, R = fk(yy[:, :3], rot6d_to_mat(yy[:, 3:9]), yy[:, 9:], return_rot=True)
        l, Q = fk(tt[:, :3], rot6d_to_mat(tt[:, 3:9]), tt[:, 9:], return_rot=True)
        p, l = p.reshape(batch, nw, -1, 3), l.reshape(batch, nw, -1, 3)       # 7 帧在同一个朝向系里，可以直接相减得到位移
        l_fk = (wb[None, None, :, None] * (p - l) ** 2).mean() * 2
        v_pred, v_true = (p[:, jb] - p[:, ja]) / RN.STEP_S, (l[:, jb] - l[:, ja]) / RN.STEP_S
        l_vel = (wb[None, None, :, None] * (v_pred - v_true) ** 2).mean()
        con = ((v_true[:, :, foot, :2].norm(dim=-1) < 0.05) & (l[:, jb][:, :, foot, 2] < z_stand + 0.03)).float()
        nc = con.sum().clamp_min(1.0)
        l_slide = (con * (v_pred[:, :, foot, :2] ** 2).sum(-1)).sum() / nc
        conf = (l[:, :, foot, 2] < z_stand + 0.03).float()
        l_ground = (conf * (p[:, :, foot, 2] - l[:, :, foot, 2]) ** 2).sum() / conf.sum().clamp_min(1.0) * 2
        R, Q = R.reshape(batch, nw, -1, 3, 3), Q.reshape(batch, nw, -1, 3, 3)
        l_rot = ((R[:, :, foot] - Q[:, :, foot]) ** 2).sum((-1, -2)).mean() * 2
        ramp = min(1.0, it / max(1.0, 0.15 * steps))
        loss = l_out + w_fk * l_fk + w_vel * l_vel + ramp * (w_slide * l_slide + w_ground * l_ground + w_rot * l_rot)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0); opt.step(); sched.step()
        if log_every and (it % log_every == 0 or it == steps - 1):
            printer(f"step {it:5d}  loss {loss.item():.4f}  out {l_out.item():.4f}  link rms {1000 * (l_fk.item() / 2) ** 0.5:.1f} mm  vel rms {l_vel.item() ** 0.5:.3f} m/s  "
                    f"stance slide {100 * l_slide.item() ** 0.5:.1f} cm/s  {time.time() - t0:.0f}s")
    return dict(state=net.state_dict(), kind="window", K=S.K, k_len=S.k_len, d=d, layers=layers, feat=feat, z_stand=z_stand, offsets=S.off.tolist())


def sim_stream(rng, t0, t1, gap=RN.PICO_GAP_S, sd=RN.PICO_GAP_SD, drop=RN.PICO_DROP_P, delay_mean=None, spike_p=0.03, spike=(0.010, 0.030), burst_drop=0.5):
    """一整段的 PICO 样本流：采样时刻 c（递增）和到达时刻 arr（按顺序到达，递增），只含没丢的样本。规律同 rotonet.sim_arrivals。"""
    n = int((t1 - t0) / 0.004)
    g = np.clip(rng.normal(gap, sd, n), 0.004, 0.03) + gap * (rng.random(n) < drop)
    c = t0 + np.cumsum(g); c = c[c < t1]
    dm = rng.uniform(0.0015, 0.006) if delay_mean is None else delay_mean
    arr = np.maximum.accumulate(c + rng.exponential(dm, len(c)) + (rng.random(len(c)) < spike_p) * rng.uniform(*spike, len(c)))
    same = np.concatenate([np.abs(arr[1:] - arr[:-1]) < 3e-4, [False]])          # 和它后面那个包同时到：SDK 只留后面的
    keep = ~(same & (rng.random(len(c)) < burst_drop))
    return c[keep], arr[keep]


def _interp_irregular(tq, c, q, pos, extrap_s=0.012):
    """缓冲区的做法：在已到达的逐样本结果里按时刻内插；目标时刻比最新样本还新时，用最后两个样本外推，最多 extrap_s。

    tq (N,) 目标时刻；c (M,) 样本时刻；q (M, 36)；pos (N,) 每个目标可用的最新样本的下标。
    """
    i = np.minimum(np.searchsorted(c, tq), pos)
    i = np.clip(i, 1, len(c) - 1)
    c0, c1 = c[i - 1], c[i]
    w = (np.minimum(tq, c1 + extrap_s) - c0) / np.maximum(c1 - c0, 1e-6)
    w = np.maximum(w, 0.0)[:, None]
    a, b = q[i - 1], q[i]
    out = a * (1 - w) + b * w
    qa, qb = a[:, 3:7], b[:, 3:7]
    qb = np.where((qa * qb).sum(1, keepdims=True) < 0, -qb, qb)
    qq = qa * (1 - w) + qb * w
    out[:, 3:7] = qq / np.linalg.norm(qq, axis=1, keepdims=True)
    return out


def evaluate_window(ckpt, pairs, mjcf, baseline=None, seed=0, pico_like=False, delay_mean=None):
    """按 50 Hz 的拍子回放留出片段，到达时刻带波动。ckpt 是窗口版；baseline 是逐样本版（它的结果经“缓冲区内插、迟到外推 12 ms”得到窗口）。

    返回 {名字: 指标}。指标按窗口里的位置给出，并把最远一帧分成“到齐”（最新样本距拍点 ≤ 15 ms）和“迟到”两种情况。
    """
    import mujoco
    m = load_kinematic_model(mjcf)
    names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) for b in range(1, m.nbody)]
    jn = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(1, m.njnt)]
    ank = [i for i, n in enumerate(names) if "ankle_roll" in n]; legs = [i for i, n in enumerate(jn) if any(k in n for k in LEG_KEYS)]
    off = np.asarray(ckpt["offsets"]); nw = len(off); z_stand = stance_height(pairs, m)
    net = Pico2G1(int(ckpt["K"]) * RN.F_DIMS[ckpt["feat"]], nw * RN.N_OUT, ckpt["d"], ckpt["layers"]); net.load_state_dict(ckpt["state"]); net.eval()
    rng = np.random.default_rng(seed)
    acc = {k: {x: [] for x in ("ank", "leg", "late", "cur_slide_pred", "cur_slide_true", "overlap")} for k in (["window"] + (["baseline"] if baseline else []))}
    for p in pairs:
        t_lo, t_hi = max(p["t_h"][0], p["t_r"][0]), min(p["t_h"][-1], p["t_r"][-1])
        c, arr = sim_stream(rng, t_lo, t_hi - 0.005, delay_mean=delay_mean)
        Pc = RN.interp_points(p["t_h"], p["P"], c)
        if pico_like:
            Pc = RN.augment_skeleton(Pc[None], np.random.default_rng(0), hip_w=(0.53, 0.53), limb=(0.96, 0.96), forearm=(1.45, 1.45), noise=(0, 0))[0]
        g, leg = RN.ground_height(Pc), float(np.median(RN.leg_length(Pc)))
        clock = rng.normal(0, 0.0015)
        ticks = np.arange(t_lo + 0.62, t_hi - 0.02, RN.STEP_S)
        pos = np.searchsorted(arr, ticks, side="right") - 1                  # 每拍能看到的最新样本
        ok = pos >= 43
        ticks, pos = ticks[ok], pos[ok]
        if len(ticks) < 5:
            continue
        idx44 = pos[:, None] - np.arange(44)[None]                           # 从新到旧
        age = ticks[:, None] - c[idx44]
        sel = RN.pick_inputs(age, np.ones_like(age, bool))
        ii = np.take_along_axis(idx44, sel, 1)
        X, fr = RN.window_features(Pc[ii], np.take_along_axis(age, sel, 1) + clock, np.full(len(ticks), g), np.full(len(ticks), leg), ckpt["feat"])
        with torch.no_grad():
            y = net(torch.as_tensor(X, dtype=torch.float32)).numpy().reshape(len(ticks), nw, RN.N_OUT)
        pred = {"window": np.stack([RN.decode_output(y[:, j], fr, float(ckpt["k_len"])) for j in range(nw)], 1)}
        if baseline:
            qs = predict(baseline, c + clock, Pc, g, leg)                    # 逐样本结果，时间戳带同样的时钟误差
            pred["baseline"] = np.stack([_interp_irregular(ticks + off[j], c + clock, qs, pos) for j in range(nw)], 1)
        truth = np.stack([RN.interp_qpos(p["t_r"], p["qpos"], ticks + off[j]) for j in range(nw)], 1)
        bt = body_positions(m, truth.reshape(-1, 36)).reshape(len(ticks), nw, -1, 3)
        late = (ticks - c[pos]) > 0.015
        j0 = int(np.argmin(np.abs(off + RN.BUFFER_S)))                       # “当前帧”在窗口里的位置
        for k, q in pred.items():
            bp = body_positions(m, q.reshape(-1, 36)).reshape(len(ticks), nw, -1, 3)
            acc[k]["ank"].append(np.linalg.norm(bp[:, :, ank] - bt[:, :, ank], axis=-1))                    # (N, 7, 2)
            acc[k]["leg"].append(np.degrees(np.abs(q[:, :, 7:][:, :, legs] - truth[:, :, 7:][:, :, legs])))  # (N, 7, n)
            acc[k]["late"].append(late)
            vt = np.linalg.norm(np.diff(bt[:, j0, ank, :2], axis=0), axis=-1) / RN.STEP_S; vp = np.linalg.norm(np.diff(bp[:, j0, ank, :2], axis=0), axis=-1) / RN.STEP_S
            st = (vt < 0.05) & (bt[1:, j0, ank, 2] < z_stand + 0.03)
            acc[k]["cur_slide_pred"].append(vp[st]); acc[k]["cur_slide_true"].append(vt[st])
            acc[k]["overlap"].append(np.linalg.norm(bp[:-1, j0 + 1, ank] - bp[1:, j0, ank], axis=-1).ravel())   # 这一拍的 +1 帧 和 下一拍的当前帧
    out = {}
    rms = lambda x: float(np.sqrt(np.mean(np.asarray(x) ** 2)))
    for k, a in acc.items():
        A_, L_, late = np.concatenate(a["ank"]), np.concatenate(a["leg"]), np.concatenate(a["late"])
        r = dict(late_share=float(late.mean()), n_ticks=int(len(late)),
                 ankle_rms_mm_by_frame=[1000 * rms(A_[:, j]) for j in range(nw)], legs_rms_deg_by_frame=[rms(L_[:, j]) for j in range(nw)],
                 far_frame_ankle_rms_mm_on_time=1000 * rms(A_[~late, -1]), far_frame_ankle_rms_mm_late=1000 * rms(A_[late, -1]) if late.any() else float("nan"),
                 far_frame_ankle_p99_mm_late=1000 * float(np.percentile(A_[late, -1], 99)) if late.any() else float("nan"),
                 current_frame_ankle_rms_mm=1000 * rms(A_[:, j0]),
                 current_frame_stance_slide_cm_s=100 * float(np.mean(np.concatenate(a["cur_slide_pred"]))), label_stance_slide_cm_s=100 * float(np.mean(np.concatenate(a["cur_slide_true"]))),
                 overlap_ankle_rms_mm=1000 * rms(np.concatenate(a["overlap"])))
        out[k] = r
    return out


# ---------------------------------------------------------------- 只估一次的版本（rotonet.StreamSampler）：每拍输出一帧，定下来后不再改

def fit_stream(train, mjcf, steps=5000, batch=256, lr=1e-3, seed=0, ankle_w=10.0, w_fk=400.0, w_vel=0.05, w_slide=20.0, w_ground=4000.0, w_rot=1.0,
               feat="v2", d=768, layers=3, arrivals=None, printer=print, log_every=500, aug=None, arch=None):
    """损失和逐样本版（fit）相同；相邻两帧取自相邻两拍（相隔 20 ms）各自的输出。"""
    torch.manual_seed(seed)
    S = RN.StreamSampler(train, seed=seed, version=feat, arrivals=arrivals, aug=aug)
    m = load_kinematic_model(mjcf); fk = TorchFK(m)
    names = fk.body_names[1:]
    wb = torch.tensor([ankle_w if any(k in n for k in ANKLE_KEYS) else 1.0 for n in names]); wb = wb / wb.mean()
    foot = [i for i, n in enumerate(names) if "ankle_roll" in n]
    z_stand = stance_height(train, m)
    arch = dict(arch, K=S.K, F=RN.F_DIMS[feat]) if arch else None
    net = make_net(S.K * RN.F_DIMS[feat], RN.N_OUT, d, layers, arch)
    b = S.batch(20000)
    X, Y = np.concatenate([b["Xa"], b["Xb"]]), np.concatenate([b["ya"], b["yb"]])
    with torch.no_grad():
        net.x_mean.copy_(torch.tensor(X.mean(0), dtype=torch.float32)); net.x_std.copy_(torch.tensor(X.std(0) + 1e-3, dtype=torch.float32))
        net.y_mean.copy_(torch.tensor(Y.mean(0), dtype=torch.float32)); net.y_std.copy_(torch.tensor(Y.std(0) + 1e-3, dtype=torch.float32))
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.05)
    T = lambda a: torch.as_tensor(a, dtype=torch.float32)
    t0 = time.time()
    for it in range(steps):
        b = S.batch(batch)
        ya, yb = net(T(b["Xa"])), net(T(b["Xb"]))
        ta, tb = T(b["ya"]), T(b["yb"])
        l_out = (((ya - ta) / net.y_std) ** 2).mean() + (((yb - tb) / net.y_std) ** 2).mean()
        (pa, Ra), (pb, Rb) = (fk(y[:, :3], rot6d_to_mat(y[:, 3:9]), y[:, 9:], return_rot=True) for y in (ya, yb))
        (la, Qa), (lb, Qb) = (fk(y[:, :3], rot6d_to_mat(y[:, 3:9]), y[:, 9:], return_rot=True) for y in (ta, tb))
        l_fk = (wb[None, :, None] * ((pa - la) ** 2 + (pb - lb) ** 2)).mean()
        c = T(S.k_len / b["fa"]["leg"])
        wa = lambda p, f: _to_world(p, T(f["origin"]), T(f["yaw"]), c)
        v_pred = (wa(pb, b["fb"]) - wa(pa, b["fa"])) / RN.STEP_S
        v_true = (wa(lb, b["fb"]) - wa(la, b["fa"])) / RN.STEP_S
        l_vel = (wb[None, :, None] * (v_pred - v_true) ** 2).mean()
        con = ((v_true[:, foot, :2].norm(dim=-1) < 0.05) & (lb[:, foot, 2] < z_stand + 0.03)).float()
        nc = con.sum().clamp_min(1.0)
        l_slide = (con * (v_pred[:, foot, :2] ** 2).sum(-1)).sum() / nc
        l_ground = (con * ((pa[:, foot, 2] - la[:, foot, 2]) ** 2 + (pb[:, foot, 2] - lb[:, foot, 2]) ** 2)).sum() / nc
        l_rot = ((Ra[:, foot] - Qa[:, foot]) ** 2).sum((-1, -2)).mean() + ((Rb[:, foot] - Qb[:, foot]) ** 2).sum((-1, -2)).mean()
        ramp = min(1.0, it / max(1.0, 0.15 * steps))
        loss = l_out + w_fk * l_fk + w_vel * l_vel + ramp * (w_slide * l_slide + w_ground * l_ground + w_rot * l_rot)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0); opt.step(); sched.step()
        if log_every and (it % log_every == 0 or it == steps - 1):
            printer(f"step {it:5d}  loss {loss.item():.4f}  out {l_out.item():.4f}  link rms {1000 * (l_fk.item() / 2) ** 0.5:.1f} mm  vel rms {l_vel.item() ** 0.5:.3f} m/s  "
                    f"stance slide {100 * l_slide.item() ** 0.5:.1f} cm/s  {time.time() - t0:.0f}s")
    return dict(state=net.state_dict(), kind="stream", K=S.K, k_len=S.k_len, d=d, layers=layers, feat=feat, z_stand=z_stand, commit_s=RN.COMMIT_S, arch=arch)


def compare_reference_makers(models, pairs, mjcf, seed=0, pico_like=False, delay_mean=None, time_bins=((0, 1), (1, 2), (2, 3), (3, 4), (4, 99)), noise=0.0, anchor=False, low_only=False):
    """按 50 Hz 的拍子回放留出片段（到达时刻带波动），比较几种“给策略准备参考窗口”的做法。

    models：{名字: ckpt}。ckpt["kind"] 为 "window"（每拍重估整个窗口）、"stream"（每拍只定一帧）；没有 kind 的是逐样本网络，
    它的结果经缓冲区得到窗口（按时刻内插，迟到时外推最多 12 ms，下一拍有了真实数据再改）。

    noise：给输入的每个点加的位置噪声（米）。anchor：接续版在每拍定下之前做“支撑脚定根”（make_anchor）。
    low_only：脚踝和关节误差只统计低姿态（跪、爬、趴、躺，RN.LOW_HIP）的时刻；滑动、加速度比仍是整段的。
    位置比例用每段自己的 scale（标签就是按它算的），比的是网络，不是腿长量得准不准。
    指标按窗口里的位置给出；“迟到”= 这一拍最新样本距拍点 > 15 ms。“改写”= 同一时刻先后两拍给出的值之差
    （这一拍的 +3 帧 对 下一拍的 +2 帧；这一拍的 +1 帧 对 下一拍的当前帧）。
    """
    import mujoco
    m = load_kinematic_model(mjcf)
    names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) for b in range(1, m.nbody)]
    jn = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(1, m.njnt)]
    ank = [i for i, n in enumerate(names) if "ankle_roll" in n]; legs = [i for i, n in enumerate(jn) if any(k in n for k in LEG_KEYS)]
    steps_w = np.asarray(RN.POLICY_STEPS); off = RN.window_offsets(); nw = len(off); z_stand = stance_height(pairs, m)
    j0, jf = int(np.where(steps_w == 0)[0][0]), nw - 1
    nets = {}
    for k, c in models.items():
        if c.get("kind") in ("window", "stream", "chain"):
            n_out = (nw if c["kind"] == "window" else 1) * RN.N_OUT
            n_in = int(c["K"]) * RN.F_DIMS[c["feat"]] + ((int(c.get("n_prev", RN.N_PREV)) * RN.N_OUT + 1) if c["kind"] == "chain" else 0)
            net = make_net(n_in, n_out, c["d"], c["layers"], c.get("arch")); net.load_state_dict(c["state"]); net.eval(); nets[k] = net
    rng = np.random.default_rng(seed)
    keys = ("ank", "leg", "late", "slide_pred", "slide_true", "rew_far", "rew_far_late", "rew_cur", "acc_pred", "acc_true")
    acc = {k: {x: [] for x in keys} for k in models}
    lead = int(steps_w.max() - steps_w.min())                                  # 只估一次的版本要先攒够 11 拍
    drift = {}
    for p in pairs:
        t_lo, t_hi = max(p["t_h"][0], p["t_r"][0]), min(p["t_h"][-1], p["t_r"][-1])
        c, arr = sim_stream(rng, t_lo, t_hi - 0.005, delay_mean=delay_mean)
        Pc = RN.interp_points(p["t_h"], p["P"], c)
        if pico_like:
            Pc = RN.augment_skeleton(Pc[None], np.random.default_rng(0), hip_w=(0.53, 0.53), limb=(0.96, 0.96), forearm=(1.45, 1.45), noise=(0, 0))[0]
        # 地面高度用配对文件里的（和训练时一致）。按截出来的这一小段重新算，在一直趴着、爬着的片段上会错：两只脚都不平踩，“较低的脚踝”一直离地近 10 厘米
        g, leg = float(p["ground_z"]) if p.get("ground_z") is not None else RN.ground_height(Pc), float(np.median(RN.leg_length(Pc)))
        if p.get("pseudo") and not pico_like:
            leg = float(p["leg"])                                          # 反推的人体点趴着时腿长不准，不从点上量
        if noise > 0:                                                      # 每个样本、每个点各自独立的位置噪声（米）
            Pc = Pc + np.random.default_rng(seed + 99).normal(0, noise, Pc.shape)
        clock = rng.normal(0, 0.0015)
        ticks = np.arange(t_lo + 0.62, t_hi - 0.02, RN.STEP_S)
        pos = np.searchsorted(arr, ticks, side="right") - 1
        ok = pos >= 45
        ticks, pos = ticks[ok], pos[ok]
        if len(ticks) < lead + 8:
            continue
        idx44 = pos[:, None] - np.arange(44)[None]
        age = ticks[:, None] - c[idx44]
        sel = RN.pick_inputs(age, np.ones_like(age, bool))
        ii = np.take_along_axis(idx44, sel, 1)
        N = len(ticks)
        pred = {}
        for k, ck in models.items():
            kind = ck.get("kind")
            if kind in ("window", "stream", "chain"):
                X, fr = RN.window_features(Pc[ii], np.take_along_axis(age, sel, 1) + clock, np.full(N, g), np.full(N, leg), ck["feat"], yaw=RN.tick_yaw(ck, Pc, c, ii[:, -1]))
                if p.get("scale") is not None:
                    fr["c"] = np.full(N, float(p["scale"]))
                if kind == "chain":
                    tc = ticks - RN.COMMIT_S                                                  # 开环：前两帧给真值，只看单步的误差
                    qp = [RN.interp_qpos(p["t_r"], p["qpos"], tc - (j + 1) * RN.STEP_S) for j in range(int(ck.get("n_prev", RN.N_PREV)))]
                    if ck.get("zero_joints"):
                        for q_ in qp:
                            q_[:, 7 + np.asarray(ck["zero_joints"], int)] = 0.0
                    pf = RN.prev_features(qp, fr, float(ck["k_len"]))
                    with torch.no_grad():
                        yo = nets[k](torch.as_tensor(np.concatenate([X, pf], 1), dtype=torch.float32)).numpy()
                    bo = body_positions(m, RN.decode_output(yo, fr, float(ck["k_len"]))[lead:]); bt_c = body_positions(m, RN.interp_qpos(p["t_r"], p["qpos"], tc[lead:]))
                    acc[k].setdefault("open", []).append(np.linalg.norm(bo[:, ank] - bt_c[:, ank], axis=-1).ravel())
                    qc = rollout_chain(nets[k], ck, X, fr, make_anchor(m, float(ck["z_stand"])) if anchor else None)
                    q = np.stack([qc[np.clip(np.arange(N) + s - steps_w.max(), 0, N - 1)] for s in steps_w], 1)
                    pred[k] = q[lead:]
                    drift.setdefault(k, []).append(qc)
                    continue
                with torch.no_grad():
                    y = nets[k](torch.as_tensor(X, dtype=torch.float32)).numpy()
                if kind == "window":
                    y = y.reshape(N, nw, RN.N_OUT)
                    q = np.stack([RN.decode_output(y[:, j], fr, float(ck["k_len"])) for j in range(nw)], 1)
                else:
                    qc = RN.decode_output(y, fr, float(ck["k_len"]))                  # 第 i 拍定下的那一帧（时刻 ticks[i] − 15 ms）
                    q = np.stack([qc[np.clip(np.arange(N) + s - steps_w.max(), 0, N - 1)] for s in steps_w], 1)
            else:
                qs = predict(ck, c + clock, Pc, g, leg)
                q = np.stack([_interp_irregular(ticks + off[j], c + clock, qs, pos) for j in range(nw)], 1)
            pred[k] = q[lead:]
        keep = np.ones(N - lead, bool)
        if low_only:
            keep = (np.interp(ticks[lead:], p["t_h"], RN.body_origin(np.asarray(p["P"], np.float64))[:, 2]) - g) / leg < RN.LOW_HIP
            if not keep.any():
                continue
        tk = ticks[lead:]; late = ((ticks - c[pos]) > 0.015)[lead:]
        truth = np.stack([RN.interp_qpos(p["t_r"], p["qpos"], tk + off[j]) for j in range(nw)], 1)
        zj = next((c_.get("zero_joints") for c_ in models.values() if c_.get("zero_joints")), None)
        if zj:                                                             # 网络不学的关节（如手腕）：真值里同样置零，不计入误差
            truth[:, :, 7 + np.asarray(zj, int)] = 0.0
        bt = body_positions(m, truth.reshape(-1, 36)).reshape(len(tk), nw, -1, 3)
        for k, q in pred.items():
            bp = body_positions(m, q.reshape(-1, 36)).reshape(len(tk), nw, -1, 3)
            a = acc[k]
            a["ank"].append(np.linalg.norm(bp[:, :, ank] - bt[:, :, ank], axis=-1)[keep])
            a["leg"].append(np.degrees(np.abs(q[:, :, 7:][:, :, legs] - truth[:, :, 7:][:, :, legs]))[keep])
            a["late"].append(late[keep])
            vt = np.linalg.norm(np.diff(bt[:, j0, ank, :2], axis=0), axis=-1) / RN.STEP_S; vp = np.linalg.norm(np.diff(bp[:, j0, ank, :2], axis=0), axis=-1) / RN.STEP_S
            st = (vt < 0.05) & (bt[1:, j0, ank, 2] < z_stand + 0.03)
            a["slide_pred"].append(vp[st]); a["slide_true"].append(vt[st])
            rf = np.linalg.norm(bp[:-1, jf, ank] - bp[1:, jf - 1, ank], axis=-1)       # 这一拍的 +3 帧 对 下一拍的 +2 帧
            a["rew_far"].append(rf.ravel()); a["rew_far_late"].append(rf[late[:-1]].ravel())
            a["rew_cur"].append(np.linalg.norm(bp[:-1, j0 + 1, ank] - bp[1:, j0, ank], axis=-1).ravel())
            a["acc_pred"].append(np.diff(q[:, j0, 7:][:, legs], 2, axis=0).ravel()); a["acc_true"].append(np.diff(truth[:, j0, 7:][:, legs], 2, axis=0).ravel())
            a.setdefault("jerr", []).append(np.degrees(q[:, j0, 7:] - truth[:, j0, 7:])[keep])            # 当前帧 29 个关节的误差（度）
            e = np.linalg.norm(bp[:, jf, ank] - bt[:, jf, ank], axis=-1).mean(1)       # 新定的那一帧的脚踝误差，按回放了多久分段
            sec = np.arange(len(e)) * RN.STEP_S
            a.setdefault("by_time", []).append((sec, e))
    rms = lambda x: float(np.sqrt(np.mean(np.asarray(x) ** 2))) if len(x) else float("nan")
    out = {}
    for k, a in acc.items():
        A_, L_, late = np.concatenate(a["ank"]), np.concatenate(a["leg"]), np.concatenate(a["late"])
        rf, rfl = np.concatenate(a["rew_far"]), np.concatenate(a["rew_far_late"])
        out[k] = dict(n_ticks=int(len(late)), late_share=float(late.mean()),
                      ankle_rms_mm_by_frame=[1000 * rms(A_[:, j]) for j in range(nw)], legs_rms_deg_by_frame=[rms(L_[:, j]) for j in range(nw)],
                      far_frame_ankle_rms_mm_on_time=1000 * rms(A_[~late, jf]), far_frame_ankle_rms_mm_late=1000 * rms(A_[late, jf]),
                      far_frame_ankle_p99_mm_late=1000 * float(np.percentile(A_[late, jf], 99)) if late.any() else float("nan"),
                      current_frame_ankle_rms_mm=1000 * rms(A_[:, j0]), current_frame_ankle_p99_mm=1000 * float(np.percentile(A_[:, j0], 99)),
                      current_frame_stance_slide_cm_s=100 * float(np.mean(np.concatenate(a["slide_pred"]))), label_stance_slide_cm_s=100 * float(np.mean(np.concatenate(a["slide_true"]))),
                      rewrite_far_rms_mm=1000 * rms(rf), rewrite_far_rms_mm_late=1000 * rms(rfl), rewrite_far_p99_mm=1000 * float(np.percentile(rf, 99)),
                      rewrite_current_rms_mm=1000 * rms(np.concatenate(a["rew_cur"])),
                      current_frame_leg_accel_ratio=rms(np.concatenate(a["acc_pred"])) / rms(np.concatenate(a["acc_true"])),
                      open_loop_ankle_rms_mm=1000 * rms(np.concatenate(a["open"])) if a.get("open") else float("nan"),
                      current_frame_joint_rms_deg_by_group={g_: rms(np.concatenate(a["jerr"])[:, [i for i, n in enumerate(jn) if any(k_ in n for k_ in ks)]])
                                                            for g_, ks in (("legs", LEG_KEYS), ("waist", ("waist",)), ("shoulder_elbow", ("shoulder", "elbow")), ("wrist", ("wrist",)))},
                      new_frame_ankle_rms_mm_by_elapsed_s={f"{lo_}-{hi_}": 1000 * rms(np.concatenate([e[(s_ >= lo_) & (s_ < hi_)] for s_, e in a["by_time"]]))
                                                           for lo_, hi_ in time_bins})
    return out


# ---------------------------------------------------------------- 接续版（rotonet.ChainSampler）：只估一次 + 已定下的前两帧作输入

def _noisy_prev(Q, rng, joint=(0.02, 0.005), pos=(0.006, 0.002), rot=0.01, mult=None):
    """给“已定下的前帧”加扰动：一份各帧共有的偏差 + 各帧独立的小抖动。Q (B, n, 36)。

    mult (B,)：每个样本的扰动放大倍数。闭环使用时前帧是网络自己的输出，偏差可能有几度到十几度；
    训练时只加 1° 左右的扰动，网络会学成“照抄前帧”，闭环时误差越积越大。所以倍数要在一个宽范围里取。
    """
    B, n = Q.shape[:2]
    k = np.ones((B, 1, 1)) if mult is None else np.asarray(mult, float).reshape(B, 1, 1)
    out = Q.copy()
    out[:, :, 7:] += k * (rng.normal(0, joint[0], (B, 1, 29)) + rng.normal(0, joint[1], (B, n, 29)))
    out[:, :, :3] += k * (rng.normal(0, pos[0], (B, 1, 3)) + rng.normal(0, pos[1], (B, n, 3)))
    q = out[:, :, 3:7] + k * rng.normal(0, rot, (B, 1, 4))
    out[:, :, 3:7] = q / np.linalg.norm(q, axis=-1, keepdims=True)
    return out


class ChainBatcher:
    """接续版的训练批次：在取样进程里把能提前算的都算好（标签的编码、第一拍的前帧），主进程只剩 GPU 上的计算。

    返回的字典（都是 float32 数组）：X0、X1、X2 三拍的 PICO 特征；T0、T1、T2 三拍的标签（各自朝向系里的编码）；
    prev_a 第一拍的前帧特征（真值加扰动，has 为 0 的行置零）；q1_b 第一拍之前最近的那一帧在第二拍朝向系里的编码；
    has (B,) 有没有前帧；origin (3, B, 2)、yaw (3, B)、c (B,) 三拍的坐标信息。
    """

    def __init__(self, sampler, seed, p_no_prev=0.1, prev_noise=(1.0, 1.0)):
        self.S, self.rng, self.p_no_prev, self.k_len, self.K = sampler, np.random.default_rng(seed + 7), p_no_prev, sampler.k_len, sampler.K
        self.prev_noise = prev_noise                                      # 前帧扰动的放大倍数范围（按对数均匀取）；1 倍约是关节 1°、位置 6 mm

    def batch(self, B):
        NP = RN.N_PREV
        b = self.S.batch(B); F, Q, k = b["F"], b["Q"], self.k_len
        has = self.rng.random(B) > self.p_no_prev
        lo, hi = self.prev_noise
        Qn = _noisy_prev(Q[:, :NP], self.rng, mult=np.exp(self.rng.uniform(np.log(lo), np.log(hi), B)))
        f32 = lambda a: np.ascontiguousarray(a, dtype=np.float32)
        out = {f"X{i}": f32(b["X"][i]) for i in range(3)}
        out.update({f"T{i}": f32(RN.encode_target(Q[:, NP + i], F[i], k)) for i in range(3)})
        out["prev_a"] = f32(RN.prev_features([Qn[:, NP - 1 - j] for j in range(NP)], F[0], k, has))
        out["q1_b"] = f32(RN.encode_target(Qn[:, NP - 1], F[1], k))
        out["zs"] = f32(b["z_stand"]); out["has"] = f32(has); out["origin"] = f32(np.stack([f["origin"] for f in F])); out["yaw"] = f32(np.stack([f["yaw"] for f in F])); out["c"] = f32(RN.path_scale(F[0], k))
        return out


def reframe(y, origin_i, yaw_i, origin_j, yaw_j, c):
    """把第 i 拍朝向系里的编码 y (B, 38) 换到第 j 拍的朝向系里（torch）。等价于“解码成 qpos 再按第 j 拍编码”，但不出 GPU。"""
    ci, si, cj, sj = torch.cos(yaw_i), torch.sin(yaw_i), torch.cos(yaw_j), torch.sin(yaw_j)
    wx = c * origin_i[:, 0] + ci * y[:, 0] - si * y[:, 1] - c * origin_j[:, 0]          # 根的水平位置：先到世界系，再相对第 j 拍的原点
    wy = c * origin_i[:, 1] + si * y[:, 0] + ci * y[:, 1] - c * origin_j[:, 1]
    off = torch.stack([cj * wx + sj * wy, -sj * wx + cj * wy], 1)
    R = rot6d_to_mat(y[:, 3:9])                                                      # 根的朝向：绕 z 转 (yaw_i − yaw_j)
    d = yaw_i - yaw_j; cd, sd = torch.cos(d), torch.sin(d)
    rot = lambda v: torch.stack([cd * v[:, 0] - sd * v[:, 1], sd * v[:, 0] + cd * v[:, 1], v[:, 2]], 1)
    return torch.cat([off, y[:, 2:3], rot(R[:, :, 0]), rot(R[:, :, 1]), y[:, 9:]], 1)


def _feed(make, seed, batch, q):
    S = make(seed)
    while True:
        q.put(S.batch(batch))


class Feeder:
    """取训练批次。workers > 0 时用几个子进程并行取样（取样是 numpy 算的，全量数据上它比 GPU 上的网络慢）。"""

    def __init__(self, make, batch, workers=0, seed=0):
        self.batch, self.procs = batch, []
        if workers > 0:
            import multiprocessing as mp
            ctx = mp.get_context("fork")                                  # fork：子进程直接共用已读进内存的数据
            self.q = ctx.Queue(maxsize=2 * workers)
            self.procs = [ctx.Process(target=_feed, args=(make, seed + 1000 * (i + 1), batch, self.q), daemon=True) for i in range(workers)]
            for p in self.procs:
                p.start()
        else:
            self.S = make(seed)

    def get(self):
        return self.q.get() if self.procs else self.S.batch(self.batch)

    def close(self):
        for p in self.procs:
            p.terminate()


def group_stance_heights(pairs, mjcf_model, printer=None):
    """各数据集各算一个“机器人站立时脚的连杆高度”，写进每段的 z_stand。返回 BONES-SEED 的值（没有这个数据集就返回第一个的）。

    之前只用训练列表里前 40 段算一个值。混合训练出来的网络文件里这个值是 3.7 mm，而同一个网络在真实 PICO 上输出的站立脚高是 37.6 mm，
    说明各数据集的地面高度不一致，那个值取自脚更低的数据集（是哪一个还没有在数据上核对，训练开头打印的各数据集数值可以确认）。
    后果：BONES-SEED 里踩实的脚不被当成支撑脚，防滑和贴地两项损失、以及评估时的支撑脚定根，对它都没有生效。
    """
    groups = {}
    for p_ in pairs:
        groups.setdefault(p_.get("group", "bones_seed"), []).append(p_)
    z = {}
    for g_, ps in groups.items():
        step = max(1, len(ps) // 40)
        z[g_] = stance_height(ps[::step], mjcf_model)
    for g_, ps in groups.items():                                          # 几乎没站着过的来源（跪、爬）量出来的是脚尖撑地的高度：用 BONES-SEED 的（同一个机器人）
        kneel = z[g_] - z.get("bones_seed", z[g_]) > 0.012
        for p_ in ps:
            p_["z_stand"] = z["bones_seed"] if kneel else z[g_]
        if printer:
            printer(f"  {g_}: 站立时脚的连杆高度 {1000 * z[g_]:.1f} mm" + (f"（没怎么站着，用 {1000 * z['bones_seed']:.1f}）" if kneel else ""))
    return z.get("bones_seed", next(iter(z.values())))


def mirror_spec(mjcf, check=200, seed=0):
    """左右镜像机器人姿态要用的关节对应表：dict(perm (n,), sign (n,), error)。关节按名字里的 left_ / right_ 对调，名字带 roll、yaw 的取反。

    error（米）：随机取 check 个姿态，镜像后的姿态做正运动学，和“原姿态的连杆位置左右对调、y 取反”相比的最大差。模型左右不对称、
    或者关节的轴不符合上面的规则时，这个数会大；调用的地方据此决定能不能用。
    """
    import mujoco
    mm = mujoco.MjModel.from_xml_path(os.path.expanduser(mjcf)) if isinstance(mjcf, (str, os.PathLike)) else mjcf
    jn = [mujoco.mj_id2name(mm, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(1, mm.njnt)]; bn = [mujoco.mj_id2name(mm, mujoco.mjtObj.mjOBJ_BODY, b) for b in range(mm.nbody)]
    swap = lambda n: n.replace("left_", "\0").replace("right_", "left_").replace("\0", "right_")
    perm = np.array([jn.index(swap(n)) for n in jn]); sign = np.array([-1.0 if ("roll" in n or "yaw" in n) else 1.0 for n in jn]); bperm = np.array([bn.index(swap(n)) for n in bn])
    d = mujoco.MjData(mm); rng = np.random.default_rng(seed); err = 0.0
    lo, hi = mm.jnt_range[1:, 0], mm.jnt_range[1:, 1]
    for _ in range(check):
        q = np.zeros(mm.nq); q[:3] = rng.normal(0, 0.5, 3); qq = rng.normal(0, 1, 4); q[3:7] = qq / np.linalg.norm(qq); q[7:] = rng.uniform(lo, hi)
        d.qpos[:] = q; mujoco.mj_kinematics(mm, d); p0 = d.xpos.copy()
        d.qpos[:] = RN.mirror_qpos(q, perm, sign); mujoco.mj_kinematics(mm, d)
        err = max(err, float(np.abs(d.xpos - p0[bperm] * [1, -1, 1]).max()))
    return dict(perm=perm, sign=sign, error=err)


def add_stable_heading(pairs, printer=None, mode="stable"):
    """给每段配对数据算好坐标系的朝向和可信度（写进 psi、hw，和 t_h 同长）。mode："stable"（保持、之后慢慢转回）或 "hold"（保持、可信后一步接回）。
    返回 (全程和逐帧朝向相同的段数, 其余的段数)。"""
    same = 0
    for p in pairs:
        psi, hw = RN.stable_heading(p["P"], p["t_h"]) if mode == "stable" else RN.held_heading(p["P"], p["t_h"])
        p["psi"], p["hw"] = psi.astype(np.float64), hw.astype(np.float32)
        same += int(hw.min() >= 1.0)
    if printer:
        printer(f"朝向（{mode}）：{len(pairs)} 段里 {same} 段全程和逐帧朝向相同，{len(pairs) - same} 段里有朝向不可信的时刻（髋连线接近竖直）")
    return same, len(pairs) - same


def fine_labels(pairs, printer=None):
    """标签加密一倍（三次样条）：roto 的结果是 26 帧/秒，训练时按直线取中间的时刻会带出折线，腿的加速度多出一成左右"""
    from scipy.interpolate import CubicSpline
    for p in pairs:
        q, t = np.asarray(p["qpos"], np.float64), np.asarray(p["t_r"], np.float64)
        if len(q) < 4 or p.get("fine"):
            continue
        s = np.where((q[1:, 3:7] * q[:-1, 3:7]).sum(1) < 0, -1.0, 1.0); q = q.copy(); q[1:, 3:7] *= np.cumprod(s)[:, None]; x = np.linspace(t[0], t[-1], 2 * len(t) - 1); o = CubicSpline(t, q)(x); o[:, 3:7] /= np.linalg.norm(o[:, 3:7], axis=1, keepdims=True); p["qpos"], p["t_r"], p["fine"] = o.astype(p["qpos"].dtype), x, True
    if printer:
        printer(f"标签加密一倍（三次样条）：{len(pairs)} 段")


_LIFT = {}


def _lift(k):
    from .lift import lift
    p = _LIFT["pairs"][k]; return k, lift(p["t_r"], p["qpos"], p["t_h"], p["P"], p["ground_z"], p["leg"], _LIFT["mjcf"], _LIFT["share"]).astype(np.asarray(p["qpos"]).dtype)


def lift_feet(pairs, mjcf, share=1.0, workers=0, printer=None):
    """标签里走、跑时摆动脚丢掉的高度补回来（lift.py）；人体点是反推出来的那些没有真人的高度可比，不动"""
    import multiprocessing as mp
    t0 = time.time(); _LIFT.update(pairs=pairs, mjcf=mjcf, share=share); K = [k for k, p in enumerate(pairs) if not p.get("pseudo") and not p.get("lifted")]; pool = mp.get_context("fork").Pool(workers) if workers > 1 and len(K) > 32 else None; n = 0
    for i, (k, q) in enumerate(pool.imap_unordered(_lift, K, chunksize=8) if pool else map(_lift, K)):
        n += bool(np.abs(q[:, 7:19] - pairs[k]["qpos"][:, 7:19]).max() > 1e-3); pairs[k]["qpos"] = q; pairs[k]["lifted"] = True
        if printer and (i + 1) % 10000 == 0:
            printer(f"  补抬脚高度：{i + 1}/{len(K)} 段，{time.time() - t0:.0f} 秒")
    if pool:
        pool.close(); pool.join()
    _LIFT.clear()
    if printer:
        printer(f"补抬脚高度：{len(K)} 段里改了 {n} 段，{time.time() - t0:.0f} 秒")


def fit_chain(train, mjcf, steps=4000, batch=256, lr=1e-3, seed=0, ankle_w=10.0, w_fk=400.0, w_vel=0.05, w_slide=20.0, w_ground=4000.0, w_rot=1.0, w_acc=300.0,
              p_no_prev=0.1, feat="v2", d=768, layers=3, arrivals=None, printer=print, log_every=500, device="cpu", workers=0, save_every=0, save_path=None, aug=None, arch=None, prev_noise=(1.0, 1.0), zero_joints=None, heading="raw", mirror=False, yaw_p=None, low_share=0.0, init=None, boost=None, boost_share=0.0, stamp=0.0):
    """连续三拍。第一拍的前帧用真值加扰动（p_no_prev 的概率没有前帧，模拟刚启动），后两拍的前帧用网络自己前面的输出（不回传梯度）。

    w_acc：相邻三帧关节角二阶差分的误差（弧度²）的权重。device：“cpu”或“cuda”“cuda:1”。workers：并行取样的子进程数。
    save_every、save_path：每隔这么多步存一次当前的网络（训练中断了也有东西可用）。
    arch：网络结构（model.make_net）；不给就是全连接残差网络，dict(kind="seq", e=…, c=…, n_t=…) 是逐样本编码再融合的版本。
    取样、标签编码、第一拍的前帧都在取样进程里算（ChainBatcher）；主进程里只有网络和正运动学，全在 device 上。
    """
    torch.manual_seed(seed)
    m = load_kinematic_model(mjcf)
    z_stand = group_stance_heights(train, m)                           # 各数据集各算各的站立脚高，写进每段的 z_stand；返回 BONES-SEED 的（没有就取第一个数据集的）
    if heading in ("stable", "hold"):
        add_stable_heading(train, printer, heading)                    # 要在起取样子进程之前算好
    mspec = None
    if mirror:
        mspec = mirror_spec(mjcf)
        assert mspec["error"] < 1e-4, f"这个机器人模型不能按“左右关节对调、横滚和偏航取反”来镜像（连杆位置差 {1000 * mspec['error']:.2f} mm）"
        if printer:
            printer(f"左右镜像：一半的样本镜像后再用（模型核对：镜像姿态的连杆位置差 {1e6 * mspec['error']:.0f} 微米）")
    make = lambda sd: ChainBatcher(RN.ChainSampler(train, n_ticks=3, seed=sd, version=feat, arrivals=arrivals, aug=aug, zero_joints=zero_joints, heading=heading, mirror=mspec, yaw_p=yaw_p, low_share=low_share, boost=boost, boost_share=boost_share, stamp=stamp), sd, p_no_prev, prev_noise)
    S = make(seed)
    feeder = Feeder(make, batch, workers, seed)                           # 子进程要在用到 GPU 之前起好
    dev = torch.device(device)
    fk = TorchFK(m).to(dev)
    names = fk.body_names[1:]
    wb = torch.tensor([ankle_w if any(k in n for k in ANKLE_KEYS) else 1.0 for n in names], device=dev); wb = wb / wb.mean()
    foot = [i for i, n in enumerate(names) if "ankle_roll" in n]
    NP = RN.N_PREV
    arch = dict(arch, K=S.K, F=RN.F_DIMS[feat]) if arch else None
    net = make_net(S.K * RN.F_DIMS[feat] + NP * RN.N_OUT + 1, RN.N_OUT, d, layers, arch).to(dev)
    T = lambda a: torch.as_tensor(a, dtype=torch.float32, device=dev)
    if init is not None:                                                  # 从已训好的网络接着训：结构、朝向方式、归一化都沿用它的
        assert (init["d"], init["layers"], init.get("arch"), init["feat"], init.get("heading", "raw")) == (d, layers, arch, feat, heading), "接着训的网络和这次的设置不一致"
        net.load_state_dict(init["state"])

    def pack(step):
        return dict(state={k: v.detach().cpu() for k, v in net.state_dict().items()}, kind="chain", K=S.K, k_len=S.k_len, d=d, layers=layers, feat=feat,
                    z_stand=z_stand, commit_s=RN.COMMIT_S, n_prev=NP, step=step, steps=steps, arch=arch,
                    zero_joints=None if zero_joints is None else [int(i) for i in zero_joints], prev_noise=list(prev_noise), heading=heading, mirror_aug=bool(mirror), low_share=low_share, label_scale="clip", boost=boost if boost_share > 0 else None, boost_share=boost_share)

    b = S.batch(20000)
    X0 = np.concatenate([b["X0"], b["prev_a"]], 1); Y0 = np.concatenate([b["T0"], b["T1"], b["T2"]])
    if init is None:
        with torch.no_grad():
            net.x_mean.copy_(T(X0.mean(0))); net.x_std.copy_(T(X0.std(0) + 1e-3))
            net.y_mean.copy_(T(Y0.mean(0))); net.y_std.copy_(T(Y0.std(0) + 1e-3))
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=min(0.5, max(0.05, 3.0 / steps)))
    t0 = time.time()
    try:
        for it in range(steps):
            b = {k: T(v) for k, v in feeder.get().items()}
            O, Yw, c, has, zs = b["origin"], b["yaw"], b["c"], b["has"][:, None], b["zs"][:, None]
            one = torch.ones_like(has)
            to = lambda y, i, j: reframe(y, O[i], Yw[i], O[j], Yw[j], c)
            ya = net(torch.cat([b["X0"], b["prev_a"]], 1))
            pa_b = to(ya.detach(), 0, 1)                                    # 第一拍的输出，换到第二拍的朝向系里
            yb = net(torch.cat([b["X1"], pa_b, has * b["q1_b"] + (1 - has) * pa_b, one], 1))   # 刚启动的行：更早的那一帧也用第一拍的输出
            yc = net(torch.cat([b["X2"], to(yb.detach(), 1, 2), to(ya.detach(), 0, 2), one], 1))
            ys, ts = [ya, yb, yc], [b["T0"], b["T1"], b["T2"]]
            l_out = sum((((y - t) / net.y_std) ** 2).mean() for y, t in zip(ys, ts)) * (2 / 3)
            # 三拍的预测和三拍的标签拼成一批，一次算完正运动学：在 GPU 上，耗时取决于调用了多少次小算子，和一批有多少行几乎无关
            Yall = torch.cat(ys + ts, 0); nB = len(ya)
            Pall, Rall = fk(Yall[:, :3], rot6d_to_mat(Yall[:, 3:9]), Yall[:, 9:], return_rot=True)
            pr = [(Pall[i * nB:(i + 1) * nB], Rall[i * nB:(i + 1) * nB]) for i in range(3)]
            lb = [(Pall[i * nB:(i + 1) * nB].detach(), Rall[i * nB:(i + 1) * nB].detach()) for i in range(3, 6)]
            l_fk = sum((wb[None, :, None] * (p[0] - l[0]) ** 2).mean() for p, l in zip(pr, lb)) * (2 / 3)
            pw = [_to_world(p[0], O[i], Yw[i], c) for i, p in enumerate(pr)]; lw = [_to_world(l[0], O[i], Yw[i], c) for i, l in enumerate(lb)]
            l_vel = l_slide = l_ground = 0.0; con_share = 0.0
            for i in (0, 1):
                v_pred, v_true = (pw[i + 1] - pw[i]) / RN.STEP_S, (lw[i + 1] - lw[i]) / RN.STEP_S
                l_vel = l_vel + (wb[None, :, None] * (v_pred - v_true) ** 2).mean() / 2
                con = ((v_true[:, foot, :2].norm(dim=-1) < 0.05) & (lb[i + 1][0][:, foot, 2] < zs + 0.03)).float()   # 脚踩实：几乎不动，且不高于这个数据集的站立脚高 3 cm
                con_share = con_share + float(con.mean()) / 2
                nc = con.sum().clamp_min(1.0)
                l_slide = l_slide + (con * (v_pred[:, foot, :2] ** 2).sum(-1)).sum() / nc / 2
                l_ground = l_ground + (con * ((pr[i][0][:, foot, 2] - lb[i][0][:, foot, 2]) ** 2 + (pr[i + 1][0][:, foot, 2] - lb[i + 1][0][:, foot, 2]) ** 2)).sum() / nc / 2
            l_rot = sum(((p[1][:, foot] - l[1][:, foot]) ** 2).sum((-1, -2)).mean() for p, l in zip(pr, lb)) * (2 / 3)
            dd = lambda a: torch.cat([a[0][:, 2:3] - 2 * a[1][:, 2:3] + a[2][:, 2:3], a[0][:, 9:] - 2 * a[1][:, 9:] + a[2][:, 9:]], 1)   # 根高度和关节角的二阶差分
            l_acc = ((dd(ys) - dd(ts)) ** 2).mean()
            ramp = min(1.0, it / max(1.0, 0.15 * steps))
            loss = l_out + w_fk * l_fk + w_vel * l_vel + ramp * (w_slide * l_slide + w_ground * l_ground + w_rot * l_rot + w_acc * l_acc)
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0); opt.step(); sched.step()
            if log_every and (it % log_every == 0 or it == steps - 1):
                el = time.time() - t0
                printer(f"step {it:6d}  loss {loss.item():.4f}  out {l_out.item():.4f}  link rms {1000 * (l_fk.item() / 2) ** 0.5:.1f} mm  vel rms {l_vel.item() ** 0.5:.3f} m/s  "
                        f"stance slide {100 * float(l_slide.detach()) ** 0.5:.1f} cm/s  planted {100 * con_share:.0f}%  2nd-diff err {1000 * l_acc.item() ** 0.5:.2f} mrad  {el:.0f}s  {(it + 1) / max(el, 1e-9):.1f} step/s")
            if save_every and save_path and it and it % save_every == 0:
                torch.save(pack(it), save_path)
    finally:
        feeder.close()
    return pack(steps)


def make_anchor(mjcf_model, z_stand, k=0.05, v_th=0.04, h_margin=0.025):
    """支撑脚定根：脚踩实的时候，根的水平位置由支撑脚反算，关节角不动。返回 f(上一帧已定下的 qpos, 这一帧网络给的 qpos) → 调整后的 qpos。

    “踩实”的程度 = 脚低（脚的连杆高度 < 站立高度 + h_margin）且几乎不动（相对上一帧的水平速度 < v_th），用平滑的权重。
    两只脚都踩实时按权重折中。k：每拍保留多少网络自己的根位置（0.05 表示 95% 跟支撑脚、5% 跟网络），防止根的位置长期走偏。
    """
    import mujoco
    data = mujoco.MjData(mjcf_model)
    ank = [b for b in range(mjcf_model.nbody) if "ankle_roll" in (mujoco.mj_id2name(mjcf_model, mujoco.mjtObj.mjOBJ_BODY, b) or "")]
    sig = lambda x: 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))

    def feet(q):
        data.qpos[:] = q; mujoco.mj_kinematics(mjcf_model, data); return data.xpos[ank].copy()

    def anchor(q_prev, q):
        a, b = feet(q_prev), feet(q)
        d = a[:, :2] - b[:, :2]                                             # 要让这只脚留在原地，根需要平移多少
        w = sig((z_stand + h_margin - b[:, 2]) / 0.008) * sig((v_th - np.linalg.norm(d, axis=1) / RN.STEP_S) / 0.01)
        W = w.sum()
        if W > 1e-3:
            q = q.copy(); q[:2] += (1.0 - k) * (w[:, None] * d).sum(0) / W * min(1.0, W)
        return q
    return anchor


def rollout_chain(net, ck, X, fr, anchor=None):
    """闭环回放：从第一拍起，前帧一直用网络自己已定下的输出。X (N, …) 是各拍的 PICO 特征，fr 是各拍的坐标信息。返回 (N, 36)。

    anchor：make_anchor 的返回值；给了就在每拍定下之前做“支撑脚定根”（定下的是调整后的姿态，下一拍的前帧也用它）。
    """
    N = len(X); qc = np.zeros((N, 36)); NP = int(ck.get("n_prev", RN.N_PREV)); k_len = float(ck["k_len"])
    for i in range(N):
        f = {k: v[i:i + 1] for k, v in fr.items()}
        if i == 0:
            pf = np.zeros((1, NP * RN.N_OUT + 1))
        else:
            pf = RN.prev_features([qc[max(i - 1 - j, 0)][None] for j in range(NP)], f, k_len)
        with torch.no_grad():
            y = net(torch.as_tensor(np.concatenate([X[i:i + 1], pf], 1), dtype=torch.float32)).numpy()
        q = RN.decode_output(y, f, k_len)[0]
        qc[i] = anchor(qc[i - 1], q) if (anchor is not None and i > 0) else q
    return qc


def ping_pong(pair, passes=5):
    """把一段动作正放、倒放交替接起来，得到一段更长的连续动作（折返处速度会突然反向）。只用来检查闭环回放会不会越走越偏。

    做法：新的时刻 u 折回到原片段的 [0, T] 上（三角波）再取值，两条时间轴都保持等间隔，人和机器人不会错位。
    """
    t_h, t_r = np.asarray(pair["t_h"]) - pair["t_h"][0], np.asarray(pair["t_r"]) - pair["t_r"][0]
    T = min(t_h[-1], t_r[-1]) - 1e-6
    fold = lambda u: T - np.abs(np.mod(u, 2 * T) - T)
    out = dict(pair)
    out["t_h"] = np.arange(0, passes * T, t_h[1] - t_h[0]); out["P"] = RN.interp_points(t_h, pair["P"], fold(out["t_h"]))
    out["t_r"] = np.arange(0, passes * T, t_r[1] - t_r[0]); out["qpos"] = RN.interp_qpos(t_r, pair["qpos"], fold(out["t_r"]))
    return out


# ---------------------------------------------------------------- 命令行：在真实配对数据上训练接续版

def parse_mix(text):
    """"bones_seed=0.4,lafan=0.2" → {名字: 权重}。"""
    out = {}
    for part in (text or "").split(","):
        if part.strip():
            k, _, v = part.partition("="); out[k.strip()] = float(v)
    return out


def set_group_weights(pairs, mix, printer=print):
    """按数据集设取样权重：每个数据集被取到的总概率 = mix 里给的权重（归一化后），数据集内部按时长。没给 mix 就全部按时长。"""
    dur = {}
    for p in pairs:
        dur[p["group"]] = dur.get(p["group"], 0.0) + min(p["t_h"][-1], p["t_r"][-1])
    if not mix:
        for p in pairs:
            p["w"] = 1.0
        share = {g: d / sum(dur.values()) for g, d in dur.items()}
    else:
        mix = dict(mix); rest = mix.pop("rest", None); mix.update({g: rest for g in dur if g not in mix} if rest is not None else {})      # rest=0.01：没点名的数据集每个给这么多
        unknown = [g for g in mix if g not in dur]; missing = [g for g in dur if g not in mix]
        if missing:
            raise SystemExit(f"--mix 里没给这些数据集的权重：{missing}。数据里的数据集：{sorted(dur)}")
        if unknown:                                                        # 试跑只抽一部分片段时，小数据集可能一段都没抽到
            printer(f"  注意：--mix 里的 {unknown} 在这次读到的数据里没有，按剩下的数据集归一化")
        tot = sum(mix[g] for g in dur)
        for p in pairs:
            p["w"] = mix[p["group"]] / tot / dur[p["group"]]
        share = {g: mix[g] / tot for g in dur}
    for g in sorted(dur):
        printer(f"  {g}: {sum(p['group'] == g for p in pairs)} 段，{dur[g] / 3600:.1f} 小时，取样占比 {100 * share[g]:.1f}%")


def main(argv=None):
    """python -m pico2g1.train_rotonet --pairs ~/roto_pairs [~/roto_pairs_other] --mjcf <求解时用的 G1 模型.xml> --out runs/rotonet_real --device cuda"""
    import json
    ap = argparse.ArgumentParser(description="训练 roto 风格的重定向网络（只估一次 + 接续前两帧）")
    ap.add_argument("--pairs", required=True, nargs="+", help="配对数据的目录，可以给几个（tools/make_roto_pairs.py 和 pico2g1/inverse.py 的输出）")
    ap.add_argument("--mix", default=None, help="各数据集的取样权重，如 bones_seed=0.4,lafan=0.2,…；不给就按时长")
    ap.add_argument("--mjcf", required=True, help="roto 求解时用的机器人模型（关节顺序要和 qpos 一致）")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=60000); ap.add_argument("--batch", type=int, default=1024); ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--d", type=int, default=768); ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--arch", choices=("mlp", "seq"), default="mlp", help="mlp：样本直接拼起来过全连接残差网络；seq：每个样本先过同一个小编码器再合并")
    ap.add_argument("--enc", type=int, default=192, help="seq：逐样本编码器的中间宽度"); ap.add_argument("--tok", type=int, default=48, help="seq：每个样本编码成多少个数")
    ap.add_argument("--tconv", type=int, default=0, help="seq：时间残差块（一维卷积）的个数")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu"); ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None, help="随机只用这么多段（试跑用）")
    ap.add_argument("--max-check-mm", type=float, default=None, help="脚踝核对超过这个值的片段不用")
    ap.add_argument("--val-frac", type=float, default=0.02); ap.add_argument("--eval-clips", type=int, default=200, help="每个数据集最多评估这么多段")
    ap.add_argument("--save-every", type=int, default=5000); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--noise-mm", type=float, default=0.5, help="训练时给输入的每个点加的位置噪声的上限（毫米）。真实 PICO：静止约 0.02，运动中不超过 0.6")
    ap.add_argument("--slide-weight", type=float, default=20.0, help="防滑损失的权重")
    ap.add_argument("--acc-weight", type=float, default=300.0, help="相邻三帧加速度误差的权重（压抖动）")
    ap.add_argument("--prev-noise-max", type=float, default=15.0, help="训练时给“已定下的前帧”加的扰动最大放大到多少倍（1 倍约是关节 1°、位置 6 mm）。太小会让网络照抄前帧，闭环时误差越积越大")
    ap.add_argument("--heading", choices=("raw", "stable", "hold"), default="raw",
                    help="坐标系的朝向：raw = 每帧由髋连线算（侧躺、侧翻时会乱转）；stable = 髋连线竖起来时保持住，之后慢慢转回去；"
                         "hold = 保持住，髋连线放平后一步接回（姿势可信时和 raw 完全相同）。后两种在保持的时刻加随机转角训练")
    ap.add_argument("--yaw-aug", type=float, default=None, help="姿势可信的样本里也给坐标系加随机转角的比例；不给：stable 是 0.05，hold 是 0")
    ap.add_argument("--mirror", action="store_true", help="训练时随机把一半的样本左右镜像（人和机器人一起）")
    ap.add_argument("--zero-wrist", action="store_true", help="手腕关节不让网络学（标签里置零）；运行时手腕由 PICO 的手朝向另外算")
    ap.add_argument("--fix-human", action="store_true", help="训练前修正人体这边的腿长（反推数据集）和地面高度（见 repair_pairs）；留出片段也同样修")
    ap.add_argument("--low-share", type=float, default=0.0, help="另外专门从跪、爬、趴、躺的时刻取这么大比例的样本")
    ap.add_argument("--boost", default="fall|stumble|push|trip|slip|getup|get_up|tumble|roll|crawl", help="名字符合这个正则的片段，用 --boost-share 多取")
    ap.add_argument("--boost-share", type=float, default=0.0, help="另外拿这么大比例的样本专门取 --boost 的片段")
    ap.add_argument("--stamp-ms", type=float, default=0.0, help="输入样本标的时刻随机差这么多毫秒（标准差；每个样本各自随机，全身一样）：真机 PICO 约 4 毫秒，不学的话会当成腿在抖")
    ap.add_argument("--lift-feet", type=float, default=0.0, help="走、跑时标签里的摆动脚补到真人（按腿长比）的几倍高（lift.py）；0 不补")
    ap.add_argument("--fine-labels", action="store_true", help="标签用三次样条加密一倍再取（见 fine_labels）")
    ap.add_argument("--init", default=None, help="从这个已训好的网络接着训（结构要一致）")
    a = ap.parse_args(argv)
    out = os.path.expanduser(a.out); os.makedirs(out, exist_ok=True)
    log = open(os.path.join(out, "train.log"), "a", encoding="utf-8")

    def say(msg):
        print(msg, flush=True); log.write(msg + "\n"); log.flush()

    say(f"参数：{vars(a)}")
    pairs = load_pairs(a.pairs, max_check_mm=a.max_check_mm, qpos_dtype=np.float32, printer=say, sample=None if a.limit is None else (a.limit, a.seed))
    train, val = [], []
    for g in sorted({p["group"] for p in pairs}):                         # 每个数据集各自留出；小数据集多留一点比例，保证有东西可评估
        ps = [p for p in pairs if p["group"] == g]
        tr_, va_ = split_by_motion(ps, max(a.val_frac, min(0.2, 20.0 / max(len(ps), 1))), a.seed)
        train += tr_; val += va_
    if a.fix_human:                                                       # 先分留出、再修，留出的动作和以前各版完全一样
        nt = len(train); fixed = repair_pairs([dict(p, _val=i >= nt) for i, p in enumerate(train + val)], printer=say)
        train, val = [p for p in fixed if not p["_val"]], [p for p in fixed if p["_val"]]
    if a.boost_share > 0:
        hit = {}
        for p in train:
            if re.search(a.boost, p["name"], re.I):
                h = hit.setdefault(p["group"], [0, 0.0, p["name"]]); h[0] += 1; h[1] += float(p["t_h"][-1])
        say("多取的片段（--boost）：" + ("；".join(f"{g} {n} 段 {t / 60:.0f} 分钟（如 {e[-40:]}）" for g, (n, t, e) in sorted(hit.items())) or "一段都没有"))
    say(f"训练 {len(train)} 段，留出 {len(val)} 段；设备 {a.device}。训练数据的构成：")
    set_group_weights(train, parse_mix(a.mix), say)
    group_stance_heights(train, load_kinematic_model(a.mjcf), say)
    if a.fine_labels:
        fine_labels(train, say)
    if a.lift_feet > 0:
        lift_feet(train, a.mjcf, a.lift_feet, a.workers, say)
    zero = None
    if a.zero_wrist:
        import mujoco
        mm = mujoco.MjModel.from_xml_path(os.path.expanduser(a.mjcf))
        zero = [j - 1 for j in range(1, mm.njnt) if "wrist" in mujoco.mj_id2name(mm, mujoco.mjtObj.mjOBJ_JOINT, j)]
        say(f"手腕关节（{len(zero)} 个）不参与学习，标签里置零")
    ck = fit_chain(train, a.mjcf, steps=a.steps, batch=a.batch, lr=a.lr, seed=a.seed, d=a.d, layers=a.layers, device=a.device, workers=a.workers,
                   prev_noise=(1.0, a.prev_noise_max), zero_joints=zero,
                   heading=a.heading, mirror=a.mirror, yaw_p=a.yaw_aug, low_share=a.low_share, boost=a.boost, boost_share=a.boost_share, stamp=a.stamp_ms / 1000, init=None if a.init is None else torch.load(os.path.expanduser(a.init), map_location="cpu", weights_only=False), aug=dict(noise=(0.0, a.noise_mm / 1000.0)), w_slide=a.slide_weight, w_acc=a.acc_weight, arch=dict(kind="seq", e=a.enc, c=a.tok, n_t=a.tconv) if a.arch == "seq" else None, printer=say, log_every=max(1, min(500, a.steps // 20)), save_every=a.save_every, save_path=os.path.join(out, "rotonet_chain_partial.pt"))
    torch.save(ck, os.path.join(out, "rotonet_chain.pt"))
    say(f"已存 {os.path.join(out, 'rotonet_chain.pt')}；网络参数 {sum(v.numel() for k, v in ck['state'].items() if not k.endswith(('_mean', '_std'))) / 1e6:.2f} 百万")
    rng = np.random.default_rng(a.seed); res = {}
    keys = ("n_ticks", "open_loop_ankle_rms_mm", "current_frame_ankle_rms_mm", "current_frame_ankle_p99_mm", "far_frame_ankle_rms_mm_late", "current_frame_stance_slide_cm_s", "label_stance_slide_cm_s", "current_frame_leg_accel_ratio")
    for g in sorted({p["group"] for p in val}):
        ps = [p for p in val if p["group"] == g]
        pick = [crop_pair(ps[i], 20.0, rng) for i in rng.permutation(len(ps))[:a.eval_clips]]
        conds = ((("", {}), ("，不做支撑脚定根", dict(anchor=False)), ("，输入噪声 0.5 mm", dict(noise=5e-4)), ("，骨架改成 PICO 的比例", dict(pico_like=True)), ("，传输波动加重", dict(delay_mean=0.006)))
                 if g == "bones_seed" else (("", {}),))
        for tag, kw in conds:
            r = compare_reference_makers({"m": ck}, pick, a.mjcf, **{"anchor": True, **kw})["m"]
            res[g + tag] = r
            say(f"留出片段 {g}{tag}（{len(pick)} 段）: " + json.dumps({k: round(r[k], 2) for k in keys}, ensure_ascii=False)
                + "  各组关节误差（度）: " + json.dumps({k: round(v, 2) for k, v in r["current_frame_joint_rms_deg_by_group"].items()}))
    json.dump(res, open(os.path.join(out, "eval.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
