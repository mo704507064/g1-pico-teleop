"""从机器人姿态反推完整的人体骨架动作（SOMA 骨架的 BVH），让“只有机器人姿态”的数据集也能交给 roto 重新求解。

和 inverse.py 的区别：inverse.py 只反推 17 个点，够训练重定向网络，但 roto 的输入是完整骨架（每个关节的旋转）。
这里反推的是 髋的位置和朝向 + 身体各关节的局部旋转，再写成和 BONES-SEED 同样结构的 BVH，roto 不用改就能读。

    # 1. 取一部分 BONES-SEED 片段，做成“机器人姿态 ↔ 骨架姿态”的训练数据（要有 make_roto_pairs.py 生成的配对目录）
    python -m pico2g1.skeleton_inverse build --pairs ~/roto_pairs --bvh-root ~/bones_seed/soma_uniform/bvh --out ~/skel_pairs --clips 20000 --workers 32
    # 2. 训练
    python -m pico2g1.skeleton_inverse train --data ~/skel_pairs --mjcf g1_retarget.xml --out skeleton_inverse.pt --device cuda
    # 3. 给其他数据集（any4hdmi 格式）写 BVH
    python -m pico2g1.skeleton_inverse apply --model skeleton_inverse.pt --out ~/other_bvh --dataset PKG/datasets/lafan ...
    # 4. 用 roto 求解这些 BVH（和处理 BONES-SEED 的流程相同）

和 roto 读 BVH 的规则一致：Root 的通道不用（写 0）；Hips 的平移是厘米；手指关节不用（写 0）；
旋转通道按文件里的顺序依次右乘；坐标 (x, y, z)_z朝上 = SOMA 的 (z, x, y)。

时间：机器人第 k 帧对应真人时间 k·dt_r（配对文件里的 dt_r，已含 roto 的时间规则）。
其他数据集的机器人动作按原速当作真人时间，写出的 BVH 和原动作等长；roto 求解后会按它的规则把动作加快 1/√s。
"""
import argparse
import glob
import json
import os
import time

import numpy as np
import torch

from . import rotonet as RN
from .bvh import _AXIS, _axis_rot, euler_from_matrix, load_bvh
from .inverse import ROOT_NAMES, list_motions, qpos_order, robot_features
from .model import Pico2G1

C = RN.SOMA_TO_ZUP                                                        # BVH 坐标 → z 朝上
N_IN = 33
FOOT_NAMES = ("LeftFoot", "RightFoot", "LeftToeBase", "RightToeBase")


def is_finger(name):
    return name not in ("LeftHand", "RightHand") and name.startswith(("LeftHand", "RightHand"))


def header_text(path):
    """BVH 文件里 MOTION 之前的部分（骨架结构），写新文件时原样照抄。"""
    with open(path, encoding="utf-8", errors="replace") as f:
        return f.read().partition("MOTION")[0]


def skeleton_of(b, header):
    """从读进来的 BVH 取骨架信息：要反推的身体关节（不含 Root、手指、End Site）及它们的父子关系、骨长、通道。"""
    names = b["names"]
    body = [j for j, n in enumerate(names) if j > 0 and b["channels"][j] and not is_finger(n)]
    assert names[body[0]] == "Hips", "第二个关节应当是 Hips"
    col, start = 0, []
    for ch in b["channels"]:
        start.append(col); col += len(ch)
    return dict(header=header, names=[names[j] for j in body], parent=[body.index(int(b["parents"][j])) if int(b["parents"][j]) in body else -1 for j in body],
                offset=(np.asarray(b["offsets"])[body] * 0.01).tolist(), n_channels=col, col=[start[j] for j in body],
                channels=[list(b["channels"][j]) for j in body])


def local_pose(b, sk):
    """BVH 的通道值 → 身体各关节的局部旋转 (T, J, 3, 3) 和 Hips 的平移 (T, 3)（厘米，BVH 坐标）。Hips 的旋转当作全局的（Root 不用）。"""
    m = b["motion"]; T = len(m)
    rot = np.tile(np.eye(3), (T, len(sk["names"]), 1, 1)); hips = np.zeros((T, 3))
    for k, (c0, chs) in enumerate(zip(sk["col"], sk["channels"])):
        for i, ch in enumerate(chs):
            v = m[:, c0 + i]
            if ch.endswith("position"):
                if k == 0:
                    hips[:, _AXIS[ch[0].upper()]] = v
            else:
                rot[:, k] = rot[:, k] @ _axis_rot(ch[0].upper(), v)
    return rot, hips


def mat6(R):
    return np.concatenate([R[..., :, 0], R[..., :, 1]], -1)


def encode_pose(rot, hips_cm, q, R_root, scale, ground_z):
    """骨架姿态 → 网络的输出 (N, 3 + 6·J)：髋在机器人根坐标系里的位置（人体尺度，站立脚踝高度为 0）、髋相对机器人根的朝向、其余关节的局部旋转。"""
    p = (np.asarray(hips_cm, np.float64) * 0.01) @ C.T
    p[:, 2] -= ground_z
    rel = p - np.asarray(q, np.float64)[:, :3] / scale
    pos = np.einsum("nji,nj->ni", R_root, rel)
    R = rot.copy(); R[:, 0] = np.einsum("nji,njk->nik", R_root, C[None] @ rot[:, 0])
    return np.concatenate([pos, mat6(R).reshape(len(R), -1)], 1)


def decode_pose(y, q, R_root, scale, ankle_h):
    """encode_pose 的逆。返回局部旋转 (N, J, 3, 3)（第 0 个是 Hips 在 BVH 坐标里的全局朝向）和 Hips 的平移（厘米）。ankle_h：站立时脚踝离地的高度。"""
    y = np.asarray(y, np.float64)
    J = (y.shape[1] - 3) // 6
    R = RN.rot6d_to_mat(y[:, 3:].reshape(len(y), J, 6))
    R[:, 0] = C.T[None] @ np.einsum("nij,njk->nik", R_root, R[:, 0])
    p = np.asarray(q, np.float64)[:, :3] / scale + np.einsum("nij,nj->ni", R_root, y[:, :3])
    p[:, 2] += ankle_h
    return R, (p @ C) * 100.0


def write_bvh(path, sk, rot, hips_cm, frame_time):
    """按 sk 的骨架结构写 BVH。Root 和手指的通道写 0。"""
    T = len(rot)
    m = np.zeros((T, sk["n_channels"]))
    for k, (c0, chs) in enumerate(zip(sk["col"], sk["channels"])):
        order = "".join(ch[0].upper() for ch in chs if ch.endswith("rotation"))
        ang = euler_from_matrix(rot[:, k], order)
        r = 0
        for i, ch in enumerate(chs):
            if ch.endswith("position"):
                m[:, c0 + i] = hips_cm[:, _AXIS[ch[0].upper()]] if k == 0 else sk["offset"][k][_AXIS[ch[0].upper()]] * 100.0
            else:
                m[:, c0 + i] = ang[:, r]; r += 1
    zero = ~np.any(m != 0.0, axis=0)
    fmt = ["%d" if z else "%.5f" for z in zero]                             # 全为 0 的列（Root、手指）写成 0，文件小一半
    with open(path, "w", encoding="utf-8") as f:
        f.write(sk["header"] + f"MOTION\nFrames: {T}\nFrame Time: {frame_time:.6f}\n")
        np.savetxt(f, m, fmt=fmt, delimiter=" ")


# ---------------------------------------------------------------- 训练数据：BONES-SEED 的 BVH + 配对文件里的机器人姿态

def _interp_pose(rot, hips, u):
    """按（可以是小数的）帧号 u 取姿态：旋转在相邻两帧之间线性混合后重新正交化，平移线性插值。"""
    u = np.clip(u, 0, len(rot) - 1 - 1e-9); i = np.floor(u).astype(int); w = u - i
    r6 = mat6(rot[i]) * (1 - w)[:, None, None] + mat6(rot[i + 1]) * w[:, None, None]
    return RN.rot6d_to_mat(r6), hips[i] * (1 - w)[:, None] + hips[i + 1] * w[:, None]


def _build_one(job):
    stem, bvh_path, pair_path, out = job
    dst = os.path.join(out, stem + ".npz")
    if os.path.exists(dst):
        return dict(stem=stem, skipped=True)
    try:
        d = np.load(pair_path)
        q = d["qpos"].astype(np.float64); dt_r = float(d["dt_r"]) if "dt_r" in d.files else float(d["t_r"][1] - d["t_r"][0])
        b = load_bvh(bvh_path)
        sk = skeleton_of(b, "")
        rot, hips = local_pose(b, sk)
        u = np.arange(len(q)) * dt_r / b["frame_time"]
        keep = u <= len(rot) - 1
        R, h = _interp_pose(rot, hips, u[keep])
        np.savez_compressed(dst, rot6=mat6(R).astype(np.float32), hips_cm=h.astype(np.float32), qpos=q[keep].astype(np.float32),
                            scale=np.float64(d["scale"]), ground_z=np.float64(d["ground_z"]), dt_r=np.float64(dt_r))
        return dict(stem=stem, frames=int(keep.sum()))
    except Exception as e:                                                # 一段出错不影响其他段，记下来
        return dict(stem=stem, error=f"{type(e).__name__}: {e}")


def find_bvh(bvh_root):
    out = {}
    for d, _, files in os.walk(os.path.expanduser(bvh_root)):
        for f in files:
            if f.lower().endswith(".bvh"):
                out.setdefault(os.path.splitext(f)[0], []).append(os.path.join(d, f))
    return out


def match_bvh(stem, bvh):
    """配对文件名 <日期>__<动作名> 或 <动作名> → BVH 路径。

    动作名自己也可能带 "__"，所以每个 "__" 的位置都试一遍（从第一个开始，和 roto 的切法一致），
    优先取“所在目录名等于日期”的那个 BVH；都对不上日期时取同名的第一个。
    """
    if stem in bvh:
        return bvh[stem][0]
    loose, i = None, stem.find("__")
    while i >= 0:
        date, key = stem[:i], stem[i + 2:]
        for x in bvh.get(key, []):
            if os.path.basename(os.path.dirname(x)) == date:
                return x
            loose = loose or x
        i = stem.find("__", i + 1)
    return loose


def build(pairs_dir, bvh_root, out, clips=20000, workers=8, seed=0, max_check_mm=20.0, printer=print):
    files = sorted(glob.glob(os.path.join(os.path.expanduser(pairs_dir), "*.npz")))
    pick = [files[i] for i in sorted(np.random.default_rng(seed).permutation(len(files))[:clips])]
    bvh = find_bvh(bvh_root); out = os.path.expanduser(out); os.makedirs(out, exist_ok=True)
    jobs, missing, bad, template = [], 0, 0, None
    for f in pick:
        stem = os.path.basename(f)[:-4]
        with np.load(f) as d:
            if "ankle_check_mm" in d.files and float(d["ankle_check_mm"]) > max_check_mm:
                bad += 1; continue
        p = match_bvh(stem, bvh)
        if p is None:
            missing += 1; continue
        template = template or p
        jobs.append((stem, p, f, out))
    if not jobs:
        raise SystemExit(f"没有能用的片段。配对目录里 {len(files)} 个文件，抽了 {len(pick)} 段：找不到 BVH 的 {missing} 段，脚踝核对超限的 {bad} 段。\n"
                         f"  配对文件名举例：{[os.path.basename(f)[:-4] for f in pick[:3]]}\n"
                         f"  --bvh-root 下找到 {sum(len(v) for v in bvh.values())} 个 BVH，文件名举例：{list(bvh)[:3]}，路径举例：{[v[0] for v in list(bvh.values())[:2]]}")
    b = load_bvh(template, max_frames=1)
    json.dump(skeleton_of(b, header_text(template)), open(os.path.join(out, "skeleton.json"), "w", encoding="utf-8"))
    printer(f"选了 {len(pick)} 段：能用 {len(jobs)} 段，找不到 BVH 的 {missing} 段，脚踝核对超限的 {bad} 段")
    t0, n_ok, n_err = time.time(), 0, 0
    if workers > 1:
        from multiprocessing import Pool
        pool = Pool(workers); results = pool.imap_unordered(_build_one, jobs, chunksize=4)
    else:
        pool, results = None, map(_build_one, jobs)
    for i, r in enumerate(results):
        if "error" in r:
            n_err += 1
            if n_err <= 5:
                printer(f"  出错 {r['stem']}: {r['error']}")
        elif not r.get("skipped"):
            n_ok += 1
        if (i + 1) % 2000 == 0:
            printer(f"  {i + 1}/{len(jobs)}  {time.time() - t0:.0f}s")
    if pool:
        pool.close()
    printer(f"完成：新写 {n_ok} 段，出错 {n_err} 段，用时 {time.time() - t0:.0f} s，结果在 {out}")


def load_data(data_dir, printer=print):
    """build 的输出 → 骨架信息 sk、各段的 (特征 X, 目标 Y, 名字)。"""
    data_dir = os.path.expanduser(data_dir)
    sk = json.load(open(os.path.join(data_dir, "skeleton.json"), encoding="utf-8"))
    clips = []
    for f in sorted(glob.glob(os.path.join(data_dir, "*.npz"))):
        d = np.load(f)
        q = d["qpos"].astype(np.float64)
        x, R = robot_features(q)
        rot = RN.rot6d_to_mat(d["rot6"].astype(np.float64))
        clips.append(dict(name=os.path.basename(f)[:-4], X=x.astype(np.float32), Y=encode_pose(rot, d["hips_cm"], q, R, float(d["scale"]), float(d["ground_z"])).astype(np.float32),
                          scale=float(d["scale"]), ground_z=float(d["ground_z"])))
    printer(f"读到 {len(clips)} 段，{sum(len(c['X']) for c in clips)} 帧")
    return sk, clips


class SkeletonFK(torch.nn.Module):
    """身体关节的正运动学（在机器人根坐标系里）：输入网络的输出 y (B, 3 + 6J)，返回各关节的位置 (B, J, 3)。"""

    def __init__(self, sk):
        super().__init__()
        self.parent = list(sk["parent"])
        self.register_buffer("off", torch.tensor(sk["offset"], dtype=torch.float32))

    def forward(self, y):
        from .robot_fk import rot6d_to_mat
        B, J = len(y), len(self.parent)
        R = rot6d_to_mat(y[:, 3:].reshape(B, J, 6))
        P, G = [y[:, :3]], [R[:, 0]]
        for j in range(1, J):
            p = self.parent[j]
            G.append(G[p] @ R[:, j]); P.append(P[p] + (G[p] @ self.off[j][None, :, None]).squeeze(-1))
        return torch.stack(P, 1)


def fit(sk, clips, steps=30000, batch=4096, lr=1e-3, d=768, layers=3, seed=0, device="cpu", w_pos=400.0, joint_names=None, printer=print, log_every=1000):
    torch.manual_seed(seed)
    dev = torch.device(device)
    X = torch.as_tensor(np.concatenate([c["X"] for c in clips])); Y = torch.as_tensor(np.concatenate([c["Y"] for c in clips]))
    net = Pico2G1(N_IN, Y.shape[1], d, layers).to(dev)
    with torch.no_grad():
        net.x_mean.copy_(X.mean(0)); net.x_std.copy_(X.std(0) + 1e-3); net.y_mean.copy_(Y.mean(0)); net.y_std.copy_(Y.std(0) + 1e-3)
    fk = SkeletonFK(sk).to(dev)
    w = torch.tensor([3.0 if n in FOOT_NAMES else 1.0 for n in sk["names"]], device=dev); w = w / w.mean()
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=min(0.5, max(0.05, 3.0 / steps)))
    g = torch.Generator().manual_seed(seed); t0 = time.time()
    for it in range(steps):
        i = torch.randint(0, len(X), (batch,), generator=g)
        x, y = X[i].to(dev), Y[i].to(dev)
        out = net(x)
        l_pos = (w[None] * ((fk(out) - fk(y)) ** 2).sum(-1)).mean()
        loss = (((out - y) / net.y_std) ** 2).mean() + w_pos * l_pos
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0); opt.step(); sched.step()
        if log_every and (it % log_every == 0 or it == steps - 1):
            printer(f"step {it:6d}  loss {loss.item():.4f}  joint position rms {1000 * l_pos.item() ** 0.5:.1f} mm  {time.time() - t0:.0f}s")
    Xn = X.numpy()
    return dict(state={k: v.detach().cpu() for k, v in net.state_dict().items()}, kind="skeleton_inverse", d=d, layers=layers, sk=sk, n_out=int(Y.shape[1]),
                scale=float(np.median([c["scale"] for c in clips])), ankle_h=float(np.median([c["ground_z"] for c in clips])),
                x_lo=np.percentile(Xn[:: max(1, len(Xn) // 200000)], 0.1, axis=0), x_hi=np.percentile(Xn[:: max(1, len(Xn) // 200000)], 99.9, axis=0),
                joint_names=list(joint_names) if joint_names is not None else None)


def load_model(ck, device="cpu"):
    ck = torch.load(ck, map_location="cpu", weights_only=False) if isinstance(ck, str) else ck
    net = Pico2G1(N_IN, ck["n_out"], ck["d"], ck["layers"]); net.load_state_dict(ck["state"]); net.eval()
    return ck, net.to(device)


def predict(ck, net, q, device="cpu", chunk=65536):
    """qpos (T, 36) → 局部旋转 (T, J, 3, 3)、Hips 平移（厘米）、每帧是否超出训练数据的姿态范围。"""
    x, R = robot_features(q)
    out = []
    with torch.no_grad():
        for i in range(0, len(x), chunk):
            out.append(net(torch.as_tensor(x[i:i + chunk], dtype=torch.float32, device=device)).cpu().numpy())
    rot, hips = decode_pose(np.concatenate(out), q, R, ck["scale"], ck["ankle_h"])
    return rot, hips, ((x < ck["x_lo"] - 0.05) | (x > ck["x_hi"] + 0.05)).any(1)


PARTS = (("腿（大腿、小腿）", ("Leg", "Shin")), ("脚（踝、趾）", ("Foot", "ToeBase", "ToeEnd")), ("躯干", ("Spine1", "Spine2", "Chest")),
         ("颈和头", ("Neck1", "Neck2", "Head", "HeadEnd", "Jaw", "Eye")), ("肩和手臂", ("Shoulder", "Arm", "ForeArm")), ("手腕", ("Hand",)))


def part_of(name):
    base = name[4:] if name.startswith("Left") else name[5:] if name.startswith("Right") else name
    for label, keys in PARTS:
        if base in keys:
            return label
    return "髋"


def evaluate(ck, clips, by_part=False):
    """留出片段上的反推精度：身体各关节和脚（踝、趾）的位置误差（均方根，毫米；在机器人根坐标系里比）。by_part：再按身体部位分别给出。"""
    ck, net = load_model(ck)
    names = ck["sk"]["names"]
    fk = SkeletonFK(ck["sk"]); foot = [i for i, n in enumerate(names) if n in FOOT_NAMES]
    X = torch.as_tensor(np.concatenate([c["X"] for c in clips])); Y = torch.as_tensor(np.concatenate([c["Y"] for c in clips]))
    with torch.no_grad():
        e = np.concatenate([(fk(net(X[i:i + 65536])) - fk(Y[i:i + 65536])).norm(dim=-1).numpy() for i in range(0, len(X), 65536)])
    rms = lambda a: 1000 * float(np.sqrt(np.mean(a ** 2)))
    out = dict(joint_rms_mm=rms(e), foot_rms_mm=rms(e[:, foot]), joint_p99_mm=1000 * float(np.percentile(e, 99)), n_clips=len(clips), n_frames=int(len(e)))
    if by_part:
        labels = [part_of(n) for n in names]
        out["by_part"] = {lab: dict(rms_mm=rms(e[:, [i for i, x in enumerate(labels) if x == lab]]),
                                    p99_mm=1000 * float(np.percentile(e[:, [i for i, x in enumerate(labels) if x == lab]], 99))) for lab in dict.fromkeys(labels)}
    return out


# ---------------------------------------------------------------- 其他数据集 → BVH

def convert_dataset(ck, net, root, out_dir, view=None, name=None, device="cpu", min_seconds=0.7, limit=None, printer=print):
    """给一个 any4hdmi 数据集的每段动作写一个 BVH：<out_dir>/<数据集名>/<数据集名>__<原路径>.bvh。"""
    man, mroot, rel = list_motions(root, view)
    name = name or os.path.basename(os.path.normpath(root))
    dt = float(man["timestep"]) if float(man.get("timestep", 0) or 0) > 0 else 1.0 / float(man["fps"])
    order = qpos_order(man["qpos_names"], ck["joint_names"])
    fps = int(round(1.0 / dt)) * (2 if dt > 1.0 / 45 else 1)               # 帧率低于 45 的按两倍帧率写；roto 用 round(1 / Frame Time) 当帧率
    dst_dir = os.path.join(out_dir, name); os.makedirs(dst_dir, exist_ok=True)
    n_ok = n_short = 0; frames = out_frames = 0; hours = 0.0; t0 = time.time(); stems = []
    with open(os.path.join(out_dir, "summary.jsonl"), "a", encoding="utf-8") as log:
        for r in rel[:limit]:
            q = np.load(os.path.join(mroot, r))["qpos"].astype(np.float64)[:, order]
            q[:, 3:7] /= np.linalg.norm(q[:, 3:7], axis=1, keepdims=True)
            T = (len(q) - 1) * dt
            if T < min_seconds:
                n_short += 1; continue
            t = np.arange(int(np.floor(T * fps)) + 1) / fps
            rot, hips, outside = predict(ck, net, RN.interp_qpos(np.arange(len(q)) * dt, q, t), device)
            stem = f"{name}__{r[:-4].replace(os.sep, '__')}"
            write_bvh(os.path.join(dst_dir, stem + ".bvh"), ck["sk"], rot, hips, 1.0 / fps)
            log.write(json.dumps(dict(stem=stem, group=name, root=os.path.abspath(root), source=r, frames=int(len(t)), fps=fps, source_timestep=dt, outside_share=float(outside.mean()))) + "\n")
            stems.append(f"{name}__{stem}")                               # roto run 的写法：<目录名>__<文件名>，对应 <bvh-root>/<目录名>/<文件名>.bvh
            n_ok += 1; frames += len(outside); out_frames += int(outside.sum()); hours += T / 3600.0
    with open(os.path.join(out_dir, "stems.txt"), "a", encoding="utf-8") as f:
        f.write("".join(x + "\n" for x in stems))
    res = dict(dataset=name, clips=n_ok, too_short=n_short, hours=round(hours, 2), fps=fps, outside_share=round(out_frames / max(frames, 1), 4), seconds=round(time.time() - t0, 1))
    printer(f"{name}：{n_ok} 段，{hours:.2f} 小时，按 {fps} 帧/秒写（太短的 {n_short} 段没有用）；超出 BONES-SEED 姿态范围的帧占 {100 * res['outside_share']:.1f}%")
    return res


# ---------------------------------------------------------------- roto 求解前后的对比

def _motion_stats(m, q, dt_slide, dt_speed, ank, z_low, jr, vlim):
    """一段机器人动作的质量指标。dt_slide：算脚滑动速度用的帧间隔（两个版本都按真人时间，才可比）；dt_speed：算关节速度用的帧间隔（按机器人实际播放的速度）。"""
    from .train_rotonet import body_positions
    b = body_positions(m, q)[:, ank]                                        # (T, 2, 3)
    v = np.linalg.norm(np.diff(b[..., :2], axis=0), axis=-1) / dt_slide
    low = b[..., 2] < z_low + 0.015
    down = low[1:] & low[:-1]                                               # 前后两帧脚都贴着地
    jv = np.abs(np.diff(q[:, 7:], axis=0)) / dt_speed
    return dict(slide=v[down], below=(b[..., 2] < z_low - 0.01).ravel(), out_range=((q[:, 7:] < jr[:, 0] - 0.01) | (q[:, 7:] > jr[:, 1] + 0.01)).any(1),
                over_speed=(jv > vlim).any(1) if vlim is not None else np.zeros(len(jv), bool), speed_ratio=(jv / vlim).max(1) if vlim is not None else np.zeros(len(jv)))


def compare_roto(bvh_out, roto_root, mjcf, scale, limit=None, printer=print):
    """按数据集对比“原来的机器人动作”和“roto 对反推骨架求解的结果”。

    bvh_out：apply 的输出目录（里面的 summary.jsonl 记着每段的来源）。roto_root：roto 的结果目录（按文件名 <stem>.npz 找，可以在子目录里）。
    scale：roto 的尺寸比 s（roto 的第 k 帧对应真人时间 k / (30·√s)）。
    指标：支撑脚滑动（两个版本都按真人时间算速度）、脚低于站立高度、关节超限位、关节超速（按各自实际播放的速度），以及两者在同一真人时刻的差别。
    """
    import mujoco
    from .train_rotonet import body_positions
    m = mujoco.MjModel.from_xml_path(os.path.expanduser(mjcf))
    names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(1, m.njnt)]
    bn = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) for b in range(1, m.nbody)]
    ank = [i for i, n in enumerate(bn) if "ankle_roll" in n]; legs = [i for i, n in enumerate(names) if any(k in n for k in ("hip", "knee", "ankle"))]
    jr = np.asarray(m.jnt_range[1:], float)
    try:                                                                   # G1 各关节的限速（仓库里 integration/sim2real/g1_motor_limits.py）；找不到就不报超速
        import importlib.util
        sp = importlib.util.spec_from_file_location("g1ml", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "integration", "sim2real", "g1_motor_limits.py"))
        g1ml = importlib.util.module_from_spec(sp); sp.loader.exec_module(g1ml)
        vlim = np.asarray(g1ml.g1_joint_vel_limits(names), float)
    except Exception:
        vlim = None
    found = {os.path.basename(f)[:-4]: f for f in glob.glob(os.path.join(os.path.expanduser(roto_root), "**", "*.npz"), recursive=True)}
    rows = [json.loads(ln) for ln in open(os.path.join(os.path.expanduser(bvh_out), "summary.jsonl"), encoding="utf-8") if ln.strip()]
    rows = list({r["stem"]: r for r in rows}.values())
    dt_h = 1.0 / (30.0 * np.sqrt(scale)); out = {}; orders = {}
    for g in sorted({r["group"] for r in rows}):
        acc = {k: {x: [] for x in ("slide", "below", "out_range", "over_speed", "speed_ratio")} for k in ("before", "after")}
        dj, da, n_done = [], [], 0
        todo = [r for r in rows if r["group"] == g and r["stem"] in found][:limit]
        if not todo:
            continue
        qs = []
        for r in todo:
            if r["root"] not in orders:
                man = json.load(open(os.path.join(r["root"], "manifest.json"), encoding="utf-8"))
                orders[r["root"]] = (qpos_order(man["qpos_names"], names), os.path.join(r["root"], str(man.get("motions_subdir", "motions"))))
            order, mroot = orders[r["root"]]
            q0 = np.load(os.path.join(mroot, r["source"]))["qpos"].astype(np.float64)[:, order]; q0[:, 3:7] /= np.linalg.norm(q0[:, 3:7], axis=1, keepdims=True)
            q1 = np.load(found[r["stem"]])["qpos"].astype(np.float64)
            qs.append((q0, float(r["source_timestep"]), q1))
        heights = lambda k: np.concatenate([body_positions(m, q[k][:: max(1, len(q[k]) // 60)])[:, ank, 2].ravel() for q in qs[:40]])
        z0, z1 = float(np.percentile(heights(0), 5)), float(np.percentile(heights(2), 5))          # 各自的站立脚高
        for q0, dt0, q1 in qs:
            for k, q, dts, dtv, z in (("before", q0, dt0, dt0, z0), ("after", q1, dt_h, 1.0 / 30.0, z1)):
                st = _motion_stats(m, q, dts, dtv, ank, z, jr, vlim)
                for x in st:
                    acc[k][x].append(st[x])
            t = np.arange(len(q1)) * dt_h; t = t[t <= (len(q0) - 1) * dt0]
            if len(t) > 2:
                qa = RN.interp_qpos(np.arange(len(q0)) * dt0, q0, t); qb = q1[:len(t)]
                dj.append(np.degrees(qb[:, 7:][:, legs] - qa[:, 7:][:, legs]))
                da.append(np.linalg.norm(body_positions(m, qb)[:, ank] - body_positions(m, qa)[:, ank], axis=-1))
            n_done += 1
        cat = lambda a: np.concatenate([np.asarray(x).ravel() for x in a]) if a else np.zeros(0)
        res = dict(clips=n_done)
        for k in ("before", "after"):
            sl = cat(acc[k]["slide"])
            res[k] = dict(stance_slide_cm_s=100 * float(sl.mean()) if len(sl) else float("nan"), skating_share=float((sl > 0.05).mean()) if len(sl) else float("nan"),
                          foot_below_share=float(cat(acc[k]["below"]).mean()), out_of_range_share=float(cat(acc[k]["out_range"]).mean()),
                          over_speed_share=float(cat(acc[k]["over_speed"]).mean()), speed_ratio_p999=float(np.percentile(cat(acc[k]["speed_ratio"]), 99.9)) if vlim is not None else float("nan"))
        res["difference"] = dict(legs_rms_deg=float(np.sqrt(np.mean(cat(dj) ** 2))) if dj else float("nan"), ankle_rms_mm=1000 * float(np.sqrt(np.mean(cat(da) ** 2))) if da else float("nan"))
        out[g] = res
        f = lambda d, k: f"{d[k]:.2f}"
        printer(f"{g}（{n_done} 段）")
        for k, tag in (("before", "原来的动作"), ("after", "roto 求解后")):
            d = res[k]
            printer(f"  {tag}：支撑脚滑动 {f(d, 'stance_slide_cm_s')} cm/s，滑动超过 5 cm/s 的占 {100 * d['skating_share']:.1f}%，脚低于站立高度 1 cm 的帧 {100 * d['foot_below_share']:.2f}%，"
                    f"关节超限位的帧 {100 * d['out_of_range_share']:.2f}%，关节超速的帧 {100 * d['over_speed_share']:.2f}%（速度/限速的 99.9% 分位 {f(d, 'speed_ratio_p999')}）")
        printer(f"  两者在同一时刻的差别：腿部关节 {res['difference']['legs_rms_deg']:.2f}°，脚踝 {res['difference']['ankle_rms_mm']:.1f} mm")
    return out


def main(argv=None):
    from .train_rotonet import split_by_motion
    ap = argparse.ArgumentParser(description="从机器人姿态反推完整的人体骨架动作（BVH），供 roto 重新求解")
    sub = ap.add_subparsers(dest="cmd", required=True)
    bd = sub.add_parser("build")
    bd.add_argument("--pairs", required=True, help="tools/make_roto_pairs.py 的输出目录"); bd.add_argument("--bvh-root", required=True); bd.add_argument("--out", required=True)
    bd.add_argument("--clips", type=int, default=20000); bd.add_argument("--workers", type=int, default=8); bd.add_argument("--seed", type=int, default=0)
    tr = sub.add_parser("train")
    tr.add_argument("--data", required=True, help="build 的输出目录"); tr.add_argument("--mjcf", required=True, help="配对数据里 qpos 用的机器人模型（取关节名和顺序）")
    tr.add_argument("--out", required=True); tr.add_argument("--steps", type=int, default=30000); tr.add_argument("--batch", type=int, default=4096)
    tr.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu"); tr.add_argument("--seed", type=int, default=0)
    apx = sub.add_parser("apply")
    apx.add_argument("--model", required=True); apx.add_argument("--out", required=True)
    apx.add_argument("--dataset", action="append", required=True, help="any4hdmi 数据集目录；只用其中一个清单时写成 目录:清单的相对路径")
    apx.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu"); apx.add_argument("--limit", type=int, default=None, help="每个数据集只做前这么多段（试跑用）")
    ev = sub.add_parser("eval")
    ev.add_argument("--model", required=True); ev.add_argument("--data", required=True); ev.add_argument("--seed", type=int, default=0)
    cp = sub.add_parser("compare")
    cp.add_argument("--bvh-out", required=True, help="apply 的输出目录"); cp.add_argument("--roto-root", required=True, help="roto 的结果目录")
    cp.add_argument("--mjcf", required=True); cp.add_argument("--scale", type=float, required=True, help="roto 的尺寸比 s"); cp.add_argument("--limit", type=int, default=None)
    a = ap.parse_args(argv)
    if a.cmd == "eval":
        sk, clips = load_data(a.data)
        _, val = split_by_motion(clips, 0.05, a.seed)                       # 和 train 用同一种分法，留出的是同一批片段
        r = evaluate(os.path.expanduser(a.model), val, by_part=True)
        print(f"留出 {r['n_clips']} 段，{r['n_frames']} 帧：全部关节 {r['joint_rms_mm']:.1f} mm（99% 分位 {r['joint_p99_mm']:.1f}），脚 {r['foot_rms_mm']:.1f} mm")
        for lab, d in r["by_part"].items():
            print(f"  {lab}: 均方根 {d['rms_mm']:.1f} mm，99% 分位 {d['p99_mm']:.1f} mm")
        return
    if a.cmd == "compare":
        res = compare_roto(a.bvh_out, a.roto_root, a.mjcf, a.scale, a.limit)
        json.dump(res, open(os.path.join(os.path.expanduser(a.bvh_out), "compare.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        return
    if a.cmd == "build":
        build(a.pairs, a.bvh_root, a.out, a.clips, a.workers, a.seed)
    elif a.cmd == "train":
        import mujoco
        m = mujoco.MjModel.from_xml_path(os.path.expanduser(a.mjcf))
        names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(1, m.njnt)]
        sk, clips = load_data(a.data)
        train, val = split_by_motion(clips, 0.05, a.seed)
        print(f"训练 {len(train)} 段，留出 {len(val)} 段；设备 {a.device}", flush=True)
        ck = fit(sk, train, steps=a.steps, batch=a.batch, seed=a.seed, device=a.device, joint_names=names, printer=lambda s: print(s, flush=True))
        os.makedirs(os.path.dirname(os.path.abspath(os.path.expanduser(a.out))), exist_ok=True); torch.save(ck, os.path.expanduser(a.out))
        print("留出片段上的反推精度：", json.dumps({k: round(v, 3) for k, v in evaluate(ck, val).items()}), flush=True)
    else:
        ck, net = load_model(os.path.expanduser(a.model), a.device)
        out = os.path.expanduser(a.out); os.makedirs(out, exist_ok=True); rows = []
        for spec in a.dataset:
            root, _, view = spec.partition(":")
            rows.append(convert_dataset(ck, net, os.path.expanduser(root), out, view or None, device=a.device, limit=a.limit))
        json.dump(rows, open(os.path.join(out, "datasets.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(f"完成：共 {sum(r['clips'] for r in rows)} 段，{sum(r['hours'] for r in rows):.1f} 小时，BVH 在 {out}；给 roto run 用的清单是 {os.path.join(out, 'stems.txt')}")


if __name__ == "__main__":
    main()
