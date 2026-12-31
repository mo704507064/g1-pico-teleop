#!/usr/bin/env python3
"""摸清 BONES-SEED 的人体骨架文件（BVH）和 roto 的求解结果各是什么格式，用来设计“骨架 → PICO 24 点”的对齐。

    python3 bones_seed_probe.py <某个 .bvh 文件，或放 BVH 的目录> --roto ~/mimiclite_g1_roto/datasets/roto_bones_seed > probe.txt

只需要 numpy。打印的内容：骨架的关节表（名字、父关节、骨长、通道）、帧率和时长、零位姿态和第一帧里各关节的位置、
根的移动范围；给了 --roto 时，再找同名的 roto 结果，打印它的内容、帧率、时长和根的移动范围，方便核对两边是不是同一段动作。
不会输出动作数据本身。
"""
import argparse
import glob
import json
import os

import numpy as np

_AXIS = {"X": 0, "Y": 1, "Z": 2}


def load_bvh(path, max_frames=None):
    with open(path, encoding="utf-8", errors="replace") as f:
        text = f.read()
    head, sep, tail = text.partition("MOTION")
    if not sep:
        raise ValueError(f"{path}: 没有 MOTION 段，不是完整的 BVH 文件")
    tok = head.split()
    names, parents, offsets, channels = [], [], [], []
    stack, i, pending = [], 0, None
    while i < len(tok):
        t = tok[i]
        if t in ("ROOT", "JOINT"):
            pending = tok[i + 1]; i += 2
        elif t == "End" and i + 1 < len(tok) and tok[i + 1] == "Site":
            pending = (names[stack[-1]] if stack else "root") + "_end"; i += 2
        elif t == "{":
            names.append(pending); parents.append(stack[-1] if stack else -1)
            offsets.append([0.0, 0.0, 0.0]); channels.append([])
            stack.append(len(names) - 1); i += 1
        elif t == "}":
            stack.pop(); i += 1
        elif t == "OFFSET":
            offsets[stack[-1]] = [float(x) for x in tok[i + 1:i + 4]]; i += 4
        elif t == "CHANNELS":
            n = int(tok[i + 1]); channels[stack[-1]] = tok[i + 2:i + 2 + n]; i += 2 + n
        else:
            i += 1
    lines = tail.strip().splitlines()
    n_frames = frame_time = None
    k = 0
    while k < len(lines) and (n_frames is None or frame_time is None):
        s = lines[k].strip()
        if s.lower().startswith("frames:"):
            n_frames = int(s.split(":")[1])
        elif s.lower().startswith("frame time:"):
            frame_time = float(s.split(":")[1])
        k += 1
    if n_frames is None or frame_time is None:
        raise ValueError(f"{path}: MOTION 段里没有 Frames / Frame Time")
    rows = lines[k:k + (n_frames if max_frames is None else min(n_frames, max_frames))]
    n_ch = sum(len(c) for c in channels)
    motion = np.array([np.fromstring(r, sep=" ") for r in rows if r.strip()], dtype=np.float64) if rows else np.zeros((0, n_ch))
    if motion.size and motion.shape[1] != n_ch:
        raise ValueError(f"{path}: 每帧 {motion.shape[1]} 个数，骨架结构里是 {n_ch} 个通道")
    return dict(names=names, parents=np.array(parents), offsets=np.array(offsets), channels=channels,
                frame_time=frame_time, n_frames=n_frames, motion=motion.reshape(-1, n_ch))


def _axis_rot(axis, deg):
    """绕单个轴转 deg 度的旋转矩阵，deg 是 (T,)。"""
    a = np.radians(deg); c, s = np.cos(a), np.sin(a)
    R = np.zeros(a.shape + (3, 3)); k = _AXIS[axis]
    i, j = (k + 1) % 3, (k + 2) % 3
    R[..., k, k] = 1.0
    R[..., i, i] = c; R[..., i, j] = -s
    R[..., j, i] = s; R[..., j, j] = c
    return R


def fk(b, frames=None):
    """正运动学。frames 可以是切片或下标数组；默认全部帧。返回 (位置 (T, J, 3), 朝向 (T, J, 3, 3))。"""
    m = b["motion"] if frames is None else b["motion"][frames]
    T, J = len(m), len(b["names"])
    pos = np.zeros((T, J, 3)); rot = np.tile(np.eye(3), (T, J, 1, 1))
    col = 0
    for j in range(J):
        loc_t = np.tile(b["offsets"][j], (T, 1)); loc_r = np.tile(np.eye(3), (T, 1, 1))
        has_pos = False
        for ch in b["channels"][j]:
            v = m[:, col]; col += 1
            if ch.endswith("position"):
                if not has_pos:
                    loc_t = np.zeros((T, 3)); has_pos = True
                loc_t[:, _AXIS[ch[0].upper()]] = v
            elif ch.endswith("rotation"):
                loc_r = loc_r @ _axis_rot(ch[0].upper(), v)
            else:
                raise ValueError(f"不认识的通道 {ch}")
        p = b["parents"][j]
        if p < 0:
            pos[:, j], rot[:, j] = loc_t, loc_r
        else:
            pos[:, j] = pos[:, p] + np.einsum("tij,tj->ti", rot[:, p], loc_t)
            rot[:, j] = rot[:, p] @ loc_r
    return pos, rot


def _find_bvh(path):
    path = os.path.expanduser(path)
    if os.path.isfile(path):
        return path
    for d, _, files in os.walk(path):
        for f in sorted(files):
            if f.lower().endswith(".bvh"):
                return os.path.join(d, f)
    raise SystemExit(f"在 {path} 下面没有找到 .bvh 文件")


def _table(names, pos, fmt="{:9.3f}"):
    return "\n".join(f"  {j:3d} {n:28s} " + " ".join(fmt.format(v) for v in pos[j]) for j, n in enumerate(names))


def main(argv=None, printer=print):
    ap = argparse.ArgumentParser()
    ap.add_argument("bvh", help="一个 .bvh 文件，或者放 BVH 的目录（取找到的第一个）")
    ap.add_argument("--roto", default=None, help="roto 结果的数据集目录（里面有 manifest.json 和 motions/）")
    a = ap.parse_args(argv)
    path = _find_bvh(a.bvh)
    b = load_bvh(path, max_frames=20000)
    names, J = b["names"], len(b["names"])
    T = len(b["motion"])
    printer(f"BVH 文件: {path}")
    printer(f"关节 {J} 个（含末端点），每帧 {b['motion'].shape[1]} 个通道；文件里 {b['n_frames']} 帧，帧间隔 {b['frame_time']:.6f} s"
            f"（{1.0 / b['frame_time']:.2f} 帧/秒），时长 {b['n_frames'] * b['frame_time']:.2f} s")
    printer("\n== 骨架结构（offset 是相对父关节的位置，len 是骨长）")
    for j, n in enumerate(names):
        p = b["parents"][j]
        o = b["offsets"][j]
        printer(f"  {j:3d} {n:28s} parent={'-' if p < 0 else names[p]:24s} offset=({o[0]:8.3f},{o[1]:8.3f},{o[2]:8.3f}) len={np.linalg.norm(o):7.3f}"
                f" ch={' '.join(c[0] + c[1:4] for c in b['channels'][j])}")
    zero = dict(b, motion=np.zeros((1, b["motion"].shape[1])))
    rest, _ = fk(zero)
    ext = rest[0].max(0) - rest[0].min(0)
    printer(f"\n== 零位姿态（所有通道为 0）各关节的位置；三个轴上的跨度 = ({ext[0]:.2f}, {ext[1]:.2f}, {ext[2]:.2f})，"
            f"最大的那个轴多半是竖直方向，数值大小说明长度单位（身高约 1.7 是米，约 170 是厘米）")
    printer(_table(names, rest[0]))
    if T:
        pos, rot = fk(b, slice(0, T, max(1, T // 400)))
        printer("\n== 第一帧各关节的世界位置")
        printer(_table(names, pos[0]))
        root = pos[:, 0]
        printer(f"\n== 根关节（{names[0]}）在整段里的范围： 最小 ({root.min(0)[0]:.3f}, {root.min(0)[1]:.3f}, {root.min(0)[2]:.3f})"
                f"  最大 ({root.max(0)[0]:.3f}, {root.max(0)[1]:.3f}, {root.max(0)[2]:.3f})")
        low = pos.reshape(-1, 3).min(0)
        printer(f"   全身所有关节的最低点（按轴）： ({low[0]:.3f}, {low[1]:.3f}, {low[2]:.3f})   ← 竖直轴上的这个值大致是地面高度")
        printer(f"   第一帧根的朝向矩阵（列是根自己的三个轴在世界里的方向）：\n{np.round(rot[0, 0], 3)}")
    if a.roto:
        root_dir = os.path.expanduser(a.roto)
        printer(f"\n== roto 结果: {root_dir}")
        mf = os.path.join(root_dir, "manifest.json")
        if os.path.exists(mf):
            m = json.load(open(mf))
            for k, v in m.items():
                s = json.dumps(v, ensure_ascii=False)
                printer(f"  manifest.{k}: {s if len(s) < 700 else s[:700] + ' …(共 %d 字符)' % len(s)}")
        else:
            printer("  没有 manifest.json")
        stem = os.path.splitext(os.path.basename(path))[0]
        hits = sorted(glob.glob(os.path.join(root_dir, "motions", "**", stem + "*.npz"), recursive=True))
        if not hits:
            some = sorted(glob.glob(os.path.join(root_dir, "motions", "**", "*.npz"), recursive=True))[:5]
            printer(f"  没有找到名字以 {stem} 开头的结果文件。这里的文件名是这样的：")
            for s in some:
                printer("    " + os.path.relpath(s, root_dir))
            printer("  请挑一个和上面这些同名的 BVH 再跑一次，这样才能核对两边是不是同一段动作。")
        else:
            printer(f"  同名的结果文件 {len(hits)} 个，取第一个: {os.path.relpath(hits[0], root_dir)}")
            d = np.load(hits[0])
            for k in d.files:
                printer(f"    {k}: shape {d[k].shape} dtype {d[k].dtype}")
            if "qpos" in d.files:
                q = d["qpos"]
                printer(f"    qpos 根位置范围： 最小 {np.round(q[:, :3].min(0), 3)}  最大 {np.round(q[:, :3].max(0), 3)}")
                printer(f"    qpos 第一帧根位置 {np.round(q[0, :3], 3)}，根四元数 {np.round(q[0, 3:7], 3)}")
                printer(f"    帧数 {len(q)}；BVH 时长 {b['n_frames'] * b['frame_time']:.2f} s → 如果是同一段，结果的帧率应为 {len(q) / (b['n_frames'] * b['frame_time']):.2f} 帧/秒左右")
    return b


if __name__ == "__main__":
    main()
