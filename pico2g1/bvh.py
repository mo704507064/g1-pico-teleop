"""读 BVH 骨架动作文件（BONES-SEED 的人体动作是这种格式），并做正运动学。

    b = load_bvh("clip.bvh")
    pos, rot = fk(b)            # pos (T, J, 3)、rot (T, J, 3, 3)：每帧各关节在文件自己的世界坐标系里的位置和朝向

约定（BVH 的通行做法）：
  - 旋转通道是角度（度），按文件里写的顺序依次右乘：通道顺序 Z X Y 表示 R = Rz · Rx · Ry。
  - 关节带位置通道时，位置通道就是它在父关节坐标系里的平移（代替 OFFSET）；不带时用 OFFSET。
  - "End Site" 也算一个关节，名字是 "<父关节名>_end"，没有通道。手尖、脚尖常常只在这里出现。
坐标轴朝向和长度单位由文件决定（常见的是 y 轴朝上、厘米），这里不做任何换算。
"""
import numpy as np

_AXIS = {"X": 0, "Y": 1, "Z": 2}


def euler_from_matrix(R, order):
    """旋转矩阵 (..., 3, 3) → 按 order（如 "ZYX"）依次右乘的三个角（度）：R = R_order[0](a) · R_order[1](b) · R_order[2](c)。"""
    i, j, k = (_AXIS[c] for c in order)
    assert len({i, j, k}) == 3, "只支持三个轴各出现一次的顺序"
    e = 1.0 if (j - i) % 3 == 1 else -1.0
    b = np.arcsin(np.clip(e * R[..., i, k], -1.0, 1.0))
    a = np.arctan2(-e * R[..., j, k], R[..., k, k])
    c = np.arctan2(-e * R[..., i, j], R[..., i, i])
    return np.degrees(np.stack([a, b, c], -1))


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


def describe(b):
    """骨架结构的文字说明：每个关节一行（名字、父关节、骨长、通道）。"""
    out = []
    for j, n in enumerate(b["names"]):
        p = b["parents"][j]
        out.append(f"{j:3d} {n:28s} parent={'-' if p < 0 else b['names'][p]:24s} offset=({b['offsets'][j][0]:8.3f},{b['offsets'][j][1]:8.3f},{b['offsets'][j][2]:8.3f})"
                   f" len={np.linalg.norm(b['offsets'][j]):7.3f} ch={' '.join(c[0] + c[1:4] for c in b['channels'][j])}")
    return "\n".join(out)
