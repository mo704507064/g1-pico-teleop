#!/usr/bin/env python3
"""给“roto 风格的重定向网络”生成训练用的配对数据：BONES-SEED 的人体骨架动作（BVH）↔ roto 求解出的 G1 关节角。
单个文件，只需要 numpy（核对那一步另需 mujoco，没有就跳过）。在放着 BONES-SEED 和 roto 结果的机器上运行。

    python3 make_roto_pairs.py --bvh-root <BONES-SEED 的 BVH 目录> --roto-root <roto 结果目录> --out pairs \
        --rig ~/.cache/roto/soma_rig.npz --mjcf <roto 仓库>/assets/unitree_g1/g1_retarget.xml --workers 32

  --roto-root  可以是 any4hdmi 数据集目录（里面有 motions/<日期>/<名字>.npz），也可以是 roto 的原始输出目录
  --rig        roto prepare 生成的 SOMA 骨架文件；骨长取它的（和 roto 的读法一致），尺寸比 s 也由它算
  --robot-dir  求解时用的机器人资产目录（例如 <roto 仓库>/assets/g1_lower）。尺寸比 s = 它的 soma_targets.npz 里的
               robot_height / 人的 T 姿态高度。做过“下半身高度校准”（fit_robot_height.py）的资产，robot_height 不是
               机器人的实际身高，必须从这里读，否则 s 是错的，位置和时间都对不上。
  --scale      直接给 s；roto 原始输出里有 info.scale 时以它为准
  --limit N    只做前 N 段（先用 200 段试一下）

每段动作写一个 npz：17 个解剖点（z 朝上、米、人体尺寸；帧率高于 --human-fps 的降到它附近，默认 60 帧/秒）、roto 的 qpos、两条时间轴。
时间：roto 结果的第 k 帧对应真人时间 k / (30·√s)。写完后做一项核对（给了 --mjcf 且装了 mujoco 时）：
机器人脚踝的水平位置对比“s × 人的脚踝”，按上面的时间关系对齐后应该只差几毫米；差得多说明这一段两边对不上
（不是同一段动作、被裁剪过、或者时间规则不对），结果记在 summary.jsonl 里，训练时可以按它筛掉。
"""
import argparse
import glob
import json
import os
import time
from multiprocessing import Pool

import numpy as np

ANAT = ["pelvis", "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle", "l_toe", "r_toe", "neck", "head",
        "l_sho", "r_sho", "l_elb", "r_elb", "l_wri", "r_wri"]
SOMA_MAP = dict(pelvis="Hips", l_hip="LeftLeg", r_hip="RightLeg", l_knee="LeftShin", r_knee="RightShin", l_ankle="LeftFoot",
                r_ankle="RightFoot", l_toe="LeftToeBase", r_toe="RightToeBase", neck="Neck1", head="Head", l_sho="LeftArm",
                r_sho="RightArm", l_elb="LeftForeArm", r_elb="RightForeArm", l_wri="LeftHand", r_wri="RightHand")
SOMA_TO_ZUP = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
G1_HEIGHT = 1.3226276636123657        # roto 的 assets/unitree_g1/soma_targets.npz 里的 robot_height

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

def soma_anat(bvh_path, rig):
    b = load_bvh(bvh_path)
    names = b["names"]
    col = 0
    for j, ch in enumerate(b["channels"]):
        if j == 0:
            b["motion"][:, col:col + len(ch)] = 0.0          # roto 不用 Root 的通道
        col += len(ch)
    if rig is not None:
        for n, tr in zip([str(x) for x in rig["public_joint_names"]], rig["public_local_translations"]):
            b["offsets"][names.index(n)] = tr * 100.0
    pos, _ = fk(b)
    P = pos[:, [names.index(SOMA_MAP[n]) for n in ANAT]] * 0.01
    return b["frame_time"], P @ SOMA_TO_ZUP.T


def _interp(P, dt, t):
    u = np.clip(np.asarray(t) / dt, 0, len(P) - 1 - 1e-9)
    i = np.floor(u).astype(int); w = (u - i)[:, None, None]
    return P[i] * (1 - w) + P[i + 1] * w


_G = {}


def _init(rig_path, mjcf, scale, human_fps, out, group=None):
    _G.update(rig=None if rig_path is None else dict(np.load(rig_path)), scale=scale, human_fps=human_fps, out=out, model=None, group=group)
    if mjcf:
        try:
            import mujoco
            _G["model"] = mujoco.MjModel.from_xml_path(mjcf)
            _G["ank"] = [mujoco.mj_name2id(_G["model"], mujoco.mjtObj.mjOBJ_BODY, n) for n in ("left_ankle_roll_link", "right_ankle_roll_link")]
        except Exception as e:                               # 没有 mujoco 或模型读不了：不做核对
            _G["model_error"] = f"{type(e).__name__}: {e}"


def one(job):
    stem, bvh, npz = job
    dst = os.path.join(_G["out"], stem + ".npz")
    if os.path.exists(dst):
        return dict(stem=stem, skipped=True)
    try:
        d = np.load(npz)
        q = d["qpos"].astype(np.float64)
        scale = _G["scale"]
        if "info" in d.files:
            scale = float(json.loads(str(d["info"])).get("scale", scale))
        fps = float(d["fps"]) if "fps" in d.files else 30.0
        dt_h, P = soma_anat(bvh, _G["rig"])
        dt_r = 1.0 / (fps * np.sqrt(scale))
        rec = dict(stem=stem, frames_h=int(len(P)), frames_r=int(len(q)), dur_h=float((len(P) - 1) * dt_h), dur_r=float((len(q) - 1) * dt_r), scale=scale)
        if _G["model"] is not None:                          # 核对：机器人脚踝 vs s × 人的脚踝
            import mujoco
            m = _G["model"]; data = mujoco.MjData(m)
            k = np.arange(0, len(q), 2); tk = k * dt_r; k = k[tk <= (len(P) - 1) * dt_h]; tk = k * dt_r
            rob = np.zeros((len(k), 2, 3))
            for i, kk in enumerate(k):
                data.qpos[:] = q[kk]; mujoco.mj_kinematics(m, data); rob[i] = data.xpos[_G["ank"]]
            hum = _interp(P, dt_h, tk)[:, [ANAT.index("l_ankle"), ANAT.index("r_ankle")]] * scale
            dd = rob - hum; dd = dd - np.median(dd, axis=0, keepdims=True)
            rec["ankle_check_mm"] = float(1000 * np.sqrt(np.mean(np.sum(dd[..., :2] ** 2, -1))))
        s = max(1, int(round((1.0 / dt_h) / _G["human_fps"])))      # 按这个文件自己的帧率降到 --human-fps 附近；本来就不高于它的不降
        lower = np.minimum(P[:, ANAT.index("l_ankle"), 2], P[:, ANAT.index("r_ankle"), 2])
        d_ = lambda a, b: np.linalg.norm(P[:, ANAT.index(a)] - P[:, ANAT.index(b)], axis=-1)
        leg = float(np.median(0.5 * (d_("l_hip", "l_knee") + d_("l_knee", "l_ankle") + d_("r_hip", "r_knee") + d_("r_knee", "r_ankle"))))
        np.savez_compressed(dst, P=P[::s].astype(np.float32), dt_h=np.float64(dt_h * s), qpos=q.astype(np.float32), dt_r=np.float64(dt_r),
                            scale=np.float64(scale), ground_z=np.float64(np.percentile(lower, 5)), leg=np.float64(leg),
                            ankle_check_mm=np.float64(rec.get("ankle_check_mm", np.nan)), **({"group": np.str_(_G["group"])} if _G.get("group") else {}))
        return rec
    except Exception as e:
        return dict(stem=stem, error=f"{type(e).__name__}: {e}")


def fit_scale(jobs, rig, mjcf, printer=print, n=16, used=None):
    """从数据本身估计尺寸比 s：s 同时决定位置的缩放和时间的压缩，扫描 s，取“机器人脚踝 vs s × 人脚踝”最小的那个。"""
    import mujoco
    m = mujoco.MjModel.from_xml_path(mjcf); data = mujoco.MjData(m)
    ank = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, x) for x in ("left_ankle_roll_link", "right_ankle_roll_link")]
    clips = []
    for _, bvh, npz in jobs[::max(1, len(jobs) // n)][:n]:
        d = np.load(npz); q = d["qpos"].astype(np.float64)[::2]
        fps = float(d["fps"]) if "fps" in d.files else 30.0
        rob = np.zeros((len(q), 2, 3)); yaw = np.zeros((len(q), 2))
        for i, qq in enumerate(q):
            data.qpos[:] = qq; mujoco.mj_kinematics(m, data); rob[i] = data.xpos[ank]
            for j in range(2):
                yaw[i, j] = np.arctan2(data.xmat[ank[j]][3], data.xmat[ank[j]][0])          # 脚的朝向（绕竖直轴）
        dt_h, P = soma_anat(bvh, rig)
        clips.append((rob, 2.0 / fps, dt_h, P[:, [ANAT.index("l_ankle"), ANAT.index("r_ankle")]], yaw))

    def err(sc):
        e = []
        for rob, dt_out, dt_h, H, _yaw in clips:
            tk = np.arange(len(rob)) * dt_out / np.sqrt(sc); ok = tk <= (len(H) - 1) * dt_h
            if ok.sum() < 5:
                continue
            dd = rob[ok] - _interp(H, dt_h, tk[ok]) * sc; dd = dd - np.median(dd, axis=0, keepdims=True)
            e.append(np.sum(dd[..., :2] ** 2, -1).ravel())
        return float(1000 * np.sqrt(np.mean(np.concatenate(e))))
    grid = np.arange(0.55, 1.1501, 0.01); e = [err(x) for x in grid]; best = grid[int(np.argmin(e))]
    fine = np.arange(best - 0.012, best + 0.0121, 0.001); e2 = [err(x) for x in fine]; best = float(fine[int(np.argmin(e2))])
    printer(f"从 {len(clips)} 段数据估计的尺寸比 s ≈ {best:.3f}（这时脚踝核对是 {min(e2):.1f} mm）")
    if used is not None:                                 # 详细诊断：在用的 s 附近误差怎么变；以及输入整体早/晚一点时误差怎么变
        printer("  s 附近的核对值（mm）：" + "  ".join(f"{used + d:.3f}: {err(used + d):.1f}" for d in (-0.03, -0.02, -0.01, 0.0, 0.01, 0.02, 0.03)))

        def err_lag(lag):
            e = []
            for rob, dt_out, dt_h, H, _yaw in clips:
                tk = np.arange(len(rob)) * dt_out / np.sqrt(used) + lag; ok = (tk >= 0) & (tk <= (len(H) - 1) * dt_h)
                if ok.sum() < 5:
                    continue
                dd = rob[ok] - _interp(H, dt_h, tk[ok]) * used; dd = dd - np.median(dd, axis=0, keepdims=True)
                e.append(np.sum(dd[..., :2] ** 2, -1).ravel())
            return float(1000 * np.sqrt(np.mean(np.concatenate(e))))
        printer("  人体时间整体错开时的核对值（mm）：" + "  ".join(f"{1000 * lag:+.0f} ms: {err_lag(lag):.1f}" for lag in (-0.08, -0.04, -0.02, 0.0, 0.02, 0.04, 0.08)))
        # 误差里有多少来自“常数偏移其实随脚转动”：改成在每一帧里去掉左右脚的平均偏移后再看
        e_w, e_s, e_z = [], [], []
        for rob, dt_out, dt_h, H, _yaw in clips:
            tk = np.arange(len(rob)) * dt_out / np.sqrt(used); ok = tk <= (len(H) - 1) * dt_h
            dd = rob[ok] - _interp(H, dt_h, tk[ok]) * used
            e_z.append((dd[..., 2] - np.median(dd[..., 2], axis=0, keepdims=True)).ravel())
            sep_r = np.linalg.norm(rob[ok][:, 0, :2] - rob[ok][:, 1, :2], axis=1); sep_h = np.linalg.norm((_interp(H, dt_h, tk[ok]) * used)[:, 0, :2] - (_interp(H, dt_h, tk[ok]) * used)[:, 1, :2], axis=1)
            e_s.append(sep_r - sep_h)
            mid = (dd[:, 0, :2] + dd[:, 1, :2]) / 2; e_w.append(np.linalg.norm(mid - np.median(mid, axis=0), axis=1))
        printer(f"  分解：两脚中点的水平差 rms {1000 * np.sqrt(np.mean(np.concatenate(e_w) ** 2)):.1f} mm；两脚间距之差 平均 {1000 * np.mean(np.concatenate(e_s)):+.1f} mm、"
                f"rms {1000 * np.sqrt(np.mean(np.concatenate(e_s) ** 2)):.1f} mm；高度差（去掉常数）rms {1000 * np.sqrt(np.mean(np.concatenate(e_z) ** 2)):.1f} mm")
        # 核对值去掉的是“每段一个固定的水平偏移”。如果机器人脚踝相对人脚踝的偏移其实是固定在脚上的（跟着脚转），
        # 片段越长、转向越多，核对值就越大，和配对得好不好无关。这里把偏移换到脚自己的朝向系里看。
        F, W, ST, turn, secs = [], [], [], [], []
        for rob, dt_out, dt_h, H, yaw in clips:
            tk = np.arange(len(rob)) * dt_out / np.sqrt(used); ok = tk <= (len(H) - 1) * dt_h
            if ok.sum() < 5:
                continue
            dd = (rob[ok] - _interp(H, dt_h, tk[ok]) * used)[..., :2]; c, s_ = np.cos(yaw[ok]), np.sin(yaw[ok])
            F.append(np.stack([c * dd[..., 0] + s_ * dd[..., 1], -s_ * dd[..., 0] + c * dd[..., 1]], -1))
            W.append(dd - np.median(dd, axis=0, keepdims=True))
            v = np.linalg.norm(np.diff(rob[ok][..., :2], axis=0, prepend=rob[ok][:1, :, :2]), axis=-1) / (dt_out / np.sqrt(used)); ST.append(v < 0.05)
            turn.append(float(np.degrees(np.ptp(np.unwrap(yaw[ok].mean(1)))))); secs.append(float(tk[ok][-1]))
        if F:
            F, W, ST = np.concatenate(F), np.concatenate(W), np.concatenate(ST)
            med = np.median(F, axis=0); G = F - med; rms = lambda x: 1000 * np.sqrt(np.mean(np.sum(x ** 2, -1)))
            printer(f"  片段长度中位数 {np.median(secs):.1f} 秒，一段里脚的朝向变化范围中位数 {np.median(turn):.0f}°")
            printer(f"  偏移在脚的朝向系里（毫米，前 / 左）：左脚 {1000 * med[0, 0]:+.1f} / {1000 * med[0, 1]:+.1f}，右脚 {1000 * med[1, 0]:+.1f} / {1000 * med[1, 1]:+.1f}")
            printer(f"  每段去掉一个固定的水平偏移后 rms {rms(W):.1f} mm（核对值的算法）；改成去掉“固定在脚上的偏移”后 rms {rms(G):.1f} mm，"
                    f"其中脚踩实的帧 {rms(G[ST]):.1f} mm、脚在动的帧 {rms(G[~ST]):.1f} mm")
    return best, min(e2)


def find_jobs(bvh_root, roto_root, printer=print):
    bvh = {}
    for d, _, files in os.walk(os.path.expanduser(bvh_root)):
        for f in files:
            if f.lower().endswith(".bvh"):
                bvh.setdefault(os.path.splitext(f)[0], []).append(os.path.join(d, f))
    root = os.path.expanduser(roto_root)
    base = os.path.join(root, "motions") if os.path.isdir(os.path.join(root, "motions")) else root
    jobs, missing = [], 0
    for f in sorted(glob.glob(os.path.join(base, "**", "*.npz"), recursive=True)):
        key, date = os.path.splitext(os.path.basename(f))[0], os.path.basename(os.path.dirname(f))
        c = bvh.get(key, [])
        if len(c) > 1:                                       # 同名的 BVH 有几个：取所在目录名和 roto 结果的日期目录相同的那个
            c = [x for x in c if os.path.basename(os.path.dirname(x)) == date] or c
        if not c:
            missing += 1
            continue
        jobs.append((f"{date}__{key}" if base != root or date else key, c[0], f))
    printer(f"BVH {sum(len(v) for v in bvh.values())} 个，roto 结果里能配上的 {len(jobs)} 段，配不上的 {missing} 段")
    return jobs


def main(argv=None, printer=print):
    ap = argparse.ArgumentParser()
    ap.add_argument("--bvh-root", required=True); ap.add_argument("--roto-root", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--rig", default=None); ap.add_argument("--mjcf", default=None); ap.add_argument("--scale", type=float, default=None)
    ap.add_argument("--robot-height", type=float, default=None); ap.add_argument("--robot-dir", default=None)
    ap.add_argument("--human-fps", type=float, default=60.0); ap.add_argument("--workers", type=int, default=8); ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--group", default=None, help="数据集名，写进每个配对文件（训练时按它分组留出、分别评估）；不给就是 bones_seed")
    ap.add_argument("--diagnose", action="store_true", help="不写数据，只在一部分片段上细看核对值：s 附近、时间错开、误差的分解")
    a = ap.parse_args(argv)
    rig_path = os.path.expanduser(a.rig) if a.rig else None
    scale = a.scale
    if a.robot_dir:
        t = np.load(os.path.join(os.path.expanduser(a.robot_dir), "soma_targets.npz"))
        a.robot_height = float(t["robot_height"])
        ext = f"，机器人本身的高度是 {float(t['robot_height_extent']):.4f} m" if "robot_height_extent" in t.files else ""
        printer(f"机器人资产 {a.robot_dir}：robot_height = {a.robot_height:.4f} m{ext}")
    elif a.robot_height is None:
        a.robot_height = G1_HEIGHT
        printer(f"没有给 --robot-dir，按 G1 原始资产的 robot_height = {G1_HEIGHT:.4f} m 算；如果求解时用的是校准过的资产，这个数是错的")
    if rig_path:
        r = np.load(rig_path)
        if "template_vertices" in r.files:
            s_rig = a.robot_height / float(np.ptp(r["template_vertices"][:, 1]))
            printer(f"由骨架文件算出的尺寸比 s = {s_rig:.4f}（机器人高度 {a.robot_height:.4f} m / 人的 T 姿态高度）")
            if scale and abs(scale - s_rig) > 0.005:
                printer(f"注意：--scale {scale} 和骨架文件算出的 {s_rig:.4f} 不一致，按 --scale 用")
            scale = scale or s_rig
        else:
            printer("骨架文件里没有 template_vertices，算不出尺寸比，要用 --scale 给")
    if not scale:
        raise SystemExit("需要 --rig 或 --scale")
    jobs = find_jobs(a.bvh_root, a.roto_root, printer)[:a.limit]
    if not jobs:
        raise SystemExit("没有能配上的片段：检查两个目录，以及 BVH 的文件名是否和 roto 结果的文件名相同")
    if a.diagnose:
        if not a.mjcf:
            raise SystemExit("--diagnose 需要 --mjcf")
        printer(f"诊断用的尺寸比 s = {scale:.4f}")
        return fit_scale(jobs, None if rig_path is None else dict(np.load(rig_path)), a.mjcf, printer, n=40, used=scale)
    out = os.path.expanduser(a.out); os.makedirs(out, exist_ok=True)
    t0, n_ok, n_err, checks = time.time(), 0, 0, []
    init = (rig_path, a.mjcf, scale, a.human_fps, out, a.group)
    pool = Pool(a.workers, initializer=_init, initargs=init) if a.workers > 1 else None
    if pool is None:
        _init(*init)
    results = pool.imap_unordered(one, jobs, chunksize=4) if pool else map(one, jobs)
    with open(os.path.join(out, "summary.jsonl"), "a", encoding="utf-8") as log:
        for i, rec in enumerate(results):
            if rec.get("skipped"):
                continue
            log.write(json.dumps(rec) + "\n")
            if "error" in rec:
                n_err += 1
                if n_err <= 5:
                    printer(f"  出错 {rec['stem']}: {rec['error']}")
            else:
                n_ok += 1
                if "ankle_check_mm" in rec:
                    checks.append(rec["ankle_check_mm"])
            if (i + 1) % 2000 == 0:
                printer(f"  {i + 1}/{len(jobs)}  {time.time() - t0:.0f}s")
    if pool:
        pool.close(); pool.join()
    printer(f"完成：写了 {n_ok} 段，出错 {n_err} 段，用时 {time.time() - t0:.0f} s，结果在 {out}")
    if checks:
        c = np.array(checks)
        printer(f"脚踝核对（机器人脚踝 vs s × 人的脚踝，水平、去掉常数偏移）：中位数 {np.median(c):.1f} mm，95% 分位 {np.percentile(c, 95):.1f} mm，"
                f"超过 20 mm 的 {int((c > 20).sum())} 段（{100 * (c > 20).mean():.1f}%）")
        if np.median(c) > 20 and a.mjcf:
            printer("核对没有通过。最常见的原因是尺寸比 s 不对（求解时用的机器人资产做过高度校准）。下面从数据本身估计 s：")
            try:
                best, e = fit_scale(jobs, None if rig_path is None else dict(np.load(rig_path)), a.mjcf, printer)
                if e < 15:
                    printer(f"用的 s = {scale:.4f}，数据支持的是 {best:.3f}。请删掉 {out} 后，用 --robot-dir 指到求解时的资产目录"
                            f"（或 --scale {best:.3f}）重新运行。")
                else:
                    printer("换 s 也对不上，问题不在尺寸比：可能两边不是同一段动作，或结果被裁剪过。")
            except Exception as ex:
                printer(f"估计 s 时出错：{type(ex).__name__}: {ex}")
    else:
        printer("没有做脚踝核对（没给 --mjcf，或者这个环境里没有 mujoco）。")
    return n_ok, n_err, checks


if __name__ == "__main__":
    main()
