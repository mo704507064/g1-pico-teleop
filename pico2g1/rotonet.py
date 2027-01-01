"""roto 风格的重定向网络：输入人体关键点（PICO 的 24 点，或 BONES-SEED 骨架换算出的同一组点），输出 roto 风格的 G1 qpos。

为什么不直接用 24 个点的位置：PICO 的骨架和 BONES-SEED 的骨架在髋宽、脊柱分节、锁骨、前臂上系统性不同
（docs/roto_net_alignment.md）。这里只用两套骨架里含义相同的 17 个解剖点，输入以骨段方向为主，位置量都除以腿长。

时间：所有量都在“真人的实际时间”上。roto 的结果第 k 帧对应人体时间 k / (30·√s)（s 是机器人和人的尺寸比，
roto 的 npz 里 info.scale）。训练样本按 PICO 的节奏取时刻（约 89 Hz，带抖动和丢包），输入和标签都插值到同一时刻。

脚踝：输入里单独有两只脚踝相对骨盆的位置和离地高度；损失里对机器人脚踝连杆的位置和帧间位移加权（train_rotonet.py）。
"""
import json

import numpy as np

ANAT = ["pelvis", "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle", "l_toe", "r_toe", "neck", "head",
        "l_sho", "r_sho", "l_elb", "r_elb", "l_wri", "r_wri"]
A = {n: i for i, n in enumerate(ANAT)}
SOMA_MAP = dict(pelvis="Hips", l_hip="LeftLeg", r_hip="RightLeg", l_knee="LeftShin", r_knee="RightShin", l_ankle="LeftFoot",
                r_ankle="RightFoot", l_toe="LeftToeBase", r_toe="RightToeBase", neck="Neck1", head="Head", l_sho="LeftArm",
                r_sho="RightArm", l_elb="LeftForeArm", r_elb="RightForeArm", l_wri="LeftHand", r_wri="RightHand")
PICO_MAP = dict(pelvis="Pelvis", l_hip="Left_Hip", r_hip="Right_Hip", l_knee="Left_Knee", r_knee="Right_Knee", l_ankle="Left_Ankle",
                r_ankle="Right_Ankle", l_toe="Left_Foot", r_toe="Right_Foot", neck="Neck", head="Head", l_sho="Left_Shoulder",
                r_sho="Right_Shoulder", l_elb="Left_Elbow", r_elb="Right_Elbow", l_wri="Left_Wrist", r_wri="Right_Wrist")
SOMA_TO_ZUP = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])   # roto 的约定：(x, y, z) = SOMA 的 (z, x, y)
# 骨段（起点, 终点）：只取方向
SEGS = [("l_hip", "l_knee"), ("r_hip", "r_knee"), ("l_knee", "l_ankle"), ("r_knee", "r_ankle"), ("l_ankle", "l_toe"), ("r_ankle", "r_toe"),
        ("l_sho", "l_elb"), ("r_sho", "r_elb"), ("l_elb", "l_wri"), ("r_elb", "r_wri"), ("pelvis", "neck"), ("neck", "head"),
        ("r_sho", "l_sho"), ("r_hip", "l_hip")]
# 特征有两版。v1：原点是骨盆点。v2（默认）：原点是左右髋的中点，躯干方向从髋中点指向颈，另加两只脚踝的速度。
# 改用髋中点的原因：真实 PICO 站立数据里，脚踝相对髋中点的位置和骨架数据相差 2% 腿长以内，相对骨盆点相差约 5%。
F_BASE = len(SEGS) * 3 + 6 + 6 + 1 + 2 + 2 + 1
F_DIMS = {"v1": F_BASE, "v2": F_BASE + 6}
F_FRAME = F_DIMS["v2"]                                    # 每个历史帧的特征数（默认版本）
N_OUT = 9 + 29
PICO_GAP_S, PICO_GAP_SD, PICO_DROP_P = 0.0112, 0.0015, 0.08   # 真实录制里 PICO 样本间隔的中位数、抖动和丢包比例


def feature_dim(K, version="v2"):
    return K * F_DIMS[version]


def body_origin(P, version="v2"):
    """特征和输出用的身体参考点 (..., 3)：v1 是骨盆点，v2 是左右髋的中点。"""
    return P[..., A["pelvis"], :] if version == "v1" else 0.5 * (P[..., A["l_hip"], :] + P[..., A["r_hip"], :])


def soma_anat(bvh_path, rig=None, max_frames=None):
    """BONES-SEED / SOMA 的 BVH → (时刻 (T,) 秒, 17 个解剖点 (T, 17, 3)，z 朝上、米、人体尺寸)。

    和 roto 的读法一致：Root 的通道不用；给了 rig（roto 的 soma_rig.npz）时骨长取 rig 的，不取 BVH 的 OFFSET。
    """
    from .bvh import fk, load_bvh
    b = load_bvh(bvh_path, max_frames=max_frames)
    names = b["names"]
    col = 0
    for j, ch in enumerate(b["channels"]):
        if j == 0:
            b["motion"][:, col:col + len(ch)] = 0.0
        col += len(ch)
    if rig is not None:
        r = np.load(rig) if isinstance(rig, (str, bytes)) or hasattr(rig, "__fspath__") else rig
        for n, tr in zip([str(x) for x in r["public_joint_names"]], r["public_local_translations"]):
            b["offsets"][names.index(n)] = tr * 100.0
    pos, _ = fk(b)
    P = pos[:, [names.index(SOMA_MAP[n]) for n in ANAT]] * 0.01
    return np.arange(len(P)) * b["frame_time"], P @ SOMA_TO_ZUP.T


def pico_anat(pos, names):
    """PICO 的 24 点位置 (T, 24, 3)（z 朝上，米）→ 17 个解剖点。"""
    names = [str(n) for n in names]
    return np.asarray(pos)[:, [names.index(PICO_MAP[n]) for n in ANAT]]


def leg_asymmetry(P):
    """左右小腿（膝→踝）长度的中位数 (左, 右)，米。PICO 的人体模型每次标定后骨长是固定的，但左右可能不一样。"""
    L = lambda a, b: float(np.median(np.linalg.norm(P[..., A[b], :] - P[..., A[a], :], axis=-1)))
    return L("l_knee", "l_ankle"), L("r_knee", "r_ankle")


def symmetrize_legs(P, shank=None):
    """把左右小腿调成一样长：踝点沿“膝→踝”的方向移动，脚尖点不动。返回 (新的 P, (左, 右) 原来的小腿长)。

    为什么需要：真实 PICO 录制里右小腿比左小腿短 7.8 mm（右脚相应长 7.6 mm），两脚都踩实时右踝始终比左踝高约 10 mm、右脚尖更朝下。
    网络把它当成“右脚跟略微抬起”，整个身体跟着抬高约 12 mm。训练用的骨架左右对称，所以在输入端先把它对称化。
    shank：(左, 右) 小腿长；不给就从 P 里量（运行时用开头一小段量好的固定值，别每帧重新量）。
    """
    P = np.array(P, np.float64); l, r = leg_asymmetry(P) if shank is None else shank; tgt = 0.5 * (l + r)
    for side, cur in (("l", l), ("r", r)):
        k, a_ = P[..., A[side + "_knee"], :], P[..., A[side + "_ankle"], :]
        v = a_ - k; P[..., A[side + "_ankle"], :] = k + v * (tgt / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9))
    return P, (l, r)


# ---- 左右镜像 ----
# 机器人左右对称，人体也按对称的骨架处理：把一段动作左右对调（关于前后—上下这个竖直面）仍然是一段合格的配对。
# 训练时随机镜像一半的样本：BONES-SEED 本来就带镜像片段，100STYLE、LAFAN1 和小数据集没有，网络对左右的反应也因此不对称
# （同一段动作和它的镜像分别过网络，脚踝位置相差约 7 mm，和网络的总误差同一量级）。
MIRROR_POINTS = np.array([A[("r_" + n[2:]) if n.startswith("l_") else ("l_" + n[2:]) if n.startswith("r_") else n] for n in ANAT])


def mirror_points(P):
    """人体点 (..., 17, 3) 的左右镜像：左右的点对调，y 取反。"""
    Q = np.array(P)[..., MIRROR_POINTS, :]; Q[..., 1] *= -1.0
    return Q


def mirror_qpos(q, perm, sign):
    """机器人 qpos (..., 7 + n) 的左右镜像。perm、sign 由模型的关节名得到（train_rotonet.mirror_spec）：左右关节对调，横滚、偏航关节取反。"""
    out = np.array(q, np.float64)
    out[..., 1] *= -1.0; out[..., 4] *= -1.0; out[..., 6] *= -1.0          # 根位置的 y；四元数 (w, x, y, z) → (w, −x, y, −z)
    out[..., 7:] = np.asarray(q)[..., 7 + np.asarray(perm)] * np.asarray(sign)
    return out


FLAT_FOOT_DOWN = np.radians(20.9)                   # 训练用的骨架里，脚平放时“踝→脚尖”这条线朝下的角度（BONES-SEED 和换骨架后的 LAFAN1 上量的）


def calibrate_feet(P_stand):
    """站立标定：P_stand (T, 17, 3) 是操作者双脚平放、站直不动的一小段。返回之后每一帧都要用的修正量（一次标定里是常数）。

    量两样东西：左右小腿各多长（之后调成一样长，见 symmetrize_legs）；调完之后每只脚的“踝→脚尖”比训练骨架的平放姿态多朝下多少度。
    PICO 的脚部关节位置和训练骨架不完全一致，而且左右不对称；不修的话网络会把“站直”看成“脚跟略微抬起”，脚和骨盆都偏高一厘米左右。
    """
    P_stand = np.asarray(P_stand, np.float64); shank = leg_asymmetry(P_stand); Q, _ = symmetrize_legs(P_stand, shank); pitch = []
    for side in ("l", "r"):
        f = Q[..., A[side + "_toe"], :] - Q[..., A[side + "_ankle"], :]
        pitch.append(float(np.median(np.arcsin(np.clip(-f[..., 2] / np.maximum(np.linalg.norm(f, axis=-1), 1e-9), -1, 1)))) - FLAT_FOOT_DOWN)
    return dict(shank=(float(shank[0]), float(shank[1])), pitch=(pitch[0], pitch[1]))


def apply_foot_calibration(P, cal):
    """按 calibrate_feet 的结果修正人体点：小腿调成一样长（移踝点），再把脚尖点绕脚的横轴转回去（横轴 = 小腿方向 × 脚的方向，跟着脚一起动）。"""
    P, _ = symmetrize_legs(P, cal["shank"])
    for side, dp in zip(("l", "r"), cal["pitch"]):
        a_ = P[..., A[side + "_ankle"], :]; f = P[..., A[side + "_toe"], :] - a_; sh = a_ - P[..., A[side + "_knee"], :]
        ax = np.cross(sh, f); n = np.linalg.norm(ax, axis=-1, keepdims=True); ok = n[..., 0] > 1e-6
        ax = ax / np.maximum(n, 1e-9); c, s_ = np.cos(dp), np.sin(dp)
        fr = f * c + np.cross(ax, f) * s_ + ax * (ax * f).sum(-1, keepdims=True) * (1 - c)             # 绕 ax 转 dp：站立时让“朝下的角度”减小 dp
        P[..., A[side + "_toe"], :] = a_ + np.where(ok[..., None], fr, f)
    return P


def ground_height(P):
    """“站立时脚踝的高度”：整段里较低那只脚踝高度的第 5 百分位。PICO 和骨架数据用同一个规则，离地高度才可比。"""
    return float(np.percentile(np.minimum(P[:, A["l_ankle"], 2], P[:, A["r_ankle"], 2]), 5))


STAND_HIP, LOW_HIP = 0.9, 0.6                                          # 髋比较低那只脚踝高出多少倍腿长算站着；髋离地低于多少倍腿长算低姿态（跪、爬、趴、躺）


def standing_ground_height(P, leg, dt, min_seconds=0.5):
    """只用站着的时刻算“站立时脚踝的高度”；站着的时间不够就返回 None。

    ground_height 用的是整段，躺着、趴着时脚踝会比站立时低几厘米（脚侧着贴地）或者高（脚尖撑地），会把结果带偏：
    LAFAN1 摔倒起身的几段里它给出 17~38 mm，站着的时刻是 55~65 mm。
    """
    lo = np.minimum(P[:, A["l_ankle"], 2], P[:, A["r_ankle"], 2]); st = body_origin(P)[:, 2] - lo > STAND_HIP * leg
    return float(np.percentile(lo[st], 5)) if st.sum() * dt >= min_seconds else None


def leg_length(P):
    """腿长 = 大腿 + 小腿，左右平均；P (..., 17, 3)。"""
    d = lambda a, b: np.linalg.norm(P[..., A[a], :] - P[..., A[b], :], axis=-1)
    return 0.5 * (d("l_hip", "l_knee") + d("l_knee", "l_ankle") + d("r_hip", "r_knee") + d("r_knee", "r_ankle"))


def heading(P):
    """身体朝向（绕竖直轴的角）：正前方 = (左髋 − 右髋) × 竖直向上。P (..., 17, 3) → (...,)"""
    lr = P[..., A["l_hip"], :] - P[..., A["r_hip"], :]
    return np.arctan2(-lr[..., 0], lr[..., 1])           # (lr × z) = (lr_y, −lr_x, 0)


def _rz(v, yaw):
    """把世界系向量 v (..., 3) 转到朝向系：绕 z 转 −yaw。yaw 的形状要能和 v[..., 0] 广播。"""
    c, s = np.cos(yaw), np.sin(yaw)
    return np.stack([c * v[..., 0] + s * v[..., 1], -s * v[..., 0] + c * v[..., 1], v[..., 2]], -1)


# ---- 随时间连续的朝向 ----
# heading() 只看当前这一帧：髋连线接近竖直时（侧躺、侧手翻和侧空翻的中途）它的水平投影几乎为零，朝向会在一两拍里转几十上百度，
# 网络的输入、前帧和输出都放在这个坐标系里，跟着一起跳。任何“只看当前姿势”的定义都必然在某些姿势上失效，所以让朝向带上时间连续性：
# 髋连线水平时照旧跟着 heading() 走（和原来逐帧相同）；竖起来时保持住；恢复之后慢慢转回去（每秒最多 HEADING_RECOVER）。
HEADING_LO, HEADING_HI = 0.35, 0.6                  # 髋连线的水平程度：低于 LO 朝向完全不可信，高于 HI 完全可信
HEADING_RATE = np.radians(1500.0)                   # heading() 自己每秒最多算它转这么多（数据里真实的快速转身约 750°/秒），再快的当成失控
HEADING_RECOVER = np.radians(240.0)                 # 保持住的朝向和 heading() 有了偏差之后，每秒最多追回这么多


def hip_level(P):
    """髋连线的水平程度 (...,)：1 = 水平，0 = 竖直。"""
    lr = P[..., A["l_hip"], :] - P[..., A["r_hip"], :]
    return np.linalg.norm(lr[..., :2], axis=-1) / np.maximum(np.linalg.norm(lr, axis=-1), 1e-9)


def heading_weight(P):
    """heading() 有多可信 (...,)：0..1，在 HEADING_LO 和 HEADING_HI 之间平滑过渡。"""
    u = np.clip((hip_level(P) - HEADING_LO) / (HEADING_HI - HEADING_LO), 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def held_heading(P, t=None):
    """“保持再接回”的朝向：P (T, 17, 3) 按时间排好 → (朝向 (T,)，状态 (T,)：1 = 跟随，0 = 保持)。

    只有两个状态。跟随：朝向 = heading()，和原来逐帧相同。髋连线的水平程度降到 HEADING_LO 以下 → 保持：朝向停在那一刻的值不动。
    回升到 HEADING_HI 以上 → 一步接回 heading()，继续跟随。两个门限之间不换状态（防止在门限附近来回切换）。
    和 stable_heading 的区别：姿势可信的时候坐标系永远是“标准朝向”，网络在这些姿势上的输入和原来完全一样，不需要为“坐标系偏着”专门训练；
    只有保持状态下坐标系和身体的相对角度是任意的，训练时只给这些样本加随机转角。代价是每次接回的那一拍坐标系会转一个角度（最多 180°）。
    """
    P = np.asarray(P, np.float64); th = np.unwrap(heading(P)); h = hip_level(P)
    if len(th) < 2 or h.min() >= HEADING_LO:                                   # 绝大多数片段：从不进入保持状态
        return th, np.ones(len(th))
    psi = np.empty(len(th)); st = np.ones(len(th)); psi[0] = th[0]; follow = h[0] >= HEADING_LO; st[0] = float(follow)
    for k in range(1, len(th)):
        follow = (h[k] >= HEADING_LO) if follow else (h[k] > HEADING_HI)
        psi[k] = psi[k - 1] + ((th[k] - psi[k - 1] + np.pi) % (2 * np.pi) - np.pi) if follow else psi[k - 1]
        st[k] = float(follow)
    return psi, st


def stable_heading(P, t):
    """一串按时间排好的样本 P (T, 17, 3)、时刻 t (T,) → (朝向 (T,)，可信度 (T,))。朝向是连续的（不折回 ±π）。

    每来一个样本做两件事（w 是这个样本的可信度）：
      1. 跟着 heading() 这一步的变化走 w 倍（w = 1 全跟，w = 0 不动）；
      2. 和 heading() 之间如果有偏差（之前保持过），向它靠近，每秒最多 w · HEADING_RECOVER。
    所以一直可信的片段上它和 heading() 完全相同；侧躺、侧翻的那一下它不动，之后用不到一秒慢慢转回去。两步都按时间折算，和样本疏密无关。
    """
    P = np.asarray(P, np.float64); t = np.asarray(t, np.float64)
    th = np.unwrap(heading(P)); w = heading_weight(P)
    if len(th) < 2:
        return th, w
    dt = np.maximum(np.diff(t), 1e-4); dth = np.diff(th)
    if w.min() >= 1.0 and np.all(np.abs(dth) <= HEADING_RATE * dt):                # 绝大多数片段：全程可信、没有超限，和 heading() 完全相同
        return th, w
    psi = np.empty(len(th)); psi[0] = th[0]
    for k in range(1, len(th)):
        cap = HEADING_RATE * dt[k - 1]
        x = psi[k - 1] + w[k] * float(np.clip(dth[k - 1], -cap, cap))
        gap = (th[k] - x + np.pi) % (2 * np.pi) - np.pi
        rec = w[k] * HEADING_RECOVER * dt[k - 1]
        psi[k] = x + float(np.clip(gap, -rec, rec))
    return psi, w


def tick_yaw(ck, Pc, c, newest):
    """各拍的坐标系朝向。ck 是网络文件（或 None）：用连续朝向训练的（ck["heading"] == "stable"）返回各拍最新样本处的连续朝向，
    其余"hold" 的返回“保持再接回”的朝向（held_heading），其余返回 None（build_features 就用 heading()）。Pc (n, 17, 3)、c (n,) 是整串样本，newest (N,) 是各拍最新样本的下标。"""
    mode = None if ck is None else ck.get("heading")
    if mode == "stable":
        return stable_heading(Pc, c)[0][np.asarray(newest)]
    if mode == "hold":
        return held_heading(Pc, c)[0][np.asarray(newest)]
    return None


def build_features(P, t, ground_z, leg=None, version="v2", yaw=None):
    """P (B, K, 17, 3)，t (B, K)（秒，最后一个是最新样本），ground_z (B,)，leg (B,) 腿长（不给就从最新帧量）。

    返回 X (B, K·F_DIMS[version]) 和坐标信息 dict(origin (B, 2)、yaw (B,)、leg (B,))，解码输出时要用。
    yaw (B,)：坐标系的朝向；不给就用最新样本的 heading()。
    """
    P = np.asarray(P, np.float64); t = np.asarray(t, np.float64)
    B, K = P.shape[:2]
    pel = body_origin(P, version)                                     # (B, K, 3)
    yaw = heading(P[:, -1]) if yaw is None else np.asarray(yaw, np.float64); origin = pel[:, -1, :2]
    leg = leg_length(P[:, -1]) if leg is None else np.asarray(leg, np.float64)
    y, L = yaw[:, None], leg[:, None]
    feats = []
    for a, b in SEGS:
        start = pel if (version != "v1" and a == "pelvis") else P[:, :, A[a]]
        v = P[:, :, A[b]] - start
        feats.append(_rz(v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9), y))
    for n in ("l_ankle", "r_ankle", "l_toe", "r_toe"):
        feats.append(_rz(P[:, :, A[n]] - pel, y) / L[..., None])
    g = np.asarray(ground_z, np.float64)[:, None]
    feats.append(((pel[..., 2] - g) / L)[..., None])
    feats.append(np.stack([(P[:, :, A["l_ankle"], 2] - g) / L, (P[:, :, A["r_ankle"], 2] - g) / L], -1))
    rel = np.concatenate([pel[..., :2] - origin[:, None], np.zeros((B, K, 1))], -1)
    feats.append(_rz(rel, y)[..., :2] / L[..., None])
    feats.append(((t[:, -1:] - t) * 10.0)[..., None])                 # 各帧比最新帧早多少（0.1 秒为单位）
    if version != "v1":                                               # 两只脚踝的速度（腿长/秒）：触地、离地的直接线索
        dt = np.maximum(np.diff(t, axis=1), 1e-3)[..., None]
        for n in ("l_ankle", "r_ankle"):
            v = np.diff(P[:, :, A[n]], axis=1) / dt
            feats.append(_rz(np.concatenate([v[:, :1], v], 1), y) / L[..., None])   # 最早一帧没有前一帧，沿用下一帧的值
    X = np.concatenate(feats, -1).reshape(B, K * F_DIMS[version])
    return X, dict(origin=origin, yaw=yaw, leg=leg)


def quat_to_mat(q):
    q = np.asarray(q, np.float64); q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w), 2 * (x * y + z * w), 1 - 2 * (x * x + z * z),
                     2 * (y * z - x * w), 2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1).reshape(q.shape[:-1] + (3, 3))


def mat_to_quat(R):
    from scipy.spatial.transform import Rotation
    q = Rotation.from_matrix(np.asarray(R).reshape(-1, 3, 3)).as_quat()[:, [3, 0, 1, 2]]
    return (q * np.where(q[:, :1] < 0, -1.0, 1.0)).reshape(np.shape(R)[:-2] + (4,))     # wxyz，w ≥ 0


def path_scale(frame, k_len):
    """人的水平位置乘多少等于机器人的水平位置，(B,)。frame 里有 "c"（训练时：这一段自己的缩放比例）就用它，否则 k_len / 腿长（运行时）。

    训练时不能用 k_len / 腿长：腿长在训练里会随机改 ±6%（模拟量不准），这个比例跟着变，乘上“离世界原点的距离”就进了根位置的标签，
    离原点 3 米就随机错到 18 厘米。网络从输入里看不出这个错有多大，只好照抄上一拍，出错以后也拉不回来。
    """
    return np.asarray(frame["c"], np.float64) if "c" in frame else k_len / frame["leg"]


def encode_target(qpos, frame, k_len):
    """qpos (B, 36) → y (B, 38)。k_len：机器人侧的“等效腿长”= s × 训练数据里人的腿长；机器人根的水平位置 ≈ k_len × 身体参考点的位置 / 腿长。"""
    qpos = np.asarray(qpos, np.float64)
    c = path_scale(frame, k_len)[:, None]
    off = _rz(np.concatenate([qpos[:, :2] - c * frame["origin"], np.zeros((len(qpos), 1))], -1), frame["yaw"])[:, :2]
    cy, sy = np.cos(frame["yaw"]), np.sin(frame["yaw"])
    Rh = np.zeros((len(qpos), 3, 3)); Rh[:, 0, 0], Rh[:, 0, 1], Rh[:, 1, 0], Rh[:, 1, 1], Rh[:, 2, 2] = cy, -sy, sy, cy, 1.0
    R = np.swapaxes(Rh, 1, 2) @ quat_to_mat(qpos[:, 3:7])
    return np.concatenate([off, qpos[:, 2:3], R[:, :, 0], R[:, :, 1], qpos[:, 7:]], 1)


def rot6d_to_mat(r6):
    a, b = r6[..., :3], r6[..., 3:6]
    x = a / np.linalg.norm(a, axis=-1, keepdims=True)
    b = b - (x * b).sum(-1, keepdims=True) * x
    y = b / np.linalg.norm(b, axis=-1, keepdims=True)
    return np.stack([x, y, np.cross(x, y)], -1)


def decode_output(y, frame, k_len):
    """y (B, 38) → qpos (B, 36)（根位置、根四元数 wxyz、29 个关节角）。"""
    y = np.asarray(y, np.float64)
    c = path_scale(frame, k_len)[:, None]
    off = _rz(np.concatenate([y[:, :2], np.zeros((len(y), 1))], -1), -frame["yaw"])[:, :2]
    cy, sy = np.cos(frame["yaw"]), np.sin(frame["yaw"])
    Rh = np.zeros((len(y), 3, 3)); Rh[:, 0, 0], Rh[:, 0, 1], Rh[:, 1, 0], Rh[:, 1, 1], Rh[:, 2, 2] = cy, -sy, sy, cy, 1.0
    R = Rh @ rot6d_to_mat(y[:, 3:9])
    return np.concatenate([c * frame["origin"] + off, y[:, 2:3], mat_to_quat(R), y[:, 9:]], 1)


# ---------------------------------------------------------------- 配对数据

def human_time_step(scale, fps=30.0):
    """roto 结果相邻两帧在真人实际时间上的间隔（秒）：1 / (fps · √s)。"""
    return 1.0 / (fps * np.sqrt(scale))


def load_pair(bvh_path, roto_npz, rig=None):
    """一段动作的配对：人体 17 点（120 帧/秒）和 roto 的 qpos，都带真人时间轴。"""
    t_h, P = soma_anat(bvh_path, rig)
    d = np.load(roto_npz)
    info = json.loads(str(d["info"]))
    s = float(info["scale"])
    q = d["qpos"].astype(np.float64)
    return dict(t_h=t_h, P=P.astype(np.float32), t_r=np.arange(len(q)) * human_time_step(s, float(d["fps"])), qpos=q, scale=s,
                ground_z=ground_height(P), leg=float(np.median(leg_length(P))), joint_names=[str(n) for n in d["joint_names"]])


def interp_points(t_src, P, t):
    """按时刻 t (...,) 线性插值点 (T, N, 3)；t_src 等间隔。"""
    dt = t_src[1] - t_src[0]
    u = np.clip((np.asarray(t) - t_src[0]) / dt, 0, len(P) - 1 - 1e-9)
    i = np.floor(u).astype(int); w = (u - i)[..., None, None]
    return P[i] * (1 - w) + P[i + 1] * w


def interp_qpos(t_src, q, t):
    """按时刻 t (B,) 插值 qpos：位置和关节角线性，根四元数归一化线性插值（相邻帧间隔 38 ms，夹角小）。"""
    dt = t_src[1] - t_src[0]
    u = np.clip((np.asarray(t) - t_src[0]) / dt, 0, len(q) - 1 - 1e-9)
    i = np.floor(u).astype(int); w = (u - i)[:, None]
    a, b = q[i], q[i + 1]
    out = a * (1 - w) + b * w
    qa, qb = a[:, 3:7], b[:, 3:7]
    qb = np.where((qa * qb).sum(1, keepdims=True) < 0, -qb, qb)
    qq = qa * (1 - w) + qb * w
    out[:, 3:7] = qq / np.linalg.norm(qq, axis=1, keepdims=True)
    return out


def pico_times(rng, B, K, gap=PICO_GAP_S, sd=PICO_GAP_SD, drop=PICO_DROP_P):
    """B 组、每组 K 个样本相对最新样本的时间（秒，≤ 0，递增，最后一个是 0）：间隔按 PICO 的节奏，带抖动和丢包。"""
    g = np.clip(rng.normal(gap, sd, (B, K - 1)), 0.004, 0.03)
    g = g + gap * (rng.random((B, K - 1)) < drop)
    return np.concatenate([-np.cumsum(g[:, ::-1], 1)[:, ::-1], np.zeros((B, 1))], 1)


def augment_skeleton(P, rng, hip_w=(0.45, 1.05), limb=(0.9, 1.1), forearm=(0.9, 1.55), noise=(0.0, 0.006)):
    """让骨架数据在“两套骨架不同”的那些地方变得多样，P (B, K, 17, 3)，同一组里各帧用相同的参数：

    髋点向中间收（PICO 的髋宽只有一半左右），膝跟着移一半；大腿、小腿、上臂的长度 ±10%；前臂最多拉长到 1.55 倍
    （PICO 的腕是手柄位置）；每个点加毫米级噪声。脚踝、骨盆、肩的位置不动：它们在 PICO 里是直接量到的。
    """
    P = P.copy(); B = len(P); u = lambda lo_hi: rng.uniform(*lo_hi, (B, 1, 1))
    mid = 0.5 * (P[:, :, A["l_hip"]] + P[:, :, A["r_hip"]])
    w = u(hip_w)
    for s in "lr":
        h, k = A[s + "_hip"], A[s + "_knee"]
        nh = mid + w * (P[:, :, h] - mid)
        P[:, :, k] += 0.5 * (nh - P[:, :, h]); P[:, :, h] = nh
        k, a = A[s + "_knee"], A[s + "_ankle"]            # 膝沿“膝到踝”的方向挪一点：大腿、小腿的比例变化，踝不动
        P[:, :, k] = P[:, :, a] + u(limb) * (P[:, :, k] - P[:, :, a])
        sh, e, wr = A[s + "_sho"], A[s + "_elb"], A[s + "_wri"]
        fore = P[:, :, wr] - P[:, :, e]
        P[:, :, e] = P[:, :, sh] + u(limb) * (P[:, :, e] - P[:, :, sh])
        P[:, :, wr] = P[:, :, e] + u(forearm) * fore
    return P + rng.normal(0, 1, P.shape) * rng.uniform(*noise, (B, 1, 1, 1))


class PairSampler:
    """从若干段配对里按 PICO 的时刻取训练样本。每个样本是相邻的两个窗口（用来约束帧间位移）。"""

    def __init__(self, pairs, K=8, seed=0, augment=True, version="v2"):
        self.pairs, self.K, self.rng, self.augment, self.version = pairs, K, np.random.default_rng(seed), augment, version
        self.lo = np.array([max(p["t_h"][0], p["t_r"][0]) + 0.35 for p in pairs])
        self.hi = np.array([min(p["t_h"][-1], p["t_r"][-1]) - 0.02 for p in pairs])
        assert np.all(self.hi > self.lo), "有的片段太短"
        self.w = (self.hi - self.lo) / (self.hi - self.lo).sum()
        self.k_len = float(np.mean([p["scale"] * p["leg"] for p in pairs]))

    def batch(self, B):
        rng, K = self.rng, self.K
        ci = rng.choice(len(self.pairs), B, p=self.w)
        t_end = rng.uniform(self.lo[ci], self.hi[ci])
        rel = pico_times(rng, B, K + 1)                              # K+1 个样本：前 K 个是窗口 A，后 K 个是窗口 B
        P = np.zeros((B, K + 1, len(ANAT), 3)); qa = np.zeros((B, 36)); qb = np.zeros((B, 36)); g = np.zeros(B); leg = np.zeros(B)
        for c in np.unique(ci):
            m = ci == c; p = self.pairs[c]
            ts = t_end[m, None] + rel[m]
            P[m] = interp_points(p["t_h"], p["P"], ts)
            qa[m] = interp_qpos(p["t_r"], p["qpos"], ts[:, -2]); qb[m] = interp_qpos(p["t_r"], p["qpos"], ts[:, -1])
            g[m], leg[m] = p["ground_z"], p["leg"]
        if self.augment:
            P = augment_skeleton(P, rng)
            leg = leg * rng.uniform(0.94, 1.06, B); g = g + rng.normal(0, 0.004, B)
        Xa, fa = build_features(P[:, :-1], rel[:, :-1], g, leg, self.version)
        Xb, fb = build_features(P[:, 1:], rel[:, 1:], g, leg, self.version)
        return dict(Xa=Xa, Xb=Xb, ya=encode_target(qa, fa, self.k_len), yb=encode_target(qb, fb, self.k_len), fa=fa, fb=fb, qa=qa, qb=qb,
                    dt=rel[:, -1] - rel[:, -2])


# ---------------------------------------------------------------- 运行时

class RotoNetRunner:
    """逐样本推理。push(时刻, 17 个解剖点) → qpos (36,)；历史不满 K 个样本时用最早的样本补齐。"""

    def __init__(self, ckpt, ground_z=None, leg=None, device="cpu"):
        import torch
        from .model import Pico2G1
        c = torch.load(ckpt, map_location=device, weights_only=False) if isinstance(ckpt, str) else ckpt
        self.K, self.k_len, self.version = int(c["K"]), float(c["k_len"]), c.get("feat", "v1")
        self.net = Pico2G1(feature_dim(self.K, self.version), N_OUT, c.get("d", 512), c.get("layers", 3)).to(device)
        self.net.load_state_dict(c["state"]); self.net.eval()
        self.torch, self.device = torch, device
        self.ground_z, self.leg, self.buf = ground_z, leg, []

    def calibrate(self, P):
        """用一段数据（最好含站立）定地面高度和腿长。P (T, 17, 3)。"""
        self.ground_z, self.leg = ground_height(P), float(np.median(leg_length(P)))

    def push(self, t, pts):
        assert self.ground_z is not None and self.leg is not None, "先 calibrate()"
        self.buf.append((float(t), np.asarray(pts, np.float64))); self.buf = self.buf[-self.K:]
        b = [self.buf[0]] * (self.K - len(self.buf)) + self.buf
        X, fr = build_features(np.stack([p for _, p in b])[None], np.array([[s for s, _ in b]]), np.array([self.ground_z]), np.array([self.leg]), self.version)
        with self.torch.no_grad():
            y = self.net(self.torch.as_tensor(X, dtype=self.torch.float32, device=self.device)).cpu().numpy()
        return decode_output(y, fr, self.k_len)[0]


# ---------------------------------------------------------------- 窗口版：每个控制拍直接输出策略要的整个参考窗口
# 策略每 20 ms 一拍，参考窗口是 [-8, -4, -2, 0, 1, 2, 3] 步；“当前帧”比拍点早 75 ms（60 ms 前瞻 + 15 ms 容错）。
# 所以窗口各帧相对拍点的时刻是 j·20 − 75 ms：-235、-155、-115、-75、-55、-35、-15 ms，都在拍点之前。
# 网络看到的是“拍点之前已经到达的 PICO 样本”，每个样本带它距拍点多久；到达时刻的波动在训练里模拟（sim_arrivals）。

POLICY_STEPS = (-8, -4, -2, 0, 1, 2, 3)
STEP_S, BUFFER_S = 0.02, 0.075
SPARSE_AGES = (0.115, 0.155, 0.235, 0.315)        # 除了最近的密集样本，再在这些“距拍点多久”附近各取一个样本
N_DENSE = 8


def window_offsets(steps=POLICY_STEPS, step_s=STEP_S, buffer_s=BUFFER_S):
    """参考窗口各帧相对拍点的时刻（秒，都 ≤ 0）。"""
    return np.asarray(steps, float) * step_s - buffer_s


def sim_arrivals_raw(rng, B, n=44, gap=PICO_GAP_S, sd=PICO_GAP_SD, drop=PICO_DROP_P, delay_mean=(0.0015, 0.006), spike_p=0.03,
                     spike=(0.010, 0.030), burst_drop=0.5, clock_sd=0.0015):
    """模拟拍点之前的 PICO 样本什么时候采、什么时候到。返回 (age, arr, lost, clock)：

    age (B, n)：每个样本的采样时刻距拍点多久（秒，> 0，从新到旧）；arr (B, n)：到达时刻（相对拍点，≤ 0 表示拍点时已到）；
    lost (B, n)：这个样本被丢掉了；clock (B,)：时钟对齐的误差（网络以为的“距拍点多久”= age + clock）。

    规律取自真实录制：采样间隔约 11.2 ms（抖动 1.5 ms，8% 的间隔缺一个样本）；传输的额外延迟近似指数分布，
    每组的平均值在 1.5–6 ms 之间取（实测中位数 2–5 ms），3% 的样本另加 10–30 ms（实测 99% 分位 18–22 ms）；
    包按顺序到达，后采的不会先到，所以一个包晚了，它后面的会挤成一串一起到；SDK 只留最新一包，同一串里靠前的包有一半会丢。
    """
    g = np.clip(rng.normal(gap, sd, (B, n)), 0.004, 0.03) + gap * (rng.random((B, n)) < drop)
    age = rng.uniform(0, 1, (B, 1)) * g[:, :1] + np.concatenate([np.zeros((B, 1)), np.cumsum(g[:, 1:], 1)], 1)   # 最新的在前
    d = rng.exponential(1.0, (B, n)) * rng.uniform(*delay_mean, (B, 1)) + (rng.random((B, n)) < spike_p) * rng.uniform(*spike, (B, n))
    arr = -age + d
    arr = np.maximum.accumulate(arr[:, ::-1], axis=1)[:, ::-1]        # 按采样顺序到达：从旧到新取累计最大
    same = np.concatenate([np.zeros((B, 1), bool), np.abs(arr[:, 1:] - arr[:, :-1]) < 3e-4], 1)   # 和更新的那个包同时到
    lost = same & (rng.random((B, n)) < burst_drop)
    return age, arr, lost, rng.normal(0, clock_sd, B)


def sim_arrivals(rng, B, **kw):
    """同 sim_arrivals_raw，返回 (age, seen, clock)；seen：拍点时这个样本已经到达且没丢。"""
    age, arr, lost, clock = sim_arrivals_raw(rng, B, **kw)
    return age, (arr <= 0) & ~lost, clock


def pick_inputs(age, seen, n_dense=N_DENSE, sparse=SPARSE_AGES):
    """从已到达的样本里选网络的输入：最近的 n_dense 个，加上距拍点 sparse 各值最近的样本。返回下标 (B, K)，从旧到新。"""
    B, n = age.shape
    a = np.where(seen, age, np.inf)
    order = np.argsort(a, axis=1)                                     # 已到达的在前，从新到旧
    dense = order[:, :n_dense]
    sp = np.stack([np.argmin(np.abs(a - s), axis=1) for s in sparse], 1)
    idx = np.concatenate([sp[:, ::-1], dense[:, ::-1]], 1)
    # 已到达的样本不够时（开头，或长时间断流），用最旧的那个已到达样本补
    n_seen = seen.sum(1)
    fill = order[np.arange(B), np.maximum(n_seen - 1, 0)]
    bad = ~np.take_along_axis(seen, idx, 1)
    return np.where(bad, fill[:, None], idx)


def window_features(P, age, ground_z, leg, version="v2", yaw=None):
    """P (B, K, 17, 3) 是选出的样本（从旧到新），age (B, K) 是网络以为的“距拍点多久”。时间特征用它，别的和逐样本版相同。yaw：见 build_features。"""
    X, fr = build_features(P, -age, ground_z, leg, version, yaw=yaw)
    Fd = F_DIMS[version]
    X = X.reshape(len(X), -1, Fd)
    X[:, :, F_BASE - 1] = age * 10.0                                  # 把“比最新帧早多少”换成“距拍点多久”
    return X.reshape(len(X), -1), fr


class WindowSampler:
    """按“拍点 + 到达波动”取训练样本：输入是拍点时已到达的样本，标签是参考窗口 7 帧的真值。"""

    def __init__(self, pairs, seed=0, augment=True, version="v2", arrivals=None):
        self.pairs, self.rng, self.augment, self.version = pairs, np.random.default_rng(seed), augment, version
        self.off = window_offsets()
        self.arrivals = arrivals or {}
        self.lo = np.array([max(p["t_h"][0], p["t_r"][0]) + 0.62 for p in pairs])
        self.hi = np.array([min(p["t_h"][-1], p["t_r"][-1]) - 0.01 for p in pairs])
        ok = self.hi > self.lo
        self.keep = np.where(ok)[0]
        self.w = (self.hi - self.lo)[ok] / (self.hi - self.lo)[ok].sum()
        self.k_len = float(np.mean([p["scale"] * p["leg"] for p in pairs]))
        self.K = N_DENSE + len(SPARSE_AGES)

    def batch(self, B):
        rng = self.rng
        ci = self.keep[rng.choice(len(self.keep), B, p=self.w)]
        T = rng.uniform(self.lo[ci], self.hi[ci])
        age, seen, clock = sim_arrivals(rng, B, **self.arrivals)
        idx = pick_inputs(age, seen)
        a_in = np.take_along_axis(age, idx, 1)
        P = np.zeros((B, self.K, len(ANAT), 3)); Q = np.zeros((B, len(self.off), 36)); g = np.zeros(B); leg = np.zeros(B)
        for c in np.unique(ci):
            m = ci == c; p = self.pairs[c]
            P[m] = interp_points(p["t_h"], p["P"], T[m, None] - a_in[m])
            tq = T[m, None] + self.off[None]
            Q[m] = interp_qpos(p["t_r"], p["qpos"], tq.ravel()).reshape(m.sum(), len(self.off), 36)
            g[m], leg[m] = p["ground_z"], p["leg"]
        if self.augment:
            P = augment_skeleton(P, rng)
            leg = leg * rng.uniform(0.94, 1.06, B); g = g + rng.normal(0, 0.004, B)
        X, fr = window_features(P, a_in + clock[:, None], g, leg, self.version)
        Y = np.stack([encode_target(Q[:, j], fr, self.k_len) for j in range(len(self.off))], 1)        # (B, 7, 38)
        return dict(X=X, Y=Y, fr=fr, Q=Q, newest_age=a_in[:, -1])


# ---------------------------------------------------------------- 只估一次的版本：每拍只输出最远的那一帧，定下来后不再改
# 策略窗口的 7 帧都在同一个 20 ms 的格点上（拍点 − 15 ms 再往前数整数拍），所以每拍只要新算一帧（拍点 − COMMIT_S），
# 接到“已定下的参考轨迹”末尾，窗口的 7 帧全从这条轨迹上读。每个时刻只被估计一次，策略看到的是一条固定的轨迹。

COMMIT_S = BUFFER_S - max(POLICY_STEPS) * STEP_S                     # 0.015：新的一帧比拍点早多少


class StreamSampler:
    """相邻两拍（相隔 20 ms）各取一个训练样本，两拍用同一串样本、同一套到达时刻，用来约束相邻两帧之间的位移。"""

    def __init__(self, pairs, seed=0, augment=True, version="v2", arrivals=None, aug=None):
        self.pairs, self.rng, self.augment, self.version = pairs, np.random.default_rng(seed), augment, version
        self.arrivals, self.aug = arrivals or {}, aug or {}
        self.lo = np.array([max(p["t_h"][0], p["t_r"][0]) + 0.66 for p in pairs])
        self.hi = np.array([min(p["t_h"][-1], p["t_r"][-1]) - 0.01 for p in pairs])
        self.keep = np.where(self.hi > self.lo)[0]
        self.w = (self.hi - self.lo)[self.keep] / (self.hi - self.lo)[self.keep].sum()
        self.k_len = float(np.mean([p["scale"] * p["leg"] for p in pairs]))
        self.K = N_DENSE + len(SPARSE_AGES)

    def batch(self, B):
        rng = self.rng
        ci = self.keep[rng.choice(len(self.keep), B, p=self.w)]
        T = rng.uniform(self.lo[ci], self.hi[ci])                    # 第二拍的拍点；第一拍是 T − 20 ms
        age, arr, lost, clock = sim_arrivals_raw(rng, B, n=46, **self.arrivals)
        P = np.zeros((B, age.shape[1], len(ANAT), 3)); Q = np.zeros((B, 2, 36)); g = np.zeros(B); leg = np.zeros(B)
        for c in np.unique(ci):
            m = ci == c; p = self.pairs[c]
            P[m] = interp_points(p["t_h"], p["P"], T[m, None] - age[m])
            tq = T[m, None] - COMMIT_S + np.array([-STEP_S, 0.0])[None]
            Q[m] = interp_qpos(p["t_r"], p["qpos"], tq.ravel()).reshape(m.sum(), 2, 36)
            g[m], leg[m] = p["ground_z"], p["leg"]
        if self.augment:                                             # 同一个样本在两拍里是同一份数据（同样的骨架、同样的噪声）
            P = augment_skeleton(P, rng, **self.aug)
            leg = leg * rng.uniform(0.94, 1.06, B); g = g + rng.normal(0, 0.004, B)
        out = dict(Q=Q)
        for k, shift in (("a", STEP_S), ("b", 0.0)):
            a_k, seen = age - shift, (arr <= -shift) & ~lost
            idx = pick_inputs(a_k, seen)
            a_in = np.take_along_axis(a_k, idx, 1)
            X, fr = window_features(np.take_along_axis(P, idx[:, :, None, None], 1), a_in + clock[:, None], g, leg, self.version)
            out["X" + k], out["f" + k], out["y" + k], out["newest_" + k] = X, fr, encode_target(Q[:, 0 if k == "a" else 1], fr, self.k_len), a_in[:, -1]
        return out


# ---------------------------------------------------------------- 接续版：只估一次，并把已定下的前两帧作为输入
# 每拍的输入 = 已到达的 PICO 样本 + 已定下的前 N_PREV 帧机器人姿态（换到本拍的朝向系里）+ 一个“有没有前帧”的标志。
# 新的一帧是在已有轨迹上往前延一步，相邻两拍的输出不再互相独立。

N_PREV = 2


def prev_features(q_prev, frame, k_len, has=None):
    """q_prev：若干个 (B, 36)，从新到旧。返回 (B, N_PREV·38 + 1)；has (B,) 为 False 的行前帧全置零、标志为 0（刚启动时用）。"""
    f = np.concatenate([encode_target(q, frame, k_len) for q in q_prev], 1)
    has = np.ones(len(f), bool) if has is None else np.asarray(has, bool)
    return np.concatenate([f * has[:, None], has[:, None].astype(float)], 1)


def low_intervals(pairs, lo, hi, min_seconds=0.2):
    """各段里低姿态的时间区间（落在 [lo, hi] 里的）：(段号, (起, 止), 取样概率)。

    概率：数据集之间按“低姿态总时长的平方根”分（只按时长的话全是 BONES-SEED 的蹲走，摔倒、爬行几乎取不到），数据集内部按时长。
    """
    ci, iv, gr = [], [], []
    for i, p in enumerate(pairs):
        if hi[i] <= lo[i]:
            continue
        t = np.arange(lo[i], hi[i], 0.05)
        z = np.interp(t, p["t_h"], body_origin(p["P"])[:, 2]) - p["ground_z"]
        d = np.diff(np.r_[0, (z / p["leg"] < LOW_HIP).astype(int), 0]); a, b = np.where(d == 1)[0], np.where(d == -1)[0] - 1
        for x, y in zip(a, b):
            if t[y] - t[x] >= min_seconds:
                ci.append(i); iv.append((t[x], t[y])); gr.append(p.get("group", "bones_seed"))
    if not ci:
        return np.zeros(0, int), np.zeros((0, 2)), np.zeros(0)
    iv = np.array(iv); dur = iv[:, 1] - iv[:, 0]; gr = np.array(gr); w = np.zeros(len(dur))
    for g in np.unique(gr):
        m = gr == g; w[m] = dur[m] / np.sqrt(dur[m].sum())
    return np.array(ci), iv, w / w.sum()


class ChainSampler:
    """连续 n_ticks 拍（各隔 20 ms）的训练样本，共用同一串 PICO 样本和同一套到达时刻；另给出第一拍之前 N_PREV 帧的真值。"""

    def __init__(self, pairs, n_ticks=3, seed=0, augment=True, version="v2", arrivals=None, aug=None, zero_joints=None, heading="raw", mirror=None, mirror_p=0.5, yaw_p=None, low_share=0.0, boost=None, boost_share=0.0, stamp=0.0):
        self.pairs, self.rng, self.augment, self.version, self.n_ticks = pairs, np.random.default_rng(seed), augment, version, n_ticks
        self.yaw_p = (0.05 if heading == "stable" else 0.0) if yaw_p is None else float(yaw_p)   # 姿势可信的样本里，也给坐标系加随机转角的比例
        self.rng_y = np.random.default_rng(seed + 29)                     # "hold"：保持状态的样本用的随机转角（单独一串随机数，不影响别的）
        self.mirror, self.mirror_p, self.rng_m = mirror, mirror_p, np.random.default_rng(seed + 13)   # mirror：dict(perm, sign)（见 mirror_qpos）；给了就按 mirror_p 的概率把样本左右镜像
        self.heading = heading                                            # "stable" / "hold"：坐标系用预先算好的朝向（每段要先有 psi、hw，见 add_stable_heading）
        if heading in ("stable", "hold"):
            assert all("psi" in p for p in pairs), "连续朝向要先对配对数据调用 add_stable_heading()"
        self.arrivals, self.aug = arrivals or {}, aug or {}                # aug：传给 augment_skeleton 的参数（如 noise=(0, 0.0005)）
        self.zero_joints = None if zero_joints is None else 7 + np.asarray(zero_joints, int)   # 这些关节不让网络学（标签里置零），如手腕：运行时另外算
        back = (n_ticks - 1 + N_PREV) * STEP_S
        self.lo = np.array([max(p["t_h"][0], p["t_r"][0]) + 0.64 + back for p in pairs])
        self.hi = np.array([min(p["t_h"][-1], p["t_r"][-1]) - 0.01 for p in pairs])
        self.keep = np.where(self.hi > self.lo)[0]
        w = (self.hi - self.lo)[self.keep] * np.array([pairs[i].get("w", 1.0) for i in self.keep])   # 每段的取样权重 = 时长 × 这一段的 w（没有就是 1）
        self.w = w / w.sum()
        self.k_len = float(np.mean([p["scale"] * p["leg"] for p in pairs]))
        self.K = N_DENSE + len(SPARSE_AGES)
        self.low_share, self.rng_l = float(low_share), np.random.default_rng(seed + 41)   # 另外专门从低姿态（跪、爬、趴、躺）时刻取的样本比例；单独一串随机数，为 0 时别的都不变
        if self.low_share > 0:
            self.low_ci, self.low_iv, self.low_w = low_intervals(pairs, self.lo, self.hi)
        self.boost_share, self.rng_b = float(boost_share), np.random.default_rng(seed + 43)   # 名字符合 boost（正则）的片段另外多取的比例：数据集之间按总时长的平方根分，里面按时长
        if self.boost_share > 0:
            import re
            m = np.array([bool(re.search(boost, p.get("name", ""), re.I)) for p in pairs]) & (self.hi > self.lo); dur = np.where(m, self.hi - self.lo, 0.0); gr = np.array([p.get("group", "bones_seed") for p in pairs])
            self.boost_w = np.zeros(len(pairs))
            for g in np.unique(gr[m]):
                k = m & (gr == g); self.boost_w[k] = dur[k] / np.sqrt(dur[k].sum())
            self.n_boost = int(m.sum()); self.boost_share = self.boost_share if self.n_boost else 0.0; self.boost_w /= max(self.boost_w.sum(), 1e-12)
        self.stamp, self.rng_s = float(stamp), np.random.default_rng(seed + 47)   # PICO 标的时刻和姿势真正的时刻差多少（秒，标准差）：每个样本各自随机，全身一样。真机两次录制量出来约 4 毫秒，见 docs/policy_training_plan.md；为 0 时别的都不变
        self.scale = np.array([p["scale"] for p in pairs], float)
        self.z_stand = np.array([p.get("z_stand", np.nan) for p in pairs], float)   # 每段所在数据集里，机器人站立时脚的连杆高度（各数据集的地面高度不一样）

    def batch(self, B):
        rng, n = self.rng, self.n_ticks
        ci = self.keep[rng.choice(len(self.keep), B, p=self.w)]
        T = rng.uniform(self.lo[ci], self.hi[ci])                    # 最后一拍的拍点
        if self.boost_share > 0:
            mk = np.where(self.rng_b.random(B) < self.boost_share)[0]
            ci[mk] = self.rng_b.choice(len(self.pairs), len(mk), p=self.boost_w); T[mk] = self.rng_b.uniform(self.lo[ci[mk]], self.hi[ci[mk]])
        if self.low_share > 0 and len(self.low_ci):
            mk = np.where(self.rng_l.random(B) < self.low_share)[0]
            j = self.rng_l.choice(len(self.low_ci), len(mk), p=self.low_w)
            ci[mk] = self.low_ci[j]; T[mk] = self.rng_l.uniform(self.low_iv[j, 0], self.low_iv[j, 1])
        age, arr, lost, clock = sim_arrivals_raw(rng, B, n=44 + 2 * n, **self.arrivals)
        back = np.arange(n - 1 + N_PREV, -1, -1) * STEP_S           # 各帧比最后一拍新定的那一帧早多少（从旧到新）
        P = np.zeros((B, age.shape[1], len(ANAT), 3)); Q = np.zeros((B, len(back), 36)); g = np.zeros(B); leg = np.zeros(B)
        stable = self.heading in ("stable", "hold")
        psi, hw = (np.zeros(age.shape), np.ones(age.shape)) if stable else (None, None)
        true = age + (np.clip(self.rng_s.normal(0, 1, age.shape), -3, 3) * self.rng_s.uniform(0.5, 1.5, (B, 1)) * self.stamp if self.stamp > 0 else 0.0)      # 网络看到的是标的时刻 age，姿势是 true 那一刻的
        for c in np.unique(ci):
            m = ci == c; p = self.pairs[c]
            P[m] = interp_points(p["t_h"], p["P"], T[m, None] - true[m])
            if stable:                                                   # 各样本时刻的连续朝向和可信度（在这一段自己的时间轴上预先算好的）
                psi[m] = np.interp(T[m, None] - true[m], p["t_h"], p["psi"]); hw[m] = np.interp(T[m, None] - true[m], p["t_h"], p["hw"])
            Q[m] = interp_qpos(p["t_r"], p["qpos"], (T[m, None] - COMMIT_S - back[None]).ravel()).reshape(m.sum(), len(back), 36)
            g[m], leg[m] = p["ground_z"], p["leg"]
        if self.zero_joints is not None:
            Q[:, :, self.zero_joints] = 0.0
        if self.mirror is not None:                                      # 人和机器人在同一个世界系里一起镜像；朝向跟着取反
            mk = self.rng_m.random(B) < self.mirror_p
            if mk.any():
                P[mk] = mirror_points(P[mk]); Q[mk] = mirror_qpos(Q[mk], self.mirror["perm"], self.mirror["sign"])
                if stable:
                    psi[mk] = -psi[mk]
        if self.augment:
            P = augment_skeleton(P, rng, **self.aug)
            leg = leg * rng.uniform(0.94, 1.06, B); g = g + rng.normal(0, 0.004, B)
        X, F = [], []; delta = None
        for i in range(n):
            shift = (n - 1 - i) * STEP_S
            a_k, seen = age - shift, (arr <= -shift) & ~lost
            idx = pick_inputs(a_k, seen)
            yaw = None; Pk = np.take_along_axis(P, idx[:, :, None, None], 1)
            if self.heading == "hold":
                # 跟随状态的样本：朝向照旧由这一拍最新的样本算（和 raw 逐位相同，随机数也不多用）；只有保持状态的样本换成保持住的朝向，再加随机转角
                hs = np.take_along_axis(hw, idx[:, -1:], 1)[:, 0] < 0.5
                if hs.any():
                    yaw = heading(Pk[:, -1])
                    if delta is None:
                        delta = self.rng_y.uniform(-np.pi, np.pi, B) if self.augment else np.zeros(B)
                    yaw[hs] = np.take_along_axis(psi, idx[:, -1:], 1)[hs, 0] + delta[hs]
            elif stable:
                yaw = np.take_along_axis(psi, idx[:, -1:], 1)[:, 0]
                if self.augment:
                    # 朝向不可信的姿势上，运行时保持住的朝向取决于之前怎么动的，和身体的相对角度是任意的：训练时给坐标系加一个随机转角
                    # （可信度越低转得越多，三拍共用同一个），让网络学会“坐标系怎么转，给出的世界系姿态都一样”。可信度为 1 时不加。
                    # "stable" 另外有 yaw_p（默认 5%）的样本不管可不可信都加：刚恢复的那不到一秒里，姿势已经可信、坐标系却还没转回去。
                    # "hold" 没有这种时刻（一可信就接回标准朝向），默认不加。
                    if delta is None:
                        share = 1.0 - np.take_along_axis(hw, idx[:, -1:], 1)[:, 0]
                        if self.yaw_p > 0:
                            share = np.maximum(share, rng.random(B) < self.yaw_p)
                        delta = share * rng.uniform(-np.pi, np.pi, B)
                    yaw = yaw + delta
            x, fr = window_features(Pk, np.take_along_axis(a_k, idx, 1) + clock[:, None], g, leg, self.version, yaw=yaw)
            fr["c"] = self.scale[ci]                                     # 位置比例用这一段自己的，不跟着随机改过的腿长走（见 path_scale）
            X.append(x); F.append(fr)
        return dict(X=X, F=F, Q=Q, z_stand=self.z_stand[ci])                                   # Q[:, :N_PREV] 是第一拍之前的帧，Q[:, N_PREV + i] 是第 i 拍的标签
