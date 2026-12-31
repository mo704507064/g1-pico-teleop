"""预测器的输入特征和输出编码：训练、生成预测版动作库、在线预测共用同一套函数。

输入：以“当前帧”为终点、间隔 20 ms 的 HIST 帧 qpos（观测值，可能带噪声）。
  朝向系：原点 = 当前帧根的水平位置，x 轴 = 当前帧根的朝向在水平面上的投影。
  每帧特征 = 根位置（3，朝向系）+ 根朝向（6D，朝向系）+ 关节角（nj）。
输出：对每个预测时长 h（20、40、60、80 ms），相对“当前观测帧 + 线性外推基线”的修正量：
  根位移（3，朝向系）、根的相对旋转 R_now^T · R(t + h)（6D）、关节角变化（nj）。
  目标用干净的真值减去带噪的观测，所以网络在预测的同时也在去噪。
"""
import numpy as np

DT = 0.02
HIST = 12                                  # 历史帧数（含当前帧），覆盖 220 ms
HORIZONS = (0.02, 0.04, 0.06, 0.08)        # 监督的预测时长（秒）


def quat_to_mat(q):
    q = np.asarray(q, np.float64)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                     2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                     2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1).reshape(q.shape[:-1] + (3, 3))


def mat_to_quat(R):
    """(..., 3, 3) → wxyz (..., 4)。"""
    from scipy.spatial.transform import Rotation
    sh = R.shape[:-2]
    q = Rotation.from_matrix(np.asarray(R).reshape(-1, 3, 3)).as_quat()[:, [3, 0, 1, 2]]
    return q.reshape(sh + (4,))


def rot6d_to_mat(r6):
    a, b = r6[..., :3], r6[..., 3:6]
    x = a / np.linalg.norm(a, axis=-1, keepdims=True)
    b = b - (x * b).sum(-1, keepdims=True) * x
    y = b / np.linalg.norm(b, axis=-1, keepdims=True)
    return np.stack([x, y, np.cross(x, y)], -1)


def _rz_t(R):
    """R (B, 3, 3) → Rz^T (B, 3, 3)，Rz 是 R 的偏航部分。"""
    yaw = np.arctan2(R[:, 1, 0], R[:, 0, 0])
    c, s = np.cos(yaw), np.sin(yaw)
    M = np.zeros((len(R), 3, 3))
    M[:, 0, 0], M[:, 0, 1], M[:, 1, 0], M[:, 1, 1], M[:, 2, 2] = c, s, -s, c, 1.0
    return M


def to_local(q, origin_xy, RzT):
    """qpos (B, K, D) → 朝向系里的 (根位置 (B, K, 3), 根旋转 (B, K, 3, 3), 关节角 (B, K, nj))。"""
    p = q[..., :3].copy()
    p[..., :2] -= origin_xy[:, None]
    p = np.einsum("bij,bkj->bki", RzT, p)
    R = np.einsum("bij,bkjl->bkil", RzT, quat_to_mat(q[..., 3:7]))
    return p, R, q[..., 7:]


BASE_SPAN = 2                              # 线性外推基线用的速度 = 最近 BASE_SPAN 帧（40 ms）的平均速度


def encode_history(q_hist, base=True):
    """q_hist (B, HIST, D)，从旧到新。返回 x (B, HIST·(9 + nj)) 和上下文 ctx（解码、算目标时要用）。
    base=True：网络输出是“线性外推基线”之上的修正量；基线 = 当前观测 + 最近 40 ms 的平均速度 × 预测时长，
    只用于根位置和关节角。这样未训练好的网络也有接近线性外推的幅度，网络负责学减速、急停和去噪。"""
    q_hist = np.asarray(q_hist, np.float64)
    origin = q_hist[:, -1, :2].copy()
    RzT = _rz_t(quat_to_mat(q_hist[:, -1, 3:7]))
    p, R, j = to_local(q_hist, origin, RzT)
    x = np.concatenate([p, R[..., 0], R[..., 1], j], -1).reshape(len(q_hist), -1)
    h = np.asarray(HORIZONS)[None, :, None]
    k = float(base) / (BASE_SPAN * DT)
    ctx = dict(origin=origin, RzT=RzT, p=p[:, -1], R=R[:, -1], j=j[:, -1], q_now=q_hist[:, -1],
               base_p=(p[:, -1] - p[:, -1 - BASE_SPAN])[:, None] * k * h,       # (B, nh, 3)，朝向系
               base_j=(j[:, -1] - j[:, -1 - BASE_SPAN])[:, None] * k * h)       # (B, nh, nj)
    return x.astype(np.float32), ctx


def encode_targets(q_fut, ctx):
    """q_fut (B, nh, D) 真值 → y (B, nh·(9 + nj))：相对“当前观测 + 基线”的修正量。"""
    pf, Rf, jf = to_local(np.asarray(q_fut, np.float64), ctx["origin"], ctx["RzT"])
    Rd = np.einsum("bji,bkjl->bkil", ctx["R"], Rf)                 # R_now^T · R_fut
    y = np.concatenate([pf - ctx["p"][:, None] - ctx["base_p"], Rd[..., 0], Rd[..., 1], jf - ctx["j"][:, None] - ctx["base_j"]], -1)
    return y.reshape(len(q_fut), -1).astype(np.float32)


def local_pose(q, ctx):
    """qpos (B, K, D) → 朝向系里的 (3 + 9 + nj) 表示，给损失里的正运动学用。"""
    p, R, j = to_local(np.asarray(q, np.float64), ctx["origin"], ctx["RzT"])
    return np.concatenate([p, R.reshape(R.shape[:-2] + (9,)), j], -1).astype(np.float32)


def decode(y, ctx):
    """y (B, nh·(9 + nj)) → 各预测时长的 qpos (B, nh, D)（世界系）。"""
    nh = len(HORIZONS)
    y = np.asarray(y, np.float64).reshape(len(y), nh, -1)
    q_now = ctx["q_now"]
    Rn = quat_to_mat(q_now[:, 3:7])
    Rz = np.swapaxes(ctx["RzT"], 1, 2)
    out = np.zeros((len(y), nh, q_now.shape[1]))
    out[..., :3] = q_now[:, None, :3] + np.einsum("bij,bkj->bki", Rz, y[..., :3] + ctx["base_p"])
    out[..., 3:7] = mat_to_quat(np.einsum("bij,bkjl->bkil", Rn, rot6d_to_mat(y[..., 3:9])))
    out[..., 7:] = q_now[:, None, 7:] + y[..., 9:] + ctx["base_j"]
    return out


def at_lead(q_now, q_h, lead, horizons=HORIZONS):
    """在 [当前观测, 各预测时长] 之间插值，取提前量 lead 处的 qpos。q_now (B, D)，q_h (B, nh, D)。"""
    ts = np.array([0.0, *horizons])
    lead = float(np.clip(lead, 0.0, ts[-1]))
    k = int(min(np.searchsorted(ts, lead, side="right") - 1, len(ts) - 2))
    a = (lead - ts[k]) / (ts[k + 1] - ts[k])
    seq = np.concatenate([np.asarray(q_now, np.float64)[:, None], q_h], 1)
    q0, q1 = seq[:, k], seq[:, k + 1]
    out = (1 - a) * q0 + a * q1
    sgn = np.where((q0[:, 3:7] * q1[:, 3:7]).sum(-1, keepdims=True) < 0, -1.0, 1.0)
    qq = (1 - a) * q0[:, 3:7] + a * sgn * q1[:, 3:7]
    out[:, 3:7] = qq / np.linalg.norm(qq, axis=-1, keepdims=True)
    return out


def feature_dim(nj):
    return HIST * (9 + nj)


def target_dim(nj):
    return len(HORIZONS) * (9 + nj)
