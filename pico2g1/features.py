"""输入特征和输出编码：训练和部署共用，必须保持一致。

输入：最近 K 个 PICO 样本（每个样本 24 个点的位置和朝向，世界 z 向上，即 GMR retarget() 收到的那份数据）。
  以最新样本为基准建“朝向系”：原点 = 骨盆的水平位置，x 轴 = 身体正前方（由左右髋连线求出，不依赖四元数约定）。
  每帧特征 = 24 个点在朝向系里的位置（72）+ 朝向的 6D 表示（144）；另加各历史帧相对最新帧的时间差。
输出（对应最新样本）：
  [0:2]  根的水平偏移：朝向系里 (根位置 − s·骨盆位置)，s 是数据里统计出的“人 → 机器人”水平位移比例
  [2]    根高度
  [3:9]  根朝向（相对朝向系）的 6D 表示
  [9:]   关节角
"""
import numpy as np

PICO_NAMES = ["Pelvis", "Left_Hip", "Right_Hip", "Spine1", "Left_Knee", "Right_Knee", "Spine2", "Left_Ankle",
              "Right_Ankle", "Spine3", "Left_Foot", "Right_Foot", "Neck", "Left_Collar", "Right_Collar", "Head",
              "Left_Shoulder", "Right_Shoulder", "Left_Elbow", "Right_Elbow", "Left_Wrist", "Right_Wrist",
              "Left_Hand", "Right_Hand"]
N_PTS = 24
PELVIS, L_HIP, R_HIP = 0, 1, 2          # 在 names 里的位置由 name_index() 给出，这里是默认顺序下的值


def name_index(names):
    names = [str(n) for n in names]
    return names.index("Pelvis"), names.index("Left_Hip"), names.index("Right_Hip")


def quat_to_mat(q):
    """wxyz (..., 4) → (..., 3, 3)。"""
    q = np.asarray(q, np.float64)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                     2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                     2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1).reshape(q.shape[:-1] + (3, 3))


def mat_to_quat(R):
    """(3, 3) → wxyz。"""
    from scipy.spatial.transform import Rotation
    x, y, z, w = Rotation.from_matrix(R).as_quat()
    return np.array([w, x, y, z])


def rot_z(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def rot6d_to_mat_np(r6):
    a, b = r6[..., :3], r6[..., 3:6]
    x = a / np.linalg.norm(a, axis=-1, keepdims=True)
    b = b - (x * b).sum(-1, keepdims=True) * x
    y = b / np.linalg.norm(b, axis=-1, keepdims=True)
    return np.stack([x, y, np.cross(x, y)], -1)


def heading_yaw(pos, idx=(PELVIS, L_HIP, R_HIP)):
    """pos (24, 3) → 身体正前方的偏航角。左髋 − 右髋 是“向左”的方向，前方 = 左 × 上。"""
    lat = pos[idx[1], :2] - pos[idx[2], :2]
    return float(np.arctan2(-lat[0], lat[1]))


def build_features_batch(t, pos, quat, idx=(PELVIS, L_HIP, R_HIP)):
    """批量版本。t (B, K) 秒，pos (B, K, 24, 3)，quat (B, K, 24, 4) wxyz，按时间从旧到新。
    返回 x (B, D)，骨盆水平位置 (B, 2)，yaw (B,)。训练和部署都走这一个函数。"""
    pos = np.asarray(pos, np.float64)
    B, K = pos.shape[:2]
    lat = pos[:, -1, idx[1], :2] - pos[:, -1, idx[2], :2]
    yaw = np.arctan2(-lat[:, 0], lat[:, 1])
    c, s = np.cos(yaw), np.sin(yaw)
    Rz = np.zeros((B, 3, 3))
    Rz[:, 0, 0], Rz[:, 0, 1], Rz[:, 1, 0], Rz[:, 1, 1], Rz[:, 2, 2] = c, -s, s, c, 1.0
    origin = np.concatenate([pos[:, -1, idx[0], :2], np.zeros((B, 1))], 1)
    p = np.einsum("bkni,bij->bknj", pos - origin[:, None, None], Rz)          # Rz^T · (p − origin)
    R = np.einsum("bji,bknjl->bknil", Rz, quat_to_mat(quat))                   # Rz^T · R
    r6 = np.concatenate([R[..., 0], R[..., 1]], -1)                            # 前两列
    t = np.asarray(t, np.float64)
    x = np.concatenate([np.concatenate([p.reshape(B, K, -1), r6.reshape(B, K, -1)], 2).reshape(B, -1),
                        t[:, -1:] - t[:, :-1]], 1)
    return x.astype(np.float32), origin[:, :2].copy(), yaw


def build_features(t, pos, quat, idx=(PELVIS, L_HIP, R_HIP)):
    """单个窗口。t (K,)，pos (K, 24, 3)，quat (K, 24, 4)。返回 x (D,)，frame = (骨盆水平位置 (2,), yaw)。"""
    x, o, yaw = build_features_batch(np.asarray(t)[None], np.asarray(pos)[None], np.asarray(quat)[None], idx)
    return x[0], (o[0], float(yaw[0]))


def encode_target_batch(qpos, origin_xy, yaw, s):
    """qpos (B, 7 + nj)：根位置、根四元数 wxyz、关节角 → 回归目标 (B, 9 + nj)。"""
    B = len(qpos)
    c, sn = np.cos(yaw), np.sin(yaw)
    d = qpos[:, :2] - s * origin_xy
    o = np.stack([c * d[:, 0] + sn * d[:, 1], -sn * d[:, 0] + c * d[:, 1]], 1)   # Rz^T · d
    Rz = np.zeros((B, 3, 3))
    Rz[:, 0, 0], Rz[:, 0, 1], Rz[:, 1, 0], Rz[:, 1, 1], Rz[:, 2, 2] = c, -sn, sn, c, 1.0
    R = np.einsum("bji,bjl->bil", Rz, quat_to_mat(qpos[:, 3:7]))
    return np.concatenate([o, qpos[:, 2:3], R[..., 0], R[..., 1], qpos[:, 7:]], 1).astype(np.float32)


def decode_output(y, frame, s):
    """网络输出 → qpos（世界系）。"""
    pelvis_xy, yaw = frame
    Rz = rot_z(yaw)
    xy = s * pelvis_xy + (Rz @ np.array([y[0], y[1], 0.0]))[:2]
    R = Rz @ rot6d_to_mat_np(np.asarray(y[3:9], np.float64))
    return np.concatenate([xy, y[2:3], mat_to_quat(R), y[9:]]).astype(np.float64)


def feature_dim(K):
    return K * N_PTS * 9 + (K - 1)
