"""读取 SONIC 的 PICO 实录（pico_manager_thread_server.py --record-dir 录下来的姿态包），并反推成 GMR 的输入格式。

录下来的不是 PICO 原始数据，而是 SONIC 管理程序处理后的 SMPL 姿态，约 50 Hz：
    smpl_pose    (T, 21, 3)  关节 1..21 相对父关节的旋转向量
    smpl_joints  (T, 24, 3)  24 个关节的位置，在“根的朝向”坐标系里
    body_quat_w  (T, 4)      根的朝向，wxyz，z 轴向上
每一帧是相邻两个原始样本按时间混合出来的；没有根的位置。

反推依据 SONIC 的代码（compute_from_body_poses / process_smpl_joints）：
    A_j = G_j · Ry(180°)                 G_j 是 PICO 原始的全局朝向（y 轴向上）
    local_j = A_parent⁻¹ · A_j
    body_quat_w = Rx(90°) · A_0 · B⁻¹     B = (0.5, 0.5, 0.5, 0.5)
GMR 对 PICO 原始数据做的坐标变换同样是左乘 Rx(90°)，所以 GMR 拿到的朝向 = (Rx(90°) · A_j) · Ry(180°)，
其中 Rx(90°) · A_0 = body_quat_w · B，其余关节沿 SMPL 的父子关系连乘。
位置用记录的关节位置转回 z 向上的世界系；根的水平位置置零，高度取“较低的那只脚踩在地面上”。
"""
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as Rot

SMPL_PARENTS = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21]
PICO_BODY_NAMES = ["Pelvis", "Left_Hip", "Right_Hip", "Spine1", "Left_Knee", "Right_Knee", "Spine2", "Left_Ankle", "Right_Ankle", "Spine3",
                   "Left_Foot", "Right_Foot", "Neck", "Left_Collar", "Right_Collar", "Head", "Left_Shoulder", "Right_Shoulder",
                   "Left_Elbow", "Right_Elbow", "Left_Wrist", "Right_Wrist", "Left_Hand", "Right_Hand"]
N_USED = 22                                                     # 手（22、23）的旋转没有记录，GMR 的 G1 映射也不用


def gmr_input_from_sonic(smpl_pose, smpl_joints, body_quat_w):
    """返回 (位置 (T, 22, 3), 朝向 (T, 22, 4) wxyz)，按 PICO_BODY_NAMES 的前 22 个排列，可直接组成 GMR 的 human_data。"""
    smpl_pose, smpl_joints, body_quat_w = (np.asarray(x, np.float64) for x in (smpl_pose, smpl_joints, body_quat_w))
    q_rec = Rot.from_quat(body_quat_w, scalar_first=True)
    O = [None] * N_USED
    O[0] = q_rec * Rot.from_quat([0.5, 0.5, 0.5, 0.5], scalar_first=True)
    for j in range(1, N_USED):
        O[j] = O[SMPL_PARENTS[j]] * Rot.from_rotvec(smpl_pose[:, j - 1])
    ry = Rot.from_euler("y", 180, degrees=True)
    quat = np.stack([(O[j] * ry).as_quat(scalar_first=True) for j in range(N_USED)], 1)
    rel = smpl_joints - smpl_joints[:, :1]
    pos = np.stack([q_rec.apply(rel[:, j]) for j in range(N_USED)], 1)
    height = -np.minimum(pos[:, 10, 2], pos[:, 11, 2])
    pos[:, :, 2] += height[:, None]
    return pos, quat


def sonic_from_raw(global_quat_wxyz_yup):
    """正向（只用于测试）：PICO 原始全局朝向 (T, 24, 4)，y 向上 → SONIC 记录的 (smpl_pose (T, 21, 3), body_quat_w (T, 4))。"""
    G = [Rot.from_quat(global_quat_wxyz_yup[:, j], scalar_first=True) for j in range(24)]
    ry = Rot.from_euler("y", 180, degrees=True)
    A = [g * ry for g in G]
    pose = np.stack([(A[SMPL_PARENTS[j]].inv() * A[j]).as_rotvec() for j in range(1, 22)], 1)
    root = Rot.from_euler("x", 90, degrees=True) * A[0] * Rot.from_quat([0.5, 0.5, 0.5, 0.5], scalar_first=True).inv()
    return pose, root.as_quat(scalar_first=True)


def load_summary(npz_path):
    """读“按包取最新帧”的汇总文件。返回 dict：姿态数组、每帧所用样本的头显时间戳和电脑读取时刻（纳秒）。"""
    with np.load(Path(npz_path), allow_pickle=False) as z:
        return {k: z[k] for k in ("smpl_pose", "smpl_joints", "body_quat_w", "frame_index", "source_device_timestamp_ns",
                                  "source_pc_monotonic_ns", "event_monotonic_ns")}
