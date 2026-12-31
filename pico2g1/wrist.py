"""手腕不走网络：用 PICO 的手腕朝向和机器人前臂的姿态，直接算出每只手腕的三个关节角。

为什么单独处理：重定向网络的输入是 17 个点的位置，手怎么转从“肘到腕”这一个方向里看不出来；
闭环时手腕只能照着上一帧接续，误差越积越大（真实数据上到了七十多度）。

做法（解析计算，不是迭代求解）：
  1. 目标：机器人手的连杆（*_wrist_yaw_link）在世界里的朝向 = PICO 手腕的朝向 × 一个固定的转换。
     这个转换取自 GMR 的 xrobot_to_g1.json（左手绕 y 转 180°，右手绕 x 转 180°），所以和现在在线用的 GMR 目标一致。
  2. 机器人前臂连杆（*_elbow_link）的朝向由网络给的肩、肘关节角经正运动学得到。
  3. G1 的手腕是 roll(x) → pitch(y) → yaw(z) 三个关节依次相连，连杆之间没有固定的偏转，
     所以 前臂ᵀ · 目标 = Rx(roll) · Ry(pitch) · Rz(yaw)，直接拆出三个角，再夹到关节限位以内。

    solver = WristSolver(mujoco_model)
    R = pico_hand_rotations(body_pose_row, names)          # PICO 一帧 → 左右手腕的朝向（z 朝上的世界系）
    q = solver.solve(q, R["left"], R["right"])             # q 是网络给的 qpos (36,)；返回手腕填好的 qpos

在真实录制上，给同样的手臂姿态时，它和 GMR 解出的手腕在限位以内相差 0.1° 以内（tools/check_wrist_solver.py）。
"""
import numpy as np

from .bvh import euler_from_matrix
from .rotonet import quat_to_mat

# GMR 的 coordinate_transform_unity_data：Unity（y 朝上）→ 右手系（z 朝上）
UNITY_TO_RH = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
# GMR xrobot_to_g1.json 里 *_wrist_yaw_link ← *_Wrist 的旋转偏移（四元数 w, x, y, z）
LINK_OFFSET = {"left": quat_to_mat(np.array([0.0, 0.0, 1.0, 0.0])), "right": quat_to_mat(np.array([0.0, 1.0, 0.0, 0.0]))}
PICO_WRIST = {"left": "Left_Wrist", "right": "Right_Wrist"}


def pico_hand_rotations(body_pose, names):
    """PICO 的一帧 body_pose (24, 7) = x, y, z, qx, qy, qz, qw（SDK 原样，Unity 坐标）→ {"left": R, "right": R}，z 朝上的世界系里手腕的朝向。"""
    names = [str(n) for n in names]
    out = {}
    for s, n in PICO_WRIST.items():
        qx, qy, qz, qw = np.asarray(body_pose, np.float64)[names.index(n), 3:7]
        out[s] = UNITY_TO_RH @ quat_to_mat(np.array([qw, qx, qy, qz]))
    return out


class WristSolver:
    def __init__(self, mjcf_model):
        import mujoco
        self.m, self.data = mjcf_model, mujoco.MjData(mjcf_model)
        name = lambda kind, i: mujoco.mj_id2name(mjcf_model, kind, i)
        jn = [name(mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(mjcf_model.njnt)]
        self.side = {}
        for s in ("left", "right"):
            j = [jn.index(f"{s}_wrist_{a}_joint") for a in ("roll", "pitch", "yaw")]
            for k, axis in zip(j, np.eye(3)):                             # 三个关节依次绕 x、y、z，且连杆之间没有固定偏转，下面的拆法才成立
                assert np.allclose(mjcf_model.jnt_axis[k], axis) and np.allclose(mjcf_model.body_quat[mjcf_model.jnt_bodyid[k]], [1, 0, 0, 0]), f"{jn[k]} 不是预期的手腕结构"
            self.side[s] = dict(elbow=mujoco.mj_name2id(mjcf_model, mujoco.mjtObj.mjOBJ_BODY, f"{s}_elbow_link"), adr=[int(mjcf_model.jnt_qposadr[k]) for k in j],
                                lo=mjcf_model.jnt_range[j, 0].copy(), hi=mjcf_model.jnt_range[j, 1].copy())
        self.prev = {}

    def reset(self):
        """忘掉上一拍的手腕角（换一段动作、或中断之后重新开始时调用）。"""
        self.prev = {}

    def solve(self, q, R_left, R_right, clip=True):
        """q (36,)：根 + 29 个关节（手腕那 6 个的值不用）；R_left、R_right：pico_hand_rotations 给的手腕朝向。返回手腕填好的 qpos 和每只手是否碰到限位。"""
        import mujoco
        q = np.array(q, np.float64)
        self.data.qpos[:] = q; mujoco.mj_kinematics(self.m, self.data)
        hit = {}
        for s, R in (("left", R_left), ("right", R_right)):
            c = self.side[s]
            Re = self.data.xmat[c["elbow"]].reshape(3, 3)
            ang = np.radians(euler_from_matrix(Re.T @ (np.asarray(R, np.float64) @ LINK_OFFSET[s]), "XYZ"))
            if s in self.prev:                                                # 同一个朝向的角度差 360° 的整数倍都算对：取离上一拍最近的那个。
                ang = self.prev[s] + (ang - self.prev[s] + np.pi) % (2 * np.pi) - np.pi   # 否则目标转过 ±180° 时，会从一侧限位直接跳到另一侧（一拍 226°）
            lim = np.clip(ang, c["lo"], c["hi"]) if clip else ang
            hit[s] = bool(np.any(np.abs(lim - ang) > 1e-9))
            q[c["adr"]] = lim; self.prev[s] = np.array(lim)
        return q, hit
