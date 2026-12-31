"""Unitree G1 各关节的速度上限，用于重定向输出的限速（RobustRetarget 的 joint_vel_limit）。

数值来源（都是宇树自己的仓库，2026-12 读取）：
  URDF_VEL   unitree_ros（42af079）robots/g1_description 里各 URDF 的 <limit velocity=...>，单位 rad/s。
             MimicLite 的 mimic_lite/assets/g1.py 和 unitree_rl_lab 的仿真用的是同一组数。
  TN_CURVE   unitree_rl_lab（4960b84）unitree_actuators.py 里电机的力矩–转速曲线：
             X1 = 还能输出峰值力矩的最高转速（曲线拐点），X2 = 空载转速，Y1 = 峰值力矩（力矩和转速同向）。
             超过 X1 之后可用力矩线性下降，到 X2 降为零。

哪个关节用哪种电机，取决于机器人的 mode_machine（App：设备 → 数据 → 机器人 → 机型；见 g1_description/README.md）：
  髋 pitch   7520-14.3（mode 5、6、13、14）或 7520-22.5（mode 11、12、15、16、18）
  腕 pitch/yaw   4010（mode 5、6、11、12）或 5010（mode 13、14、15、16、18）
  髋 roll、膝 7520-22.5；髋 yaw、腰 yaw 7520-14.3；肩、肘、腕 roll 5020
  踝 pitch/roll、腰 roll/pitch 是两个 5020 通过连杆驱动，关节端的上限只有 URDF 给的值，没有公开的力矩–转速曲线。

注意：G1+（g1_pl，mode 23）换了一批电机（5019、6010、7519），这里没有收录。
"""
import re

import numpy as np

# 电机：X1（峰值力矩下的最高转速）、X2（空载转速）、Y1（峰值力矩，N·m）、URDF 里的 velocity。单位 rad/s。
MOTORS = {
    "N7520-14.3": dict(x1=22.63, x2=35.52, y1=71.0, urdf=32.0),
    "N7520-22.5": dict(x1=14.5, x2=22.7, y1=111.0, urdf=20.0),
    "N5020-16": dict(x1=30.86, x2=40.13, y1=24.8, urdf=37.0),
    "N5010-16": dict(x1=27.0, x2=41.5, y1=9.5, urdf=27.0),
    "W4010-25": dict(x1=15.3, x2=24.76, y1=4.8, urdf=22.0),
}
LINKAGE_URDF = 30.0                                   # 踝、腰 roll/pitch 在 URDF 里的 velocity（mode 18 的腰 roll/pitch 是 26.9）
HIP_PITCH_14 = (5, 6, 13, 14)
WRIST_4010 = (5, 6, 11, 12)
KNOWN_MODES = (5, 6, 11, 12, 13, 14, 15, 16, 18)


def base_name(joint):
    return re.sub(r"_joint$", "", re.sub(r"^(left|right)_", "", joint))


def motor_of(joint, mode_machine=None):
    """关节用的电机型号；连杆驱动的关节返回 "linkage"。mode_machine=None 时，有两种可能的关节取转速较低的那种。"""
    b = base_name(joint)
    if mode_machine is not None and int(mode_machine) not in KNOWN_MODES:
        raise ValueError(f"mode_machine={mode_machine} 没有收录（收录的有 {KNOWN_MODES}）")
    if b == "hip_pitch":
        return "N7520-14.3" if mode_machine in HIP_PITCH_14 else "N7520-22.5"
    if b in ("hip_yaw", "waist_yaw"):
        return "N7520-14.3"
    if b in ("hip_roll", "knee"):
        return "N7520-22.5"
    if b in ("ankle_pitch", "ankle_roll", "waist_roll", "waist_pitch"):
        return "linkage"
    if b in ("wrist_pitch", "wrist_yaw"):
        return "N5010-16" if (mode_machine is not None and mode_machine not in WRIST_4010) else "W4010-25"
    if b in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll"):
        return "N5020-16"
    raise KeyError(f"不认识的关节：{joint}")


def joint_group(joint):
    b = base_name(joint)
    if b.startswith(("hip", "knee", "ankle")):
        return "legs"
    if b.startswith("waist"):
        return "waist"
    if b.startswith("wrist"):
        return "wrist"
    return "arm"


def g1_joint_vel_limits(joint_names, mode_machine=None, kind="urdf", wrist=None, arm=None, ceiling=None):
    """每个关节的速度上限（rad/s），顺序同 joint_names。

    kind="urdf"         宇树 URDF 里的上限（MimicLite 训练时仿真用的也是这组）；
    kind="full_torque"  电机还能输出峰值力矩的最高转速 X1；连杆驱动的关节没有曲线，仍用 URDF 的值。
    wrist / arm         给了就再把手腕三个关节 / 肩和肘压到不超过这个值（腿和腰不受影响）。
    ceiling             给了就对所有关节再取一次上限。
    """
    assert kind in ("urdf", "full_torque")
    out = np.zeros(len(joint_names))
    for k, n in enumerate(joint_names):
        m = motor_of(n, mode_machine)
        if m == "linkage":
            v = 26.9 if (mode_machine == 18 and base_name(n).startswith("waist")) else LINKAGE_URDF
        else:
            v = MOTORS[m]["x1" if kind == "full_torque" else "urdf"]
        g = joint_group(n)
        if wrist is not None and g == "wrist":
            v = min(v, float(wrist))
        if arm is not None and g == "arm":
            v = min(v, float(arm))
        if ceiling is not None:
            v = min(v, float(ceiling))
        out[k] = v
    return out


def model_joint_names(model):
    """mujoco 模型里除浮动基之外的关节名，顺序同 qpos[7:]。"""
    import mujoco
    return [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(1, model.njnt)]


# 关节活动范围（rad），取自宇树 unitree_ros 42af079 的 g1_29dof_rev_1_0.urdf。
# GMR 自带的 g1_mocap_29dof.xml 把其中一部分收窄了（例如髋俯仰 ±90°，URDF 是 −145°..165°），在线重定向的结果因此被卡在窄范围里。
# 训练数据如果是用完整范围重定向的（例如 roto 重定向的 BONES-SEED，髋俯仰到 −145°），在线端要放宽到一致，见 RobustRetarget 的 joint_range。
G1_URDF_JOINT_RANGE = {
    "left_hip_pitch_joint": (-2.5307, 2.8798),
    "left_hip_roll_joint": (-0.5236, 2.9671),
    "left_hip_yaw_joint": (-2.7576, 2.7576),
    "left_knee_joint": (-0.087267, 2.8798),
    "left_ankle_pitch_joint": (-0.87267, 0.5236),
    "left_ankle_roll_joint": (-0.2618, 0.2618),
    "right_hip_pitch_joint": (-2.5307, 2.8798),
    "right_hip_roll_joint": (-2.9671, 0.5236),
    "right_hip_yaw_joint": (-2.7576, 2.7576),
    "right_knee_joint": (-0.087267, 2.8798),
    "right_ankle_pitch_joint": (-0.87267, 0.5236),
    "right_ankle_roll_joint": (-0.2618, 0.2618),
    "waist_yaw_joint": (-2.618, 2.618),
    "waist_roll_joint": (-0.52, 0.52),
    "waist_pitch_joint": (-0.52, 0.52),
    "left_shoulder_pitch_joint": (-3.0892, 2.6704),
    "left_shoulder_roll_joint": (-1.5882, 2.2515),
    "left_shoulder_yaw_joint": (-2.618, 2.618),
    "left_elbow_joint": (-1.0472, 2.0944),
    "left_wrist_roll_joint": (-1.972222054, 1.972222054),
    "left_wrist_pitch_joint": (-1.614429558, 1.614429558),
    "left_wrist_yaw_joint": (-1.614429558, 1.614429558),
    "right_shoulder_pitch_joint": (-3.0892, 2.6704),
    "right_shoulder_roll_joint": (-2.2515, 1.5882),
    "right_shoulder_yaw_joint": (-2.618, 2.618),
    "right_elbow_joint": (-1.0472, 2.0944),
    "right_wrist_roll_joint": (-1.972222054, 1.972222054),
    "right_wrist_pitch_joint": (-1.614429558, 1.614429558),
    "right_wrist_yaw_joint": (-1.614429558, 1.614429558),
}

JOINT_RANGE_PRESETS = {
    "hip_pitch": ("left_hip_pitch_joint", "right_hip_pitch_joint"),   # 只放宽髋俯仰：深蹲、高抬腿不再卡在 −90°
    "legs": tuple(n for n in G1_URDF_JOINT_RANGE if any(k in n for k in ("hip", "knee", "ankle"))),
    "urdf": tuple(G1_URDF_JOINT_RANGE),                               # 全部 29 个关节都用 URDF 的范围
}


def g1_joint_range(preset):
    """按预设名返回 {关节名: (下限, 上限)}（rad）。preset 也可以直接是这样一个字典。"""
    if isinstance(preset, dict):
        return {k: (float(lo), float(hi)) for k, (lo, hi) in preset.items()}
    if preset not in JOINT_RANGE_PRESETS:
        raise ValueError(f"未知的关节范围预设 {preset!r}，可选：{sorted(JOINT_RANGE_PRESETS)}")
    return {n: G1_URDF_JOINT_RANGE[n] for n in JOINT_RANGE_PRESETS[preset]}
