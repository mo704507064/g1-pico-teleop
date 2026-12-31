"""solver="split" 的测试：用玩具机器人和真实的 mink 求解。没装 mink 的环境里跳过（装了 GMR 的环境里会跑）。"""
import numpy as np
import pytest

mink = pytest.importorskip("mink")
import mujoco  # noqa: E402
from scipy.spatial.transform import Rotation as Rot  # noqa: E402

from integration.sim2real.robust_retarget import RobustRetarget  # noqa: E402
from tests.conftest import TOY  # noqa: E402

FRAMES = {"Pelvis": "pelvis", "Spine3": "torso_link", "Left_Foot": "left_foot_link", "Right_Foot": "right_foot_link",
          "Left_Knee": "left_knee_link", "Right_Knee": "right_knee_link",
          "Left_Elbow": "left_elbow_link", "Right_Elbow": "right_elbow_link", "Left_Wrist": "left_hand_link", "Right_Wrist": "right_hand_link"}
ARMS = ("Left_Elbow", "Right_Elbow", "Left_Wrist", "Right_Wrist")


class ToyGmr:
    """和 GMR 对象同样的接口：两张表的任务、configuration、求解参数。手臂只匹配朝向，和 GMR 的 G1 配置一样。"""
    def __init__(self):
        self.model = mujoco.MjModel.from_xml_path(TOY)
        self.configuration = mink.Configuration(self.model)
        self.solver, self.damping, self.max_iter = "daqp", 0.5, 10
        self.ik_limits = [mink.ConfigurationLimit(self.model)]
        self.human_root_name = "Pelvis"
        self.human_scale_table = {n: 1.0 for n in FRAMES}
        self.pos_offsets1 = {n: np.zeros(3) for n in FRAMES}
        self.rot_offsets1 = {n: Rot.identity() for n in FRAMES}
        mk = lambda f, pw, rw: mink.FrameTask(frame_name=f, frame_type="body", position_cost=pw, orientation_cost=rw, lm_damping=1)   # noqa: E731
        self.human_body_to_task1 = {n: mk(f, 0.0 if n in ARMS else (100.0 if "Foot" in n else 0.0), 10.0) for n, f in FRAMES.items()}
        self.human_body_to_task2 = {n: mk(f, 0.0 if n in ARMS else (100.0 if "Foot" in n else 10.0), 10.0 if n in ARMS else 5.0) for n, f in FRAMES.items()}
        self.tasks1, self.tasks2 = list(self.human_body_to_task1.values()), list(self.human_body_to_task2.values())
        self.scaled_human_data = None
        self.ground_offset = 0.0

    def error1(self):
        return np.linalg.norm(np.concatenate([t.compute_error(self.configuration) for t in self.tasks1]))

    def error2(self):
        return np.linalg.norm(np.concatenate([t.compute_error(self.configuration) for t in self.tasks2]))


def human_from_q(q, arm_twist_deg=0.0):
    """把机器人放到姿态 q，读出各任务刚体的位姿当作“人体数据”；arm_twist_deg ≠ 0 时把手臂的朝向目标绕竖直轴多转这么多（机器人做不到）。"""
    m = mujoco.MjModel.from_xml_path(TOY); d = mujoco.MjData(m)
    d.qpos[:] = q; mujoco.mj_kinematics(m, d)
    out = {}
    for n, f in FRAMES.items():
        b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f)
        quat = d.xquat[b].copy()
        if n in ARMS and arm_twist_deg:
            quat = (Rot.from_euler("z", arm_twist_deg, degrees=True) * Rot.from_quat(quat, scalar_first=True)).as_quat(scalar_first=True)
        out[n] = (d.xpos[b].copy(), quat)
    return out


def pose(t):
    m = mujoco.MjModel.from_xml_path(TOY)
    q = np.zeros(m.nq); q[2] = 0.8; q[3] = 1.0
    j = lambda n: int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)])   # noqa: E731
    q[j("left_hip_pitch_joint")] = -0.4 * np.sin(3 * t); q[j("left_knee_joint")] = 0.5 + 0.4 * np.sin(3 * t)
    q[j("right_hip_pitch_joint")] = 0.4 * np.sin(3 * t); q[j("right_knee_joint")] = 0.5 - 0.4 * np.sin(3 * t)
    q[j("waist_yaw_joint")] = 0.2 * np.sin(2 * t)
    q[j("left_shoulder_pitch_joint")] = 0.8 * np.sin(4 * t); q[j("left_elbow_joint")] = 0.6
    q[j("right_shoulder_pitch_joint")] = -0.8 * np.sin(4 * t); q[j("right_elbow_joint")] = 0.6
    return q


def run(solver, twist=0.0, T=60, **kw):
    r = RobustRetarget(ToyGmr(), rate_hz=90.0, gate="off", solver=solver, joint_vel_limit=None, **kw)
    out = []
    for i in range(T):
        t = i / 90.0
        out.append(r.retarget(human_from_q(pose(t), twist if i >= T // 2 else 0.0), t_ns=int(t * 1e9)))
    return np.array(out), r


def test_unreachable_arm_targets_do_not_move_the_lower_body_or_torso():
    """后半段把手臂的朝向目标绕竖直轴多转 80°：玩具机器人的手臂只能前后摆，做不到。
    原版求解会转腰（甚至带动腿）去凑；分开求解时腰和腿必须和手臂目标正常时一样。"""
    m = mujoco.MjModel.from_xml_path(TOY)
    arm = [int(m.jnt_qposadr[j]) for j in range(1, m.njnt) if any(s in mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) for s in ("shoulder", "elbow"))]
    rest = [k for k in range(7, m.nq) if k not in arm]
    clean, _ = run("split", restart_deg=0.0)
    bad, _ = run("split", twist=80.0, restart_deg=0.0)
    assert np.abs(bad[:, rest] - clean[:, rest]).max() < 1e-6 and np.abs(bad[:, :7] - clean[:, :7]).max() < 1e-6
    s_clean, _ = run("stock")
    s_bad, _ = run("stock", twist=80.0)
    assert np.abs(s_bad[30:, rest] - s_clean[30:, rest]).max() > 0.2       # 原版：腰被拖走 10° 以上


def test_warm_start_extrapolates_the_lower_body_only_and_cache_is_not_touched_by_the_limit():
    """起点外推只动下半身和躯干；手臂从上一帧的解出发。输出限速就地改返回值时，缓存里求解器自己的解不能跟着变。"""
    lim = np.full(9, 1e3); lim[-4:] = 0.5                                   # 把手臂的输出限得很紧，逼出限速
    r = RobustRetarget(ToyGmr(), rate_hz=90.0, gate="off", solver="split", joint_vel_limit=lim, restart_deg=0.0)
    free = RobustRetarget(ToyGmr(), rate_hz=90.0, gate="off", solver="split", joint_vel_limit=None, restart_deg=0.0)
    for i in range(40):
        t = i / 90.0
        a = r.retarget(human_from_q(pose(t)), t_ns=int(t * 1e9)); b = free.retarget(human_from_q(pose(t)), t_ns=int(t * 1e9))
        assert np.allclose(r._sol[-1][0], free._sol[-1][0], atol=1e-9)     # 求解器自己的解不受限速影响
    assert r.stats["out_clamped"] > 0 and np.abs(a[7:] - b[7:]).max() > 1e-3
    m = mujoco.MjModel.from_xml_path(TOY)
    arm_q = sorted(int(x) for x in r._arm_q)
    assert arm_q == sorted(int(m.jnt_qposadr[j]) for j in range(1, m.njnt) if any(s in mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) for s in ("shoulder", "elbow")))
    assert r.warm_arms is False and len(r._sides) == 2
