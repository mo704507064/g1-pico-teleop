"""pico2g1/wrist.py：从手的朝向直接算手腕关节角。"""
import numpy as np

from pico2g1 import wrist as W

XML = """<mujoco><compiler angle="radian"/><worldbody><body name="pelvis" pos="0 0 1"><freejoint/><geom size="0.05"/>
 %s</body></worldbody></mujoco>"""
ARM = """<body name="{s}_elbow_link" pos="0 {y} 0.3"><joint name="{s}_elbow_joint" axis="0 1 0" range="-1 2"/><geom size="0.02"/>
  <body name="{s}_wrist_roll_link" pos="0.1 0 0"><joint name="{s}_wrist_roll_joint" axis="1 0 0" range="-1.97 1.97"/><geom size="0.02"/>
   <body name="{s}_wrist_pitch_link" pos="0.04 0 0"><joint name="{s}_wrist_pitch_joint" axis="0 1 0" range="-1.61 1.61"/><geom size="0.02"/>
    <body name="{s}_wrist_yaw_link" pos="0.04 0 0"><joint name="{s}_wrist_yaw_joint" axis="0 0 1" range="-1.61 1.61"/><geom size="0.02"/></body></body></body></body>"""


def _model():
    import mujoco
    return mujoco.MjModel.from_xml_string(XML % (ARM.format(s="left", y=0.2) + ARM.format(s="right", y=-0.2)))


def test_wrist_angles_are_recovered_from_the_hand_orientation():
    import mujoco
    m = _model(); d = mujoco.MjData(m); S = W.WristSolver(m); rng = np.random.default_rng(0)
    hand = {s: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{s}_wrist_yaw_link") for s in ("left", "right")}
    for _ in range(30):
        q = np.zeros(m.nq); q[:3] = rng.normal(0, 1, 3); qq = rng.normal(0, 1, 4); q[3:7] = qq / np.linalg.norm(qq)
        q[7:] = rng.uniform(-1.2, 1.2, m.nq - 7)                         # 肘和手腕都在限位以内
        d.qpos[:] = q; mujoco.mj_kinematics(m, d)
        # 目标朝向 = 手的连杆朝向；换算回“PICO 手腕朝向”要右乘偏移的逆
        R = {s: d.xmat[hand[s]].reshape(3, 3) @ W.LINK_OFFSET[s].T for s in hand}
        blank = q.copy(); blank[[a for s in S.side.values() for a in s["adr"]]] = 0.0
        out, hit = S.solve(blank, R["left"], R["right"])
        assert np.allclose(out, q, atol=1e-8) and not hit["left"] and not hit["right"]


def test_angles_beyond_the_joint_range_are_clipped_and_reported():
    import mujoco
    m = _model(); d = mujoco.MjData(m); S = W.WristSolver(m)
    q = np.zeros(m.nq); q[3] = 1.0
    adr = S.side["left"]["adr"]
    q[adr[2]] = 1.9                                                      # 超出 yaw 的限位 1.61
    d.qpos[:] = q; mujoco.mj_kinematics(m, d)
    hand = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "left_wrist_yaw_link")
    out, hit = S.solve(np.r_[0, 0, 0, 1, np.zeros(m.nq - 4)], d.xmat[hand].reshape(3, 3) @ W.LINK_OFFSET["left"].T, W.LINK_OFFSET["right"].T)
    assert hit["left"] and not hit["right"] and abs(out[adr[2]] - 1.61) < 1e-9 and np.allclose(out[S.side["right"]["adr"]], 0, atol=1e-9)


def test_pico_frame_conversion_matches_the_recording_helper():
    rng = np.random.default_rng(1)
    bp = np.zeros((24, 7)); qq = rng.normal(0, 1, (24, 4)); bp[:, 3:] = qq / np.linalg.norm(qq, axis=1, keepdims=True)
    names = [f"j{i}" for i in range(24)]; names[20], names[21] = "Left_Wrist", "Right_Wrist"
    R = W.pico_hand_rotations(bp, names)
    # 和 tools/pico_raw_recording.py 的四元数算法一致：先左乘“Unity → 右手系”的旋转
    from pico2g1.rotonet import quat_to_mat
    for s, i in (("left", 20), ("right", 21)):
        qx, qy, qz, qw = bp[i, 3:]
        assert np.allclose(R[s], W.UNITY_TO_RH @ quat_to_mat(np.array([qw, qx, qy, qz])))
        assert np.allclose(R[s] @ R[s].T, np.eye(3), atol=1e-12)


def test_a_target_turning_past_half_a_turn_stays_at_the_same_joint_limit():
    """手腕滚转的目标从 +170° 转到 +190°（也就是 −170°）时，不能从 +限位 一下跳到 −限位。"""
    import mujoco
    m = _model(); d = mujoco.MjData(m); S = W.WristSolver(m); adr = S.side["left"]["adr"]
    hand = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "left_wrist_yaw_link"); out = []
    for deg in np.arange(150.0, 211.0, 5.0):
        q = np.zeros(m.nq); q[3] = 1.0; q[adr[0]] = np.radians(deg)
        d.qpos[:] = q; mujoco.mj_kinematics(m, d)
        o, hit = S.solve(np.r_[0, 0, 0, 1, np.zeros(m.nq - 4)], d.xmat[hand].reshape(3, 3) @ W.LINK_OFFSET["left"].T, W.LINK_OFFSET["right"].T)
        out.append(o[adr[0]]); assert hit["left"]
    assert np.allclose(out, 1.97)                                        # 一直贴在同一侧限位
    S.reset()                                                            # 重新开始后没有“上一拍”，按最近的一侧取
    q = np.zeros(m.nq); q[3] = 1.0; q[adr[0]] = np.radians(-170.0); d.qpos[:] = q; mujoco.mj_kinematics(m, d)
    o, _ = S.solve(np.r_[0, 0, 0, 1, np.zeros(m.nq - 4)], d.xmat[hand].reshape(3, 3) @ W.LINK_OFFSET["left"].T, W.LINK_OFFSET["right"].T)
    assert abs(o[adr[0]] + 1.97) < 1e-9
