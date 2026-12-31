import numpy as np
import pytest

from integration.sim2real.g1_motor_limits import MOTORS, g1_joint_vel_limits, joint_group, motor_of

G1 = [f"{s}_{j}_joint" for s in ("left", "right") for j in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")] + \
     ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"] + \
     [f"{s}_{j}_joint" for s in ("left", "right") for j in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")]


def lim(**kw):
    return dict(zip(G1, g1_joint_vel_limits(G1, **kw)))


def test_urdf_values_for_the_common_variant():
    """mode 5（g1_29dof_rev_1_0）：和 unitree_ros 的 URDF 一致。"""
    v = lim(mode_machine=5)
    assert len(G1) == 29
    assert v["left_hip_pitch_joint"] == 32 and v["right_hip_yaw_joint"] == 32 and v["waist_yaw_joint"] == 32
    assert v["left_hip_roll_joint"] == 20 and v["right_knee_joint"] == 20
    assert v["left_ankle_pitch_joint"] == 30 and v["waist_roll_joint"] == 30
    assert v["left_elbow_joint"] == 37 and v["right_wrist_roll_joint"] == 37
    assert v["left_wrist_pitch_joint"] == 22 and v["right_wrist_yaw_joint"] == 22


def test_variants_differ_only_where_the_motors_differ():
    a, b = lim(mode_machine=5), lim(mode_machine=15)
    changed = {n for n in G1 if a[n] != b[n]}
    assert changed == {n for n in G1 if "hip_pitch" in n or "wrist_pitch" in n or "wrist_yaw" in n}
    assert b["left_hip_pitch_joint"] == 20 and b["left_wrist_pitch_joint"] == 27
    assert lim(mode_machine=18)["waist_pitch_joint"] == 26.9


def test_unknown_mode_takes_the_slower_motor():
    v = lim()
    for m in (5, 6, 11, 12, 13, 14, 15, 16, 18):
        w = lim(mode_machine=m)
        assert all(v[n] <= w[n] or "waist" in n for n in G1)
    with pytest.raises(ValueError):
        lim(mode_machine=23)


def test_full_torque_speed_is_below_the_urdf_limit():
    u, f = lim(mode_machine=5), lim(mode_machine=5, kind="full_torque")
    assert all(f[n] <= u[n] for n in G1)
    assert f["left_knee_joint"] == MOTORS["N7520-22.5"]["x1"] == 14.5
    assert f["left_ankle_roll_joint"] == u["left_ankle_roll_joint"]     # 连杆关节没有曲线


def test_wrist_and_arm_caps_leave_legs_and_waist_alone():
    u, c = lim(), lim(wrist=10, arm=20)
    for n in G1:
        g = joint_group(n)
        if g in ("legs", "waist"):
            assert c[n] == u[n]
        elif g == "wrist":
            assert c[n] == 10
        else:
            assert c[n] == 20
    assert lim(wrist=50) == u and lim(ceiling=25)["left_hip_pitch_joint"] == 20 and lim(ceiling=25)["left_elbow_joint"] == 25


def test_every_motor_curve_is_consistent():
    for m in MOTORS.values():
        assert 0 < m["x1"] < m["x2"] and m["x1"] <= m["urdf"] <= m["x2"] + 1e-9 or m["urdf"] <= m["x1"]
    assert motor_of("left_knee_joint") == "N7520-22.5" and motor_of("waist_roll_joint") == "linkage"
    with pytest.raises(KeyError):
        motor_of("head_joint")


def test_settled_settings_agree_across_patch_and_tools():
    """发布程序补丁的默认值、真实数据评估工具、进策略之前的核对工具，三处的定版设置要一致。"""
    import re
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    patch = (root / "integration/sim2real/sim2real_90hz.patch").read_text()
    assert '+    robust_solver: Literal["gmr", "fast", "stock", "split"] = "split"' in patch
    assert "+    robust_vel_limit: float = 0.0" in patch and "+    robust_g1_mode: int = 0" in patch
    wrist = float(re.search(r"\+    robust_wrist_vel_limit: float = ([0-9.]+)", patch).group(1))
    sys.path.insert(0, str(root / "tools"))
    src_eval = (root / "tools/eval_real_pico.py").read_text()
    src_chain = (root / "tools/check_prepolicy_chain.py").read_text()
    assert float(re.search(r"^WRIST_LIMIT = ([0-9.]+)", src_eval, re.M).group(1)) == wrist
    assert f'SETTLED = dict(gate="enforce", solver="split", joint_vel_limit=lambda names: g1_joint_vel_limits(names, wrist={wrist}))' in src_chain
