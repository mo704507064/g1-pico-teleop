"""用 MimicLite 自己的类核对 late_tracking.py：取数、坐标变换、三个观测项的替换。没有 MimicLite 源码时跳过。"""
import types
import warnings

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation as Rot

from tests.mimiclite_paths import add_paths, stub_mjhub_if_missing

add_paths()
stub_mjhub_if_missing()
try:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from active_adaptation.utils.math import matrix_from_quat, quat_conjugate, quat_mul
        from mimic_lite.tasks.observations.track import ref_body_pos_future_local, ref_joint_pos_future, ref_root_ori_future_b
        from mimic_lite.tasks.transforms import _body_pose_in_anchor_frame
        from integration.mimiclite import late_tracking as LT
except Exception as e:                                           # noqa: BLE001
    pytest.skip(f"MimicLite 不可用：{type(e).__name__}: {e}", allow_module_level=True)

N, J, DT = 64, 7, 0.02
STEPS = [-8, -4, -2, 0, 1, 2, 3, 4, 8, 12, 16]                 # 教师的参考步（command.future_steps）
STUDENT = [-8, -4, -2, 0, 1, 2, 3]


def _motion(steps, constant_velocity, seed=0):
    """参考轨迹在各参考步上的值：根位置、根朝向、关节角。constant_velocity=False 时带加速度。"""
    rng = np.random.default_rng(seed)
    t = np.asarray(steps, float) * DT
    v, a = rng.normal(0, 1, (N, 3)), (0 if constant_velocity else 1) * rng.normal(0, 40, (N, 3))
    vj, aj = rng.normal(0, 2, (N, J)), (0 if constant_velocity else 1) * rng.normal(0, 80, (N, J))
    w = rng.normal(0, 1.5, (N, 3)); aw = (0 if constant_velocity else 1) * rng.normal(0, 30, (N, 3))
    q0 = Rot.random(N, random_state=1)
    pos = np.stack([v * tt + 0.5 * a * tt * tt for tt in t], 1) + rng.normal(0, 1, (N, 1, 3))
    joint = np.stack([vj * tt + 0.5 * aj * tt * tt for tt in t], 1)
    quat = np.stack([(Rot.from_rotvec(w * tt + 0.5 * aw * tt * tt) * q0).as_quat(scalar_first=True) for tt in t], 1)
    f = lambda x: torch.tensor(x, dtype=torch.float32)
    return f(pos), f(quat), f(joint)


def _command(steps=STEPS, late_step=3, constant_velocity=True, prob=1.0, noise=(None, None, None), dataset=None):
    cmd = object.__new__(LT.RobotTrackingLate)                   # 不走父类的构造（那需要仿真环境和动作库）
    cmd._initialized = True
    origins = torch.randn(N, 3)
    cmd.env = types.SimpleNamespace(num_envs=N, device=torch.device("cpu"), step_dt=DT, scene=types.SimpleNamespace(env_origins=origins))
    cmd.late_step, cmd.late_prob, cmd.late_max_s, cmd.late_base_s = late_step, prob, 0.012, (0.008, 0.014)
    cmd._late_noise_cfg, cmd._late_noise = noise, [0.0 if v is None else float(v) for v in noise]
    cmd._late_ready, cmd._late_checked = False, False
    cmd.future_steps = torch.tensor(steps)
    cmd.obs_current_step_index = steps.index(0)
    cmd.root_body_name, cmd.obs_body_names = "pelvis", ["pelvis"]
    pos, quat, joint = _motion(steps, constant_velocity)
    cmd.ref_root_pos_future_w, cmd.ref_root_quat_future_w, cmd.ref_joint_pos_future_ = pos + origins[:, None], quat, joint
    cmd.ref_anchor_pos_future_w = cmd.ref_root_pos_future_w + 0.1          # 锚点是另一个连杆：位置和朝向都和根不同
    cmd.ref_anchor_quat_future_w = quat_mul(torch.tensor(Rot.random(N, random_state=2).as_quat(scalar_first=True), dtype=torch.float32)[:, None], quat)
    cmd.robot_root_pos_w = cmd.ref_root_pos_future_w[:, cmd.obs_current_step_index] + 0.05 * torch.randn(N, 3)
    cmd.robot_root_quat_w = torch.tensor(Rot.random(N, random_state=3).as_quat(scalar_first=True), dtype=torch.float32)
    # 父类会算好的两个真值缓冲区（公式同父类，但不经过 torch.compile）
    cmd.ref_root_ori_future_b_matrix = matrix_from_quat(quat_mul(quat_conjugate(cmd.robot_root_quat_w)[:, None].expand_as(quat), quat))
    c = cmd.obs_current_step_index
    local, _ = _body_pose_in_anchor_frame(cmd.ref_anchor_pos_future_w[:, c][:, None, None], cmd.ref_anchor_quat_future_w[:, c][:, None, None],
                                          cmd.ref_root_pos_future_w[:, :, None], quat[:, :, None])
    cmd.ref_body_pos_future_local = local                                  # (N, T, 1, 3)
    cmd.dataset, cmd.motion_ids, cmd.t = dataset, torch.zeros(N, dtype=torch.long), torch.zeros(N, dtype=torch.long)
    cmd.root_body_idx_motion, cmd._tracking_joint_indices_motion_device = 0, torch.arange(J)
    return cmd


def _term(cls, cmd, **kw):
    term = object.__new__(cls)
    term._initialized, term.env, term.command_manager = True, cmd.env, cmd
    term._initialize_impl(**kw)
    return term


def test_late_buffers_equal_truth_for_constant_velocity(capsys):
    cmd = _command()
    cmd._late_refresh()
    k = STEPS.index(3)
    assert cmd._late_idx is not None                                       # 1、2、3 三步都在父类缓冲区里：不读动作库
    assert bool(cmd.late_mask.all())
    assert torch.allclose(cmd.late_ref_joint_pos, cmd.ref_joint_pos_future_[:, k], atol=2e-5)
    assert torch.allclose(cmd.late_ref_root_ori_b_matrix, cmd.ref_root_ori_future_b_matrix[:, k], atol=2e-5)
    assert torch.allclose(cmd.late_ref_root_pos_local, cmd.ref_body_pos_future_local[:, k, 0], atol=2e-5)
    assert "[late] 自检" in capsys.readouterr().out


def test_frames_come_from_the_dataset_when_not_in_the_parent_buffers():
    """前瞻 1 帧时需要 −1、0、1 三步，−1 不在 command.future_steps 里：另取动作库，结果仍等于真值。"""
    calls = []
    pos3, quat3, joint3 = _motion([-1, 0, 1], True)

    class FakeDataset:
        def get_slice(self, motion_ids, starts, steps):
            calls.append(steps.tolist())
            return types.SimpleNamespace(body_pos_w=pos3[:, :, None], body_quat_w=quat3[:, :, None], joint_pos=joint3)

    cmd = _command(late_step=1, dataset=FakeDataset())
    origins = cmd.env.scene.env_origins
    cmd._late_refresh()
    assert cmd._late_idx is None and calls == [[-1, 0, 1]]
    k = STEPS.index(1)
    assert torch.allclose(cmd.late_ref_joint_pos, cmd.ref_joint_pos_future_[:, k], atol=2e-5)
    assert torch.allclose(cmd.late_ref_root_ori_b_matrix, cmd.ref_root_ori_future_b_matrix[:, k], atol=2e-5)
    assert torch.allclose(cmd.late_ref_root_pos_local, cmd.ref_body_pos_future_local[:, k, 0], atol=2e-5)


@pytest.mark.parametrize("cls,parent,buf,kw", [
    (LT.late_ref_joint_pos_future, ref_joint_pos_future, lambda c: c.late_ref_joint_pos, {}),
    (LT.late_ref_root_ori_future_b, ref_root_ori_future_b, lambda c: c.late_ref_root_ori_b_matrix[:, :2, :].reshape(N, 6), {}),
    (LT.late_ref_body_pos_future_local, ref_body_pos_future_local, lambda c: c.late_ref_root_pos_local, {"body_names": "pelvis"}),
])
def test_only_the_furthest_step_of_late_envs_is_replaced(cls, parent, buf, kw):
    torch.manual_seed(0)
    cmd = _command(constant_velocity=False, prob=0.5)                       # 有加速度：外推帧和真值不同
    cmd._late_refresh()
    term = _term(cls, cmd, future_steps=STUDENT, noise_std=0.0, **kw)
    got = term.compute().reshape(N, len(STUDENT), -1)
    truth = parent.compute(term).reshape(N, len(STUDENT), -1)             # 父类的结果：全是真值
    m = cmd.late_mask
    assert 0 < int(m.sum()) < N
    assert torch.equal(got[:, :-1], truth[:, :-1])                          # 其余各步不变
    assert torch.equal(got[~m, -1], truth[~m, -1])                          # 没迟到的环境不变
    assert torch.allclose(got[m, -1], buf(cmd)[m])                          # 迟到的环境：最远一步是外推帧
    diff = (got[m, -1] - truth[m, -1]).abs().max()
    assert 1e-4 < float(diff) < 0.2                                         # 和真值确实不同，但差得不离谱
    assert got.reshape(N, -1).shape == parent.compute(term).shape           # 观测维度不变


def test_misconfiguration_is_rejected():
    cmd = _command()
    cmd._late_refresh()
    with pytest.raises(AssertionError):                                     # 观测项最远一步不是 late_step
        _term(LT.late_ref_joint_pos_future, cmd, future_steps=[-8, -4, -2, 0, 1, 2, 3, 4], noise_std=0.0)
    plain = _command()
    del plain.late_step
    with pytest.raises(AssertionError):                                     # command 不是 RobotTrackingLate
        _term(LT.late_ref_joint_pos_future, plain, future_steps=STUDENT, noise_std=0.0)


def test_noise_of_the_late_frame_follows_the_observation_terms():
    torch.manual_seed(0)
    cmd = _command()
    cmd._late_refresh()                                                     # 观测项还没初始化：外推帧不带噪声
    k = STEPS.index(3)
    assert cmd._late_noise == [0.0, 0.0, 0.0]
    assert torch.allclose(cmd.late_ref_joint_pos, cmd.ref_joint_pos_future_[:, k], atol=2e-5)
    _term(LT.late_ref_joint_pos_future, cmd, future_steps=STUDENT, noise_std=0.01)
    _term(LT.late_ref_body_pos_future_local, cmd, future_steps=STUDENT, noise_std=0.002, body_names="pelvis")
    _term(LT.late_ref_root_ori_future_b, cmd, future_steps=STUDENT, noise_std=0.02)
    assert cmd._late_noise == [0.01, 0.002, 0.02]                           # [关节, 位置, 朝向]，取自各观测项
    cmd._late_refresh()
    err = (cmd.late_ref_joint_pos - cmd.ref_joint_pos_future_[:, k]).abs()
    assert 0.002 < float(err.mean()) and float(err.max()) <= 0.01 * (1 + 2 * 0.012 / 0.008) + 1e-4
    fixed = _command(noise=(0.03, None, None))                              # 配置里指定了的，不被观测项覆盖
    _term(LT.late_ref_joint_pos_future, fixed, future_steps=STUDENT, noise_std=0.01)
    assert fixed._late_noise[0] == 0.03
