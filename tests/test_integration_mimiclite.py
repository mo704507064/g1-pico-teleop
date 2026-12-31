"""MimicLite 训练端接入代码的测试。这里没有 MimicLite 的运行环境，所以用假的 active_adaptation / mimic_lite 模块
代替（只提供接入代码用到的那几个函数和基类），检查取数、索引和坐标变换是否自洽。真实环境里的行为要在服务器上确认。"""
import importlib
import sys
import types

import numpy as np
import pytest
import torch

from qlead.features import DT, HIST
from qlead.motionlib import MotionLib
from qlead.torch_lead import quat_to_mat

from conftest import TOY


def _quat_mul(a, b):
    aw, ax, ay, az = a.unbind(-1); bw, bx, by, bz = b.unbind(-1)
    return torch.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                        aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], -1)


def _quat_conj(q):
    return q * q.new_tensor([1.0, -1.0, -1.0, -1.0])


def _quat_apply(q, v):
    return (quat_to_mat(q) @ v[..., None]).squeeze(-1)


def _quat_from_matrix(R):
    from scipy.spatial.transform import Rotation
    q = Rotation.from_matrix(R.reshape(-1, 3, 3).cpu().numpy()).as_quat()[:, [3, 0, 1, 2]]
    return torch.tensor(q, dtype=R.dtype).reshape(R.shape[:-2] + (4,))


def _yaw_quat(q):
    R = quat_to_mat(q)
    yaw = torch.atan2(R[..., 1, 0], R[..., 0, 0])
    z = torch.zeros_like(yaw)
    return torch.stack([torch.cos(yaw / 2), z, z, torch.sin(yaw / 2)], -1)


def _body_pose_in_anchor_frame(anchor_pos_w, anchor_quat_w, body_pos_w, body_quat_w):
    a = anchor_pos_w.clone(); a[..., 2] = 0.0
    yq = _yaw_quat(anchor_quat_w)
    inv = _quat_conj(yq).expand_as(body_quat_w)
    return _quat_apply(inv, body_pos_w - a), _quat_mul(inv, body_quat_w)


def _compute_root_diff_obs(robot_pos, robot_quat, ref_pos, ref_quat):
    inv = _quat_conj(robot_quat[:, None]).expand_as(ref_quat)
    return _quat_apply(inv, ref_pos - robot_pos[:, None]), quat_to_mat(_quat_mul(inv, ref_quat))


class _Registered:
    def __init_subclass__(cls, namespace=None, **kw):
        super().__init_subclass__(**kw)


class _FakeDataset:
    """接口同 MimicLite 的动作库：get_slice(motion_ids, starts, steps) → 带 body_pos_w / body_quat_w / joint_pos 的对象。
    关节顺序故意打乱，连杆只有 pelvis 和 torso_link。"""

    def __init__(self, lib, fk, perm):
        self.lib, self.fk, self.perm = lib, fk, perm
        self.joint_names = [fk.joint_names[i] for i in perm]
        self.body_names = ["torso_link", "pelvis"]

    def get_slice(self, motion_ids, starts, steps):
        idx = starts[:, None] + steps[None]
        q = np.stack([self.lib.motion(int(m))[np.clip(idx[i].numpy(), 0, self.lib.len[int(m)] - 1)] for i, m in enumerate(motion_ids)])
        q = torch.tensor(q, dtype=torch.float32)
        R = quat_to_mat(q[..., 3:7])
        B, S = q.shape[:2]
        P, Rb = self.fk(q[..., :3].reshape(-1, 3), R.reshape(-1, 3, 3), q[..., 7:].reshape(B * S, -1), return_rot=True)
        ti = self.fk.body_names.index("torso_link") - 1
        out = types.SimpleNamespace()
        out.body_pos_w = torch.stack([P[:, ti].view(B, S, 3), q[..., :3]], 2)
        out.body_quat_w = torch.stack([_quat_from_matrix(Rb[:, ti]).view(B, S, 4), q[..., 3:7]], 2)
        out.joint_pos = q[..., 7:][..., self.perm]
        return out


@pytest.fixture()
def glue(monkeypatch):
    """装上假的框架模块，再导入接入代码。"""
    class RobotTracking(_Registered):
        def __init__(self, *a, **k):
            pass

        def _refresh_future_buffers(self):                       # 父类：只算学生观测要对照的三个真值量
            m = self.dataset.get_slice(self.motion_ids, self.t, steps=self.future_steps)
            o = self.env.scene.env_origins
            self.ref_joint_pos_future_ = m.joint_pos[..., self._track_idx_motion]
            root_pos, root_quat = m.body_pos_w[:, :, 1] + o[:, None], m.body_quat_w[:, :, 1]
            _, self.ref_root_ori_future_b_matrix = _compute_root_diff_obs(self.robot_root_pos_w, self.robot_root_quat_w, root_pos, root_quat)
            c = self.future_steps.tolist().index(0)
            a_pos, a_quat = m.body_pos_w[:, c, 0] + o, m.body_quat_w[:, c, 0]
            self.ref_root_pos_future_local = _body_pose_in_anchor_frame(a_pos[:, None, None], a_quat[:, None, None],
                                                                        root_pos[:, :, None], root_quat[:, :, None])[0][:, :, 0]

    class DeferredObservation(_Registered):
        def __class_getitem__(cls, item):
            return cls

    mods = {
        "active_adaptation": types.ModuleType("active_adaptation"),
        "active_adaptation.utils": types.ModuleType("active_adaptation.utils"),
        "active_adaptation.utils.math": types.SimpleNamespace(quat_from_matrix=_quat_from_matrix, matrix_from_quat=quat_to_mat),
        "mimic_lite": types.ModuleType("mimic_lite"),
        "mimic_lite.tasks": types.ModuleType("mimic_lite.tasks"),
        "mimic_lite.tasks.command": types.SimpleNamespace(RobotTracking=RobotTracking),
        "mimic_lite.tasks.deferred": types.SimpleNamespace(DeferredObservation=DeferredObservation),
        "mimic_lite.tasks.observations": types.ModuleType("mimic_lite.tasks.observations"),
        "mimic_lite.tasks.observations.common": types.SimpleNamespace(
            add_spherical_noise=lambda x, s: x, perturb_quaternion=lambda q, s: q, random_noise=lambda x, s: x),
        "mimic_lite.tasks.transforms": types.SimpleNamespace(
            _body_pose_in_anchor_frame=_body_pose_in_anchor_frame, _compute_root_diff_obs=_compute_root_diff_obs),
    }
    for k, v in mods.items():
        monkeypatch.setitem(sys.modules, k, v)
    sys.modules.pop("integration.mimiclite.lead_tracking", None)
    return importlib.import_module("integration.mimiclite.lead_tracking")


def _make_command(glue, toy_ckpt, toy_data, lead_frames, noise, lead_steps=(-8, -4, -2, 0, 1)):
    from pico2g1.robot_fk import TorchFK, load_kinematic_model
    fk = TorchFK(load_kinematic_model(TOY))
    lib = MotionLib.from_any4hdmi(toy_data / "val")
    N = 6
    perm = [3, 0, 8, 1, 7, 2, 6, 4, 5]
    cmd = glue.RobotTrackingLead(lead_ckpt=toy_ckpt, lead_mjcf=TOY, lead_frames=lead_frames, lead_future_steps=lead_steps,
                                 lead_noise_joint=noise, lead_noise_pos=noise * 0.3, lead_noise_rot=noise)
    cmd.device, cmd.num_envs = torch.device("cpu"), N
    cmd.env = types.SimpleNamespace(step_dt=DT, scene=types.SimpleNamespace(env_origins=torch.arange(N * 3, dtype=torch.float32).view(N, 3) * 0.5))
    cmd.dataset = _FakeDataset(lib, fk, perm)
    cmd.root_body_name, cmd.anchor_body_name, cmd.root_body_idx_motion = "pelvis", "torso_link", 1
    cmd.tracking_joint_names = [fk.joint_names[i] for i in (8, 2, 5, 0)]
    cmd._track_idx_motion = torch.tensor([cmd.dataset.joint_names.index(n) for n in cmd.tracking_joint_names])
    cmd.future_steps = torch.tensor([-8, -4, -2, 0, 1, 2, 3, 4, 8, 12, 16])
    cmd.motion_ids = torch.tensor([0, 1, 2, 3, 0, 1])
    cmd.t = torch.tensor([3, 40, 100, 250, 400, 595])                 # 第一个在动作开头（历史不足），最后一个在结尾
    cmd.robot_root_pos_w = torch.randn(N, 3)
    cmd.robot_root_quat_w = torch.nn.functional.normalize(torch.randn(N, 4), dim=-1)
    return cmd, lib, fk


def test_zero_lead_reproduces_truth_buffers(glue, toy_ckpt, toy_data):
    """提前量 0、不加噪声时，三个 lead_* 缓冲区应与父类用真值算出来的完全一致（检验取数、关节顺序、坐标变换）。"""
    cmd, lib, fk = _make_command(glue, toy_ckpt, toy_data, lead_frames=0, noise=0.0)
    cmd._refresh_future_buffers()
    sel = torch.tensor([cmd.future_steps.tolist().index(s) for s in cmd.lead_future_steps.tolist()])
    assert cmd.lead_ref_joint_pos_future_.shape == (6, 5, 4)
    assert torch.allclose(cmd.lead_ref_joint_pos_future_, cmd.ref_joint_pos_future_[:, sel], atol=1e-5)
    assert torch.allclose(cmd.lead_ref_root_ori_future_b_matrix, cmd.ref_root_ori_future_b_matrix[:, sel], atol=1e-4)
    assert torch.allclose(cmd.lead_ref_root_pos_future_local, cmd.ref_root_pos_future_local[:, sel], atol=1e-4)


def test_lead_buffers_match_offline_library(glue, toy_ckpt, toy_data):
    """提前 1 帧、不加噪声时，训练环境里在线算出的预测帧 = 离线生成的预测版动作库里的同一帧。"""
    from qlead.make_library import lead_motion
    from qlead.runtime import LeadPredictor
    cmd, lib, fk = _make_command(glue, toy_ckpt, toy_data, lead_frames=1, noise=0.0)
    cmd._refresh_future_buffers()
    pred = LeadPredictor.load(toy_ckpt)
    track = [fk.joint_names.index(n) for n in cmd.tracking_joint_names]
    for e in range(6):
        mid, t = int(cmd.motion_ids[e]), int(cmd.t[e])
        off = lead_motion(pred, lib, mid, 0.02)
        for j, s in enumerate(cmd.lead_future_steps.tolist()):
            f = t + s
            if f - 1 < 0 or f > lib.len[mid] - 1:
                continue                                                # 开头和结尾两边的取数规则不同（见 README），不比
            assert np.abs(cmd.lead_ref_joint_pos_future_[e, j].numpy() - off[f, 7:][track]).max() < 2e-5, (e, s)


def test_self_check_and_observations(glue, toy_ckpt, toy_data, capsys):
    cmd, lib, fk = _make_command(glue, toy_ckpt, toy_data, lead_frames=1, noise=0.005)
    torch.manual_seed(0)
    cmd._refresh_future_buffers()
    assert "自检" in capsys.readouterr().out
    sel = torch.tensor([cmd.future_steps.tolist().index(s) for s in cmd.lead_future_steps.tolist()])
    d = (cmd.lead_ref_joint_pos_future_ - cmd.ref_joint_pos_future_[:, sel]).abs().mean().item()
    assert 1e-4 < d < 0.1                                               # 与真值不同，但接近
    for name, width in (("lead_ref_joint_pos_future", 4), ("lead_ref_root_ori_future_b", 6), ("lead_ref_root_pos_future_local", 3)):
        obs = getattr(glue, name)()
        obs.command_manager, obs.num_envs, obs.device = cmd, 6, torch.device("cpu")
        obs._initialize_impl(future_steps=[-2, 0, 1], noise_std=0.01, body_names="pelvis")
        out = obs.compute()
        assert out.shape == (6, 3 * width) and torch.isfinite(out).all()
    with pytest.raises(ValueError):
        obs._initialize_impl(future_steps=[2])                           # 不在 lead_future_steps 里的步要报错
