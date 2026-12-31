"""MimicLite 训练端：让学生策略的参考观测来自“预测版参考流”，奖励、评论家和教师仍然读真值。

放置：把本文件拷到 mimic-lite 仓库的 mimic_lite/tasks/lead_tracking.py，并在 mimic_lite/tasks/__init__.py 里加一行
    from . import lead_tracking
再把 lead_ref.yaml 拷到 cfg/task/patches/，训练时加上 +task/patches=[...,lead_ref]。
需要本仓库（teleop-lead）在 PYTHONPATH 里（pip install -e .）。

做的事：每个环境步，从真值动作库取历史 → 加观测噪声 → 预测器给出各窗口时刻“提前 lead 得到的预测帧” →
写进 lead_* 缓冲区。三个 lead_* 观测项读这些缓冲区，形状和含义与原来的三个学生观测项相同。
父类的 ref_* 缓冲区（真值）不动，奖励、终止条件、特权观测照常使用。

注意：这个文件没有在 MimicLite 环境里运行过（这里没有 Isaac / mjlab）。其中的预测和坐标变换部分由
qlead.torch_lead.TorchLead 完成，那部分有测试；本文件只是取数和写缓冲区。第一次运行请先看 README 的“自检”一节。
"""
from typing import List

import torch

from active_adaptation.utils.math import quat_from_matrix, matrix_from_quat
from mimic_lite.tasks.command import RobotTracking
from mimic_lite.tasks.deferred import DeferredObservation as BaseObservation
from mimic_lite.tasks.observations.common import add_spherical_noise, perturb_quaternion, random_noise
from mimic_lite.tasks.transforms import _body_pose_in_anchor_frame, _compute_root_diff_obs

from qlead.features import DT, HIST
from qlead.torch_lead import TorchLead


class RobotTrackingLead(RobotTracking, namespace="mimic_lite"):
    def __init__(
        self,
        *args,
        lead_ckpt: str,
        lead_mjcf: str,
        lead_frames: int = 1,                                   # 提前量，单位是控制步（20 ms）
        lead_future_steps: List[int] = (-8, -4, -2, 0, 1, 2, 3, 4),
        lead_noise_joint: float = 0.005,                        # 送进预测器的历史上的观测噪声（rad）
        lead_noise_pos: float = 0.0015,                         # m
        lead_noise_rot: float = 0.004,                          # rad
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self._lead_ckpt, self._lead_mjcf = lead_ckpt, lead_mjcf
        self.lead_frames = int(lead_frames)
        self.lead_future_steps = torch.tensor(sorted(int(s) for s in lead_future_steps))
        assert 0 in self.lead_future_steps.tolist(), "lead_future_steps 必须包含 0"
        self._lead_noise = (lead_noise_joint, lead_noise_pos, lead_noise_rot)
        self._lead = None
        self._lead_checked = False

    def _lead_setup(self) -> None:
        assert abs(self.env.step_dt - DT) < 1e-6, f"预测器按 {DT}s 一帧训练，环境步长是 {self.env.step_dt}"
        lead = TorchLead(self._lead_ckpt, self._lead_mjcf).to(self.device)
        fk = lead.fk
        root_name = fk.body_names[fk.root]
        assert root_name == self.root_body_name, f"MJCF 浮动基座是 {root_name}，任务的 root_body_name 是 {self.root_body_name}"
        ds_joints = list(self.dataset.joint_names)
        self._lead_joint_idx_motion = torch.tensor([ds_joints.index(n) for n in fk.joint_names], device=self.device)
        self._lead_track_joint_idx = torch.tensor([fk.joint_names.index(n) for n in self.tracking_joint_names], device=self.device)
        steps = self.lead_future_steps.to(self.device)
        need = steps[:, None] - self.lead_frames + torch.arange(-(HIST - 1), 1, device=self.device)[None]   # (n, HIST)
        self._lead_hist_steps, inv = torch.unique(need, return_inverse=True)
        self._lead_hist_index = inv                                                                          # (n, HIST)
        self._lead_cur = self.lead_future_steps.tolist().index(0)
        self._lead = lead

    def _refresh_future_buffers(self):
        super()._refresh_future_buffers()
        if self._lead is None:
            self._lead_setup()
        N, n = self.num_envs, self.lead_future_steps.numel()
        motion = self.dataset.get_slice(self.motion_ids, self.t, steps=self._lead_hist_steps)
        root_pos = motion.body_pos_w[:, :, self.root_body_idx_motion].float()                  # (N, U, 3)
        root_R = matrix_from_quat(motion.body_quat_w[:, :, self.root_body_idx_motion].float())  # (N, U, 3, 3)
        joint = motion.joint_pos[:, :, self._lead_joint_idx_motion].float()                     # (N, U, nj)，MJCF 顺序
        root_pos, root_R, joint = TorchLead.add_noise(root_pos, root_R, joint, *self._lead_noise)
        idx = self._lead_hist_index                                                             # (n, HIST)
        p, R, q = self._lead(
            root_pos[:, idx].reshape(N * n, HIST, 3),
            root_R[:, idx].reshape(N * n, HIST, 3, 3),
            joint[:, idx].reshape(N * n, HIST, -1),
            self.lead_frames * DT,
        )
        p, R, q = p.view(N, n, 3), R.view(N, n, 3, 3), q.view(N, n, -1)
        root_pos_w = p + self.env.scene.env_origins[:, None, :]
        root_quat_w = quat_from_matrix(R)

        self.lead_ref_joint_pos_future_ = q[..., self._lead_track_joint_idx]
        _, self.lead_ref_root_ori_future_b_matrix = _compute_root_diff_obs(
            self.robot_root_pos_w, self.robot_root_quat_w, root_pos_w, root_quat_w
        )
        # 根位置观测以“当前帧的锚点连杆（水平位置 + 朝向）”为参考系，锚点位姿用预测帧做正运动学得到
        c = self._lead_cur
        a_pos, a_R = self._lead.body_pose(p[:, c], R[:, c], q[:, c], self.anchor_body_name)
        a_pos = a_pos + self.env.scene.env_origins
        local_pos, _ = _body_pose_in_anchor_frame(
            a_pos[:, None, None], quat_from_matrix(a_R)[:, None, None], root_pos_w[:, :, None], root_quat_w[:, :, None]
        )
        self.lead_ref_root_pos_future_local = local_pos[:, :, 0]                                # (N, n, 3)
        if not self._lead_checked:
            self._lead_checked = True
            self._lead_self_check()

    def _lead_self_check(self) -> None:
        """只在第一次调用时运行：确认预测版和真值不是逐帧相同（防止把真值漏给学生），并打印两者的差距。"""
        truth_steps = self.future_steps.tolist()
        common = [s for s in self.lead_future_steps.tolist() if s in truth_steps]
        if not common:
            print("[lead] lead_future_steps 与 future_steps 没有共同的步，跳过自检")
            return
        li = torch.tensor([self.lead_future_steps.tolist().index(s) for s in common], device=self.device)
        ti = torch.tensor([truth_steps.index(s) for s in common], device=self.device)
        diff = (self.lead_ref_joint_pos_future_[:, li] - self.ref_joint_pos_future_[:, ti]).abs()
        print(f"[lead] 自检：预测版与真值的关节角平均差 {diff.mean().item():.4f} rad，最大 {diff.max().item():.3f} rad "
              f"（提前量 {self.lead_frames * DT * 1000:.0f} ms，共同步 {common}）")
        if self.lead_frames > 0 or self._lead_noise[0] > 0:
            assert diff.mean().item() > 1e-6, "预测版与真值完全相同：学生读到的是真值，检查取数"
        assert diff.mean().item() < 0.2, "预测版与真值差距过大：检查关节顺序、MJCF 和检查点是否匹配"


TrackLeadObservation = BaseObservation[RobotTrackingLead]


class _lead_future_step_observation(TrackLeadObservation):
    def _initialize_impl(self, future_steps: List[int] | int | None = None, noise_std: float = 0.0, **_unused):
        available = [int(s) for s in self.command_manager.lead_future_steps.tolist()]
        if future_steps is None:
            future_steps = available
        elif isinstance(future_steps, int):
            future_steps = [future_steps]
        for s in future_steps:
            if int(s) not in available:
                raise ValueError(f"future step {s} not in command.lead_future_steps={available}")
        self.future_step_indices = torch.as_tensor([available.index(int(s)) for s in future_steps], dtype=torch.long, device=self.device)
        self.noise_std = noise_std

    def _select(self, x: torch.Tensor) -> torch.Tensor:
        return torch.index_select(x, 1, self.future_step_indices)


class lead_ref_joint_pos_future(_lead_future_step_observation, namespace="mimic_lite"):
    def compute(self):
        x = self._select(self.command_manager.lead_ref_joint_pos_future_).reshape(self.num_envs, -1)
        return random_noise(x, self.noise_std) if self.noise_std > 0.0 else x


class lead_ref_root_ori_future_b(_lead_future_step_observation, namespace="mimic_lite"):
    def compute(self):
        m = self._select(self.command_manager.lead_ref_root_ori_future_b_matrix)
        if self.noise_std > 0.0:
            m = matrix_from_quat(perturb_quaternion(quat_from_matrix(m), self.noise_std))
        return m[:, :, :2, :].reshape(self.num_envs, -1)


class lead_ref_root_pos_future_local(_lead_future_step_observation, namespace="mimic_lite"):
    def compute(self):
        x = self._select(self.command_manager.lead_ref_root_pos_future_local)
        if self.noise_std > 0.0:
            x = add_spherical_noise(x, self.noise_std)
        return x.reshape(self.num_envs, -1)
