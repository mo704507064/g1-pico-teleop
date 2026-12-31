"""MimicLite 训练端：让学生看到的最远一帧参考，和上真机时一样——有时是“迟到后短外推”出来的，而不是真值。

教师、奖励、评价网络、终止条件、以及“未来预测头”的监督目标，全部仍然读真值；只有学生的三个参考观测项受影响。
这样训练时：外推出来的输入 → 学生；真值 → 监督（教师的潜变量、预测头的目标）。

安装（不用拷本文件）：在 mimic-lite 的 mimic_lite/tasks/__init__.py 末尾加一行
    from integration.mimiclite import late_tracking  # noqa: E402,F401
再把 student_f3_late.yaml 拷到 cfg/task/patches/，训练时用它代替 student_f3（见 stages/v1_1_f3_future.yaml）。
需要本仓库（teleop-lead）装在训练环境里（在本仓库目录下 pip install -e .）。

每个环境步：对每个环境随机决定这一拍最远一帧是否迟到（概率 late_prob）、迟到多久（0 到 late_max_s）；
迟到的环境里，学生窗口最远的那一步（late_step）换成按部署端公式外推出来的值（integration/mimiclite/late_ref.py，
和 integration/sim2real/late_extrap.py 是同一条公式，有测试核对两者一致）。其余各步和没迟到的环境不变。

注意：这个文件没有在完整的 MimicLite 训练里跑过（这里没有 GPU 和仿真环境）。本仓库的测试用 MimicLite 自己的类
在假的数据上核对了取数、坐标变换和三个观测项的替换逻辑（tests/test_mimiclite_late_tracking.py），
但数据集取帧、和训练主循环的配合没有验证。第一次运行会打印一行 [late] 自检结果，请先看那一行。
"""
from typing import Sequence

import torch

from active_adaptation.utils.math import matrix_from_quat, quat_conjugate, quat_mul
from mimic_lite.tasks.command import RobotTracking
from mimic_lite.tasks.observations.track import ref_body_pos_future_local, ref_joint_pos_future, ref_root_ori_future_b
from mimic_lite.tasks.transforms import _body_pose_in_anchor_frame

from integration.mimiclite.late_ref import late_frame, sample_lateness


class RobotTrackingLate(RobotTracking, namespace="mimic_lite"):
    def __init__(
        self,
        *args,
        late_step: int = 3,                                   # 学生窗口里最远的一步（前瞻 60 ms 时是 3）
        late_prob: float = 0.3,                               # 每一拍最远一帧迟到的概率
        late_max_s: float = 0.012,                            # 最多外推多久；和部署端 --motion-late-extrap-s 相同
        late_base_s: Sequence[float] = (0.008, 0.014),        # 最新两帧的间隔范围（PICO 约 90 Hz）
        late_noise_joint: float | None = None,                # 两帧上的观测噪声；不给就用学生三个观测项各自的 noise_std
        late_noise_pos: float | None = None,                  # （各阶段的 noise_std 可能不同，所以默认跟着观测项走）
        late_noise_rot: float | None = None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.late_step = int(late_step)
        self.late_prob, self.late_max_s = float(late_prob), float(late_max_s)
        self.late_base_s = (float(late_base_s[0]), float(late_base_s[1]))
        self._late_noise_cfg = (late_noise_joint, late_noise_pos, late_noise_rot)
        self._late_noise = [0.0 if v is None else float(v) for v in self._late_noise_cfg]      # [关节, 位置, 朝向]
        self._late_ready = False
        self._late_checked = False

    def _late_setup(self) -> None:
        dt = float(self.env.step_dt)
        assert self.late_max_s + self.late_base_s[1] <= 2 * dt + 1e-9, "late_max_s + late_base_s 上限不能超过两个控制步"
        need = [self.late_step - 2, self.late_step - 1, self.late_step]
        have = [int(s) for s in self.future_steps.tolist()]
        assert self.late_step in have, f"late_step={self.late_step} 不在 command.future_steps={have} 里"
        if all(s in have for s in need):                       # 三帧都已经在父类的缓冲区里：直接取，不再读动作库
            self._late_idx = torch.tensor([have.index(s) for s in need], device=self.device)
            self._late_steps = None
        else:
            self._late_idx = None
            self._late_steps = torch.tensor(need, device=self.device)
        self._late_truth_idx = have.index(self.late_step)
        self._late_ready = True

    def _refresh_future_buffers(self):
        super()._refresh_future_buffers()
        self._late_refresh()

    def _late_refresh(self) -> None:
        if not self._late_ready:
            self._late_setup()
        if self._late_idx is not None:
            pos = self.ref_root_pos_future_w[:, self._late_idx]                   # (N, 3, 3)，已含环境原点
            quat = self.ref_root_quat_future_w[:, self._late_idx]                 # (N, 3, 4)
            joint = self.ref_joint_pos_future_[:, self._late_idx]                 # (N, 3, J)
        else:
            motion = self.dataset.get_slice(self.motion_ids, self.t, steps=self._late_steps)
            pos = motion.body_pos_w[:, :, self.root_body_idx_motion] + self.env.scene.env_origins[:, None, :]
            quat = motion.body_quat_w[:, :, self.root_body_idx_motion]
            joint = motion.joint_pos[..., self._tracking_joint_indices_motion_device]
        mask, over, base = sample_lateness(self.num_envs, self.late_prob, self.late_max_s, self.late_base_s, device=self.device)
        p, q, j = late_frame(pos.float(), quat.float(), joint.float(), over, base, float(self.env.step_dt), noise=tuple(self._late_noise))

        self.late_mask = mask                                                      # (N,)
        self.late_ref_joint_pos = j                                                # (N, J)
        # 根朝向：参考的根相对机器人的根（和父类 _compute_root_diff_obs 的朝向部分相同）
        self.late_ref_root_ori_b_matrix = matrix_from_quat(quat_mul(quat_conjugate(self.robot_root_quat_w), q))   # (N, 3, 3)
        # 根位置：在“参考当前帧的锚点（水平位置 + 偏航）”坐标系下（和父类 _compute_motion_local_obs 的位置部分相同）
        c = self.obs_current_step_index
        local, _ = _body_pose_in_anchor_frame(
            self.ref_anchor_pos_future_w[:, c][:, None, None], self.ref_anchor_quat_future_w[:, c][:, None, None],
            p[:, None, None], q[:, None, None],
        )
        self.late_ref_root_pos_local = local[:, 0, 0]                              # (N, 3)
        if not self._late_checked:
            self._late_checked = True
            self._late_self_check()

    def _late_self_check(self) -> None:
        """只在第一次调用时运行：打印外推帧和真值的差距，差得离谱就报错。"""
        diff = (self.late_ref_joint_pos - self.ref_joint_pos_future_[:, self._late_truth_idx]).abs()
        print(f"[late] 自检：最远一步（+{self.late_step}）外推帧与真值的关节角平均差 {diff.mean().item():.4f} rad，最大 {diff.max().item():.3f} rad；"
              f"迟到概率 {self.late_prob:.2f}，本拍迟到 {int(self.late_mask.sum())}/{self.num_envs} 个环境，"
              f"最多外推 {self.late_max_s * 1000:.0f} ms，{'复用父类缓冲区' if self._late_idx is not None else '另取动作库'}")
        assert torch.isfinite(self.late_ref_joint_pos).all(), "外推帧里有非有限值"
        assert diff.mean().item() < 0.2, "外推帧与真值差距过大：检查 late_step、关节顺序和控制步长"


def _late_column(term, noise_slot: int) -> int:
    """这个观测项的各参考步里，late_step 排在第几个；它必须是该观测项最远的一步。
    同时把这个观测项的 noise_std 告诉 command（配置里没有另外指定时），外推用的两帧就带同样大小的噪声。"""
    cmd = term.command_manager
    assert hasattr(cmd, "late_step"), "late_* 观测项需要 command._target_ 是 mimic_lite.RobotTrackingLate"
    if cmd._late_noise_cfg[noise_slot] is None:
        cmd._late_noise[noise_slot] = float(term.noise_std)
    steps = [int(cmd.future_steps[i]) for i in term.future_step_indices.tolist()]
    assert cmd.late_step in steps and cmd.late_step == max(steps), f"late_step={cmd.late_step} 必须是观测项最远的一步，观测项的步是 {steps}"
    return steps.index(cmd.late_step)


def _replace(x: torch.Tensor, col: int, mask: torch.Tensor, late: torch.Tensor) -> torch.Tensor:
    """x: (N, T, D)。迟到的环境里，把第 col 步换成 late (N, D)。"""
    x = x.clone()
    x[:, col] = torch.where(mask[:, None], late.to(x.dtype), x[:, col])
    return x


class late_ref_joint_pos_future(ref_joint_pos_future, namespace="mimic_lite"):
    def _initialize_impl(self, **kwargs):
        super()._initialize_impl(**kwargs)
        self._late_col = _late_column(self, 0)

    def compute(self):
        cmd = self.command_manager
        x = super().compute().reshape(self.num_envs, self.future_step_indices.numel(), -1)
        return _replace(x, self._late_col, cmd.late_mask, cmd.late_ref_joint_pos).reshape(self.num_envs, -1)


class late_ref_root_ori_future_b(ref_root_ori_future_b, namespace="mimic_lite"):
    def _initialize_impl(self, **kwargs):
        super()._initialize_impl(**kwargs)
        self._late_col = _late_column(self, 2)

    def compute(self):
        cmd = self.command_manager
        x = super().compute().reshape(self.num_envs, self.future_step_indices.numel(), 6)
        late = cmd.late_ref_root_ori_b_matrix[:, :2, :].reshape(self.num_envs, 6)
        return _replace(x, self._late_col, cmd.late_mask, late).reshape(self.num_envs, -1)


class late_ref_body_pos_future_local(ref_body_pos_future_local, namespace="mimic_lite"):
    """只用于根（root）一个连杆：v1.1 的 ref_root_pos_future_local 就是这样配置的。"""

    def _initialize_impl(self, **kwargs):
        super()._initialize_impl(**kwargs)
        assert self.body_indices_tracking.numel() == 1, "late_ref_body_pos_future_local 只支持 body_names 是根连杆一个"
        cmd = self.command_manager
        name = list(cmd.obs_body_names)[int(self.body_indices_tracking[0])]
        assert name == cmd.root_body_name, f"late_ref_body_pos_future_local 的连杆必须是根（{cmd.root_body_name}），现在是 {name}"
        self._late_col = _late_column(self, 1)

    def compute(self):
        cmd = self.command_manager
        x = super().compute().reshape(self.num_envs, self.future_step_indices.numel(), 3)
        return _replace(x, self._late_col, cmd.late_mask, cmd.late_ref_root_pos_local).reshape(self.num_envs, -1)
