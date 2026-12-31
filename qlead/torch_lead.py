"""预测器的 torch 批量版本，给训练环境用（成千上万个环境同时预测）。
数值上与 runtime.LeadPredictor.predict_batch 一致（tests/test_torch_lead.py 做了对照）。"""
import torch
import torch.nn as nn

from pico2g1.model import Pico2G1
from pico2g1.robot_fk import TorchFK, load_kinematic_model, rot6d_to_mat

from .features import BASE_SPAN, DT, HIST


def quat_to_mat(q):
    """wxyz (..., 4) → (..., 3, 3)。"""
    q = q / q.norm(dim=-1, keepdim=True)
    w, x, y, z = q.unbind(-1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                        2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                        2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1).view(q.shape[:-1] + (3, 3))


def small_rot(v):
    """小转角向量 v (..., 3)（rad）→ 旋转矩阵。对 I + [v]× 做正交化，转角几度以内与指数映射的差别可以忽略。"""
    x, y, z = v.unbind(-1)
    o, one = torch.zeros_like(x), torch.ones_like(x)
    c0 = torch.stack([one, z, -y], -1)
    c1 = torch.stack([-z, one, x], -1)
    return rot6d_to_mat(torch.cat([c0, c1], -1))


class TorchLead(nn.Module):
    def __init__(self, ckpt, mjcf=None):
        super().__init__()
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        m = ck["meta"]
        assert m["hist"] == HIST, "检查点的历史长度与代码不一致"
        self.meta, self.nj = m, m["nj"]
        self.horizons = tuple(m["horizons"])
        self.model = Pico2G1(m["d_in"], m["d_out"], m["d"], m["layers"])
        self.model.load_state_dict(ck["model"])
        self.fk = TorchFK(load_kinematic_model(mjcf)) if mjcf else None
        if self.fk is not None:
            assert self.fk.nj == self.nj, f"MJCF 关节数 {self.fk.nj} 与检查点 {self.nj} 不一致"
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def forward(self, root_pos, root_R, joint, lead_s):
        """历史（从旧到新、间隔 20 ms、最后一帧是“当前观测”）：root_pos (B, HIST, 3)，root_R (B, HIST, 3, 3)，joint (B, HIST, nj)，
        关节按 MJCF 顺序。返回提前 lead_s 秒的 (root_pos (B, 3), root_R (B, 3, 3), joint (B, nj))。"""
        B = root_pos.shape[0]
        Rn, pn, qn = root_R[:, -1], root_pos[:, -1], joint[:, -1]
        yaw = torch.atan2(Rn[:, 1, 0], Rn[:, 0, 0])
        c, s = torch.cos(yaw), torch.sin(yaw)
        o, one = torch.zeros_like(c), torch.ones_like(c)
        RzT = torch.stack([c, s, o, -s, c, o, o, o, one], -1).view(B, 3, 3)
        p = root_pos.clone()
        p[..., :2] -= pn[:, None, :2]
        p = torch.einsum("bij,bkj->bki", RzT, p)
        R = torch.einsum("bij,bkjl->bkil", RzT, root_R)
        x = torch.cat([p, R[..., 0], R[..., 1], joint], -1).reshape(B, -1)
        y = self.model(x).view(B, len(self.horizons), -1)
        # 线性外推基线（与 features.encode_history 相同）：最近 40 ms 的平均速度 × 预测时长
        h = torch.tensor(self.horizons, device=x.device, dtype=x.dtype).view(1, -1, 1)
        k = float(self.meta.get("base", False)) / (BASE_SPAN * DT)
        base_p = (p[:, -1] - p[:, -1 - BASE_SPAN])[:, None] * k * h
        base_j = (joint[:, -1] - joint[:, -1 - BASE_SPAN])[:, None] * k * h
        # 各预测时长的结果（世界系），前面拼上“当前观测”，再按 lead_s 插值
        Rz = RzT.transpose(1, 2)
        ph = pn[:, None] + torch.einsum("bij,bkj->bki", Rz, y[..., :3] + base_p)
        Rh = Rn[:, None] @ rot6d_to_mat(y[..., 3:9])
        qh = qn[:, None] + y[..., 9:] + base_j
        ps, Rs, qs = torch.cat([pn[:, None], ph], 1), torch.cat([Rn[:, None], Rh], 1), torch.cat([qn[:, None], qh], 1)
        ts = [0.0, *self.horizons]
        lead_s = min(max(float(lead_s), 0.0), ts[-1])
        k = max(i for i in range(len(ts) - 1) if ts[i] <= lead_s + 1e-9)
        a = (lead_s - ts[k]) / (ts[k + 1] - ts[k])
        if a < 1e-6:
            return ps[:, k], Rs[:, k], qs[:, k]
        if a > 1 - 1e-6:
            return ps[:, k + 1], Rs[:, k + 1], qs[:, k + 1]
        R6 = (1 - a) * torch.cat([Rs[:, k, :, 0], Rs[:, k, :, 1]], -1) + a * torch.cat([Rs[:, k + 1, :, 0], Rs[:, k + 1, :, 1]], -1)
        return (1 - a) * ps[:, k] + a * ps[:, k + 1], rot6d_to_mat(R6), (1 - a) * qs[:, k] + a * qs[:, k + 1]

    @torch.no_grad()
    def body_pose(self, root_pos, root_R, joint, body_name):
        """正运动学：返回名为 body_name 的连杆的 (位置 (B, 3), 旋转矩阵 (B, 3, 3))。"""
        assert self.fk is not None, "需要 MJCF 才能做正运动学"
        i = self.fk.body_names.index(body_name) - 1
        P, R = self.fk(root_pos, root_R, joint, return_rot=True)
        return P[:, i], R[:, i]

    @staticmethod
    def add_noise(root_pos, root_R, joint, joint_std=0.005, pos_std=0.0015, rot_std=0.004):
        """给历史加观测噪声（逐帧独立的高斯噪声；rot_std 的单位是 rad）。"""
        return (root_pos + torch.randn_like(root_pos) * pos_std,
                root_R @ small_rot(torch.randn_like(root_pos) * rot_std),
                joint + torch.randn_like(joint) * joint_std)
