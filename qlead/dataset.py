"""训练样本：从动作库任意时刻取“历史 + 未来”，历史加观测噪声，未来用干净真值。
每个样本包含相隔 20 ms 的两个窗口 A、B，用于“相邻两次预测一致”的损失。"""
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from .features import DT, HIST, HORIZONS, encode_history, encode_targets, local_pose
from .motionlib import MotionLib


@dataclass
class AugConfig:
    joint_white: tuple = (0.0, 0.01)        # 关节角观测噪声标准差范围（rad），每个窗口取一个值
    root_pos_white: tuple = (0.0, 0.003)    # 根位置噪声（m）
    root_rot_white_deg: tuple = (0.0, 0.5)  # 根朝向噪声（度）
    speed_beta: float = 1.0                 # 按关节速度加权采样：权重 = 1 + beta·min(v / speed_v0, 3)
    speed_v0: float = 3.0                   # rad/s


def add_noise(q, rng, a: AugConfig):
    """q (B, K, D) → 带噪副本。每个窗口的噪声强度不同，窗口内逐帧独立。"""
    B, K, D = q.shape
    q = q.copy()
    q[..., 7:] += rng.normal(0, 1, (B, K, D - 7)) * rng.uniform(*a.joint_white, (B, 1, 1))
    q[..., :3] += rng.normal(0, 1, (B, K, 3)) * rng.uniform(*a.root_pos_white, (B, 1, 1))
    sd = np.radians(rng.uniform(*a.root_rot_white_deg, (B, 1, 1)))
    dq = Rotation.from_rotvec((rng.normal(0, 1, (B, K, 3)) * sd).reshape(-1, 3))
    r = (Rotation.from_quat(q[..., 3:7].reshape(-1, 4)[:, [1, 2, 3, 0]]) * dq).as_quat()[:, [3, 0, 1, 2]]
    q[..., 3:7] = r.reshape(B, K, 4)
    return q


class LeadData:
    def __init__(self, lib: MotionLib, aug: AugConfig = AugConfig(), base=True):
        self.lib, self.aug, self.base = lib, aug, base
        w = []
        for i in range(len(lib.len)):
            m = lib.motion(i)
            v = np.abs(np.diff(m[:, 7:], axis=0)).max(1) / lib.dt
            v = np.concatenate([v[:1], v])
            w.append(1.0 + aug.speed_beta * np.minimum(v / aug.speed_v0, 3.0))
        self.w = np.concatenate(w)
        self.w /= self.w.sum()
        self.frame_motion = np.repeat(np.arange(len(lib.len)), lib.len)
        self.frame_local = np.arange(len(self.w)) - lib.start[self.frame_motion]

    def sample(self, B, rng, noise=True):
        lib = self.lib
        f = rng.choice(len(self.w), B, p=self.w)
        mid = self.frame_motion[f]
        t = (self.frame_local[f] + rng.uniform(-0.5, 0.5, B)) * lib.dt
        t = np.clip(t, 0.0, np.maximum(lib.duration()[mid] - HORIZONS[-1], 0.0))
        hist_t = t[:, None] - DT * np.arange(HIST, -1, -1)[None]                 # (B, HIST + 1)：窗口 A 用前 HIST 帧，B 用后 HIST 帧
        fut_t = t[:, None] + np.array([0.0, *HORIZONS])[None]                      # t, t+20, …, t+80
        clean = lib.at(mid, hist_t)
        obs = add_noise(clean, rng, self.aug) if noise else clean
        fut = lib.at(mid, fut_t)
        out = {}
        nh = len(HORIZONS)
        for name, hs, fs, now in (("A", slice(0, HIST), slice(0, nh), HIST - 1), ("B", slice(1, HIST + 1), slice(1, nh + 1), HIST)):
            x, ctx = encode_history(obs[:, hs], self.base)
            out[name] = dict(x=x, y=encode_targets(fut[:, fs], ctx),
                             now_obs=local_pose(obs[:, now][:, None], ctx)[:, 0],
                             now_true=local_pose(clean[:, now][:, None], ctx)[:, 0],
                             fut_true=local_pose(fut[:, fs], ctx),
                             base_p=ctx["base_p"].astype(np.float32), base_j=ctx["base_j"].astype(np.float32))
        return out
