"""配对数据：(PICO 24 点, GMR 给出的 G1 qpos)。数据由 runtime.RecordingRetarget 录制，或 synth.py 合成（仅测试）。

目录下每个 npz：t_ns (T,)、human_pos (T, 24, 3)、human_quat (T, 24, 4) wxyz、qpos (T, 7 + nj)、names (24,)。
时间间隔超过 gap_s 视为两段，窗口不跨段。输入加 PICO 式噪声，目标用 GMR 的干净结果。
"""
import glob
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from .features import build_features_batch, encode_target_batch, name_index


@dataclass
class AugConfig:
    pos_white: tuple = (0.0, 0.003)      # 位置白噪声标准差范围（m），每个窗口取一个值
    pos_bias: float = 0.004              # 每个点一个固定偏置（窗口内不变，模拟慢漂移）
    rot_white_deg: tuple = (0.0, 1.0)    # 朝向白噪声（度）
    gap_s: float = 0.25
    max_stride: int = 3                  # 训练时随机隔 1~max_stride 个样本取一帧，让网络适应不同的调用频率


class PairData:
    def __init__(self, path, K=4, aug: AugConfig = AugConfig(), s=None):
        files = sorted(glob.glob(f"{path}/*.npz"))
        assert files, f"no npz under {path}"
        D = [np.load(f, allow_pickle=True) for f in files]
        self.names = [str(n) for n in D[0]["names"]]
        self.idx = name_index(self.names)
        self.t = np.concatenate([d["t_ns"].astype(np.float64) * 1e-9 for d in D])
        self.pos = np.concatenate([d["human_pos"] for d in D]).astype(np.float32)
        self.quat = np.concatenate([d["human_quat"] for d in D]).astype(np.float32)
        self.qpos = np.concatenate([d["qpos"] for d in D]).astype(np.float64)
        self.K, self.aug = K, aug
        brk = np.where((np.diff(self.t) > aug.gap_s) | (np.diff(self.t) <= 0))[0] + 1
        self.starts = np.concatenate([[0], brk])
        self.ends = np.concatenate([brk, [len(self.t)]])
        seg = np.zeros(len(self.t), int)
        seg[brk] = 1
        seg = np.cumsum(seg)
        pos_in_seg = np.arange(len(self.t)) - self.starts[seg]
        self.pos_in_seg = pos_in_seg
        self.valid = np.where(pos_in_seg >= K * aug.max_stride)[0]   # 最大步长下也要有 K + 1 个样本（窗口 A 和 B）
        self.s = self.fit_scale() if s is None else float(s)
        self.nj = self.qpos.shape[1] - 7

    def fit_scale(self):
        """人骨盆水平位移 → 机器人根水平位移的比例（每段各自去均值后做最小二乘）。"""
        num = den = 0.0
        for a, b in zip(self.starts, self.ends):
            h = self.pos[a:b, self.idx[0], :2].astype(np.float64)
            r = self.qpos[a:b, :2]
            h, r = h - h.mean(0), r - r.mean(0)
            num += (h * r).sum(); den += (h * h).sum()
        return float(num / den) if den > 1e-6 else 1.0

    def sample(self, B, rng, noise=True, stride=None):
        """返回 xA, yA, xB, yB：窗口 B 以样本 i 结尾，窗口 A 以前一个被取到的样本结尾（用于相邻帧一致性）。
        stride：隔几个样本取一帧；None 时每个窗口随机取 1~max_stride。"""
        i = rng.choice(self.valid, B)
        st = rng.integers(1, self.aug.max_stride + 1, B) if stride is None else np.full(B, int(stride))
        sl = i[:, None] + st[:, None] * np.arange(-self.K, 1)[None]          # (B, K + 1)
        t, pos, quat = self.t[sl], self.pos[sl].astype(np.float64), self.quat[sl].astype(np.float64)
        if noise:
            a = self.aug
            pos = pos + rng.normal(0, 1, pos.shape) * rng.uniform(*a.pos_white, (B, 1, 1, 1))
            pos = pos + rng.normal(0, a.pos_bias, (B, 1, pos.shape[2], 3))
            sd = np.radians(rng.uniform(*a.rot_white_deg, (B, 1, 1, 1)))
            dq = Rotation.from_rotvec((rng.normal(0, 1, quat.shape[:-1] + (3,)) * sd).reshape(-1, 3))
            q = (dq * Rotation.from_quat(quat.reshape(-1, 4)[:, [1, 2, 3, 0]])).as_quat()[:, [3, 0, 1, 2]]
            quat = q.reshape(quat.shape)
        out = []
        for lo, hi, j in ((0, self.K, i - st), (1, self.K + 1, i)):
            x, o, yaw = build_features_batch(t[:, lo:hi], pos[:, lo:hi], quat[:, lo:hi], self.idx)
            # 目标所用的朝向系来自带噪输入（和部署时一致）；骨盆位置也取带噪值
            out += [x, encode_target_batch(self.qpos[j], o, yaw, self.s)]
        return out
