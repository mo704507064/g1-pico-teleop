"""预测器的推理：批量（生成预测版动作库、评估）和在线（发布端）两种用法。"""
from collections import deque

import numpy as np
import torch

from pico2g1.model import Pico2G1

from .features import DT, HIST, HORIZONS, at_lead, decode, encode_history


class LeadPredictor:
    def __init__(self, model, meta, device="cpu"):
        self.model, self.meta, self.device = model.to(device).eval(), meta, device
        assert meta["hist"] == HIST and tuple(meta["horizons"]) == tuple(HORIZONS), "检查点的历史长度或预测时长与代码不一致"
        self.horizons = tuple(meta["horizons"])
        self.buf = deque(maxlen=256)

    @classmethod
    def load(cls, ckpt, device="cpu"):
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        m = ck["meta"]
        model = Pico2G1(m["d_in"], m["d_out"], m["d"], m["layers"])
        model.load_state_dict(ck["model"])
        return cls(model, m, device)

    @torch.no_grad()
    def predict_batch(self, q_hist, lead=None):
        """q_hist (B, HIST, D)：以当前帧为终点、间隔 20 ms 的观测历史。
        lead=None 返回各预测时长的 qpos (B, nh, D)；给 lead（秒）则返回该提前量处的 qpos (B, D)。"""
        q_hist = np.asarray(q_hist, np.float64)
        x, ctx = encode_history(q_hist, self.meta.get("base", False))
        y = self.model(torch.from_numpy(x).to(self.device)).cpu().numpy()
        q_h = decode(y, ctx)
        return q_h if lead is None else at_lead(q_hist[:, -1], q_h, lead, self.horizons)

    # ---- 在线
    def reset(self):
        self.buf.clear()

    def push(self, t_s, qpos):
        """t_s：样本时间（秒，只用差值）；qpos (7 + nj,)。时间倒退或中断超过 0.25 s 时清空历史。"""
        if self.buf and not (0 < t_s - self.buf[-1][0] < 0.25):
            self.buf.clear()
        self.buf.append((float(t_s), np.asarray(qpos, np.float64).copy()))
        while self.buf[-1][0] - self.buf[0][0] > HIST * DT + 0.1:
            self.buf.popleft()

    def history_grid(self):
        """把缓冲区里不等间隔的样本重采样成以最新样本为终点、间隔 20 ms 的 HIST 帧。早于最早样本的时刻取最早样本。"""
        ts = np.array([b[0] for b in self.buf]); qs = np.stack([b[1] for b in self.buf])
        g = ts[-1] - DT * np.arange(HIST - 1, -1, -1)
        i1 = np.clip(np.searchsorted(ts, g, side="left"), 1, len(ts) - 1) if len(ts) > 1 else np.zeros(HIST, int)
        i0 = np.maximum(i1 - 1, 0)
        den = np.maximum(ts[i1] - ts[i0], 1e-9)
        a = np.clip((g - ts[i0]) / den, 0.0, 1.0)[:, None]
        q0, q1 = qs[i0], qs[i1]
        out = (1 - a) * q0 + a * q1
        sgn = np.where((q0[:, 3:7] * q1[:, 3:7]).sum(-1, keepdims=True) < 0, -1.0, 1.0)
        qq = (1 - a) * q0[:, 3:7] + a * sgn * q1[:, 3:7]
        out[:, 3:7] = qq / np.linalg.norm(qq, axis=-1, keepdims=True)
        return out

    def predict(self, lead):
        """返回提前 lead 秒的 qpos。lead <= 0 或还没有样本时原样返回最新观测（None 表示没有样本）。"""
        if not self.buf:
            return None
        if lead <= 0:
            return self.buf[-1][1].copy()
        return self.predict_batch(self.history_grid()[None], lead)[0]
