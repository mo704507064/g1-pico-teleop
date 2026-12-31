"""部署和录制。

三个类：
  Pico2G1Runner      纯推理：push 一个样本，得到 qpos。
  RecordingRetarget  包在 GMR 对象外面：retarget() 照常调用 GMR，同时把 (输入 24 点, 输出 qpos) 录成训练数据。
  NetRetarget        包在 GMR 对象外面：retarget() 改用网络，结果写回 gmr.configuration.data.qpos，发布脚本其余部分不用改。

在 MimicLite 部署仓库的 sim2real/teleop/pico_retarget_pub.py 里，只需要在创建 GMR 之后包一层：
    self.retarget = GMR(src_human="xrobot", tgt_robot=target_robot, ...)
    self.retarget = RecordingRetarget(self.retarget, "pairs/session01")          # 录数据
    # 或
    self.retarget = NetRetarget(self.retarget, "runs/p2g/best.pt")               # 用网络
两者都保留 GMR 对象本身，发布脚本用到的其他属性（robot_root_name、ik_match_table1、configuration、
scaled_human_data、update_targets）照旧可用。
"""
import atexit
import os
import time
from collections import deque

import numpy as np
import torch

from .clock import sample_time_ns
from .record import InputRecorder, RecordingRetarget, _Wrap, dict_to_arrays  # noqa: F401（从这里导入的旧代码照常可用）
from .features import build_features, decode_output
from .model import Pico2G1


class Pico2G1Runner:
    def __init__(self, model, meta, device="cpu"):
        self.model, self.meta, self.device = model.to(device).eval(), meta, device
        self.K, self.s, self.idx, self.names = meta["K"], meta["s"], tuple(meta["idx"]), meta["names"]
        self.rng = None if meta.get("joint_range") is None else np.asarray(meta["joint_range"])
        self.buf = deque(maxlen=self.K)

    @classmethod
    def load(cls, ckpt, device="cpu"):
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        m = ck["meta"]
        model = Pico2G1(m["d_in"], m["d_out"], m["d"], m["layers"])
        model.load_state_dict(ck["model"])
        return cls(model, m, device)

    def reset(self):
        self.buf.clear()

    def push(self, t_s, pos, quat):
        """t_s：样本时间（秒，任意零点，只用差值）；pos (24, 3)；quat (24, 4) wxyz。时间倒退或间隔过大时清空历史。"""
        if self.buf and not (0 < t_s - self.buf[-1][0] < 0.25):
            self.buf.clear()
        self.buf.append((float(t_s), np.asarray(pos, np.float64), np.asarray(quat, np.float64)))

    @torch.no_grad()
    def infer(self):
        """历史不足 K 个样本时返回 None。否则返回 qpos (7 + nj,)：根位置、根四元数 wxyz、关节角。"""
        if len(self.buf) < self.K:
            return None
        x, frame = build_features([b[0] for b in self.buf], np.stack([b[1] for b in self.buf]),
                                  np.stack([b[2] for b in self.buf]), self.idx)
        y = self.model(torch.from_numpy(x)[None].to(self.device))[0].cpu().numpy().astype(np.float64)
        q = decode_output(y, frame, self.s)
        if self.rng is not None:
            q[7:] = np.clip(q[7:], self.rng[:, 0], self.rng[:, 1])
        return q


class NetRetarget(_Wrap):
    def __init__(self, gmr, ckpt, device="cpu", fallback=True):
        """fallback：历史不足或输出异常时退回 GMR 求解（只在开头几帧和异常时发生）。"""
        super().__init__(gmr)
        self._runner = Pico2G1Runner.load(ckpt, device)
        self._fallback = fallback
        self.n_net = self.n_fallback = 0

    def retarget(self, human_data, *args, **kw):
        pos, quat = dict_to_arrays(human_data, self._runner.names)
        self._runner.push(sample_time_ns() * 1e-9, pos, quat)
        q = self._runner.infer()
        if q is None or not np.all(np.isfinite(q)):
            self.n_fallback += 1
            return self._gmr.retarget(human_data, *args, **kw) if self._fallback else None
        # 让 GMR 更新它的 scaled_human_data（发布脚本要读），但不求解
        try:
            self._gmr.update_targets(human_data, *args, **kw)
        except Exception:
            pass
        cfg = self._gmr.configuration
        if hasattr(cfg, "update"):
            cfg.update(q)                                             # mink 的 Configuration：写 qpos 并做运动学
        else:
            cfg.data.qpos[:] = q
        self.n_net += 1
        return q
