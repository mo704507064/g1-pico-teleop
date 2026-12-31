"""发布端的“预测前置”：包在重定向对象外面，每次求解后把机器人姿态换成提前 lead 秒的预测值。

用法（sim2real/teleop/pico_retarget_pub.py 的 LiveRetargetPublisher.__init__ 里，创建 self.retarget 之后）：

    from integration.sim2real.lead_retarget import LeadRetarget
    self.retarget = LeadRetarget(self.retarget, "runs/qlead/best.pt", lead_s=0.02)

可以和 pico2g1.runtime.NetRetarget 叠用（先 NetRetarget，再 LeadRetarget）。发布脚本其余部分不用改：
它照常从 self.retarget.configuration.data.qpos 读姿态。
"""
import numpy as np

from pico2g1.clock import sample_time_ns

from qlead.runtime import LeadPredictor


class LeadRetarget:
    def __init__(self, inner, ckpt, lead_s=0.02, device="cpu", max_joint_vel=30.0, max_root_vel=6.0, joint_range=None):
        """max_joint_vel（rad/s）、max_root_vel（m/s）：预测量相对当前观测的变化上限 = 速度上限 × lead_s，超出部分截掉。
        joint_range：(nj, 2) 关节限位，给了就把输出夹到限位内。"""
        object.__setattr__(self, "_inner", inner)
        self._pred = LeadPredictor.load(ckpt, device)
        self.lead_s = float(lead_s)
        self._max_dq, self._max_dp = max_joint_vel * self.lead_s, max_root_vel * self.lead_s
        self._range = None if joint_range is None else np.asarray(joint_range, np.float64)
        self.n_pred = self.n_pass = 0
        self.last_observed = None       # 最近一次的原始（未预测）qpos，调试和录数据用

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "_inner"), name)

    def reset(self):
        self._pred.reset()
        self.last_observed = None

    def _qpos(self):
        return np.asarray(self._inner.configuration.data.qpos, np.float64).copy()

    def _write(self, q):
        cfg = self._inner.configuration
        if hasattr(cfg, "update"):
            cfg.update(q)                     # mink 的 Configuration：写 qpos 并做运动学
        else:
            cfg.data.qpos[:] = q

    def retarget(self, human_data, *args, **kw):
        t = sample_time_ns() * 1e-9                       # 发布脚本设置的样本时刻；没设置时是系统时间
        if self.last_observed is not None:
            # 逐帧迭代的求解器（GMR）会从上一帧的姿态出发。上一帧我们写进去的是预测值，
            # 这里先恢复成它自己的解，避免预测值反过来影响下一次求解。
            self._write(self.last_observed)
        out = self._inner.retarget(human_data, *args, **kw)
        q_obs = self._qpos()
        self.last_observed = q_obs
        self._pred.push(t, q_obs)
        q = self._pred.predict(self.lead_s) if self.lead_s > 0 else None
        if q is None or not np.all(np.isfinite(q)):
            self.n_pass += 1
            return out
        q[7:] = q_obs[7:] + np.clip(q[7:] - q_obs[7:], -self._max_dq, self._max_dq)
        q[:3] = q_obs[:3] + np.clip(q[:3] - q_obs[:3], -self._max_dp, self._max_dp)
        if self._range is not None:
            q[7:] = np.clip(q[7:], self._range[:, 0], self._range[:, 1])
        self._write(q)
        self.n_pred += 1
        return q
