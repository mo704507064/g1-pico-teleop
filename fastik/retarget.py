"""把 FastIK 接到 GMR 上：目标的生成（坐标变换之后的缩放、偏移）仍然调用 GMR 自己的 update_targets，
只把“求解”这一步换成 FastIK。接口和 GMR 相同，可以直接替换发布脚本里的 self.retarget：

    from fastik.retarget import FastRetarget
    self.retarget = FastRetarget(self.retarget)

要求 gmr 对象有：model、tasks1、tasks2（mink 的 FrameTask：frame_name、cost、transform_target_to_world）、
configuration（q、update）、update_targets()、retarget()。
"""
import numpy as np

from .solver import FastIK


def _quat_to_mat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def task_frames(tasks):
    """mink FrameTask 列表 → [(连杆名, 位置权重, 朝向权重)]。"""
    return [(t.frame_name, float(t.cost[0]), float(t.cost[3])) for t in tasks]


def task_targets(tasks):
    """读出各任务当前的目标：位置 (n, 3) 和旋转矩阵 (n, 3, 3)。"""
    wx = np.stack([np.asarray(t.transform_target_to_world.wxyz_xyz, np.float64) for t in tasks])
    return wx[:, 4:7].copy(), np.stack([_quat_to_mat(w / np.linalg.norm(w)) for w in wx[:, :4]])


class FastRetarget:
    def __init__(self, gmr, max_iter=30, tol=1e-6, fallback=True, max_cost_ratio=None, max_jump=1.5):
        """fallback：FastIK 没收敛或结果可疑时，这一帧改用 GMR 自己的求解。
        max_jump：相邻两帧任一关节变化超过这个值（rad）视为可疑（真实动作在 11 ms 内不会变这么多）。"""
        object.__setattr__(self, "_gmr", gmr)
        self._ik2 = FastIK(gmr.model, task_frames(gmr.tasks2), max_iter=max_iter, tol=tol)
        self._ik1 = FastIK(gmr.model, task_frames(gmr.tasks1), max_iter=max_iter, tol=tol) if getattr(gmr, "use_ik_match_table1", True) else None
        self.fallback, self.max_jump = bool(fallback), float(max_jump)
        self._have_prev = False
        self.n_fast = self.n_fallback = self.n_bad_input = self.n_cold = 0
        self.last_info = None

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "_gmr"), name)

    def reset(self):
        """数据流中断后调用：下一帧按冷启动处理（先解第一阶段的目标，再解第二阶段）。"""
        self._have_prev = False

    def _q(self):
        return np.asarray(self._gmr.configuration.q, np.float64).copy()

    def retarget(self, human_data, offset_to_ground=False):
        g = self._gmr
        q_prev = self._q()
        g.update_targets(human_data, offset_to_ground)
        try:
            tp2, tR2 = task_targets(g.tasks2)
            q0 = q_prev
            if not self._have_prev and self._ik1 is not None:        # 冷启动：和 GMR 一样先对朝向和脚
                tp1, tR1 = task_targets(g.tasks1)
                q0, _ = self._ik1.solve(q0, tp1, tR1)
                self.n_cold += 1
            q, info = self._ik2.solve(q0, tp2, tR2)
        except ValueError:                                           # 目标里有 NaN/Inf：保持上一帧
            self.n_bad_input += 1
            return q_prev
        self.last_info = info
        jump = float(np.abs(q[7:] - q_prev[7:]).max()) if self._have_prev else 0.0
        if self.fallback and (not info.converged or jump > self.max_jump):
            self.n_fallback += 1
            g.configuration.update(q_prev)
            out = g.retarget(human_data, offset_to_ground)           # GMR 自己的求解（会再调一次 update_targets）
            self._have_prev = True
            return out
        g.configuration.update(q)
        self._have_prev = True
        self.n_fast += 1
        return q.copy()
