"""带关节限位的加权最小二乘逆运动学。

要解的问题（和 GMR 第二阶段的目标函数同一形式）：给定若干连杆的目标位置和朝向，求 q 使

    f(q) = 1/2 · Σ_i [ (cp_i · |p_i(q) − p_i*|)² + (cr_i · |log(R_i* R_i(q)ᵀ)|)² ]

最小，同时每个关节不超出限位。cp_i、cr_i 是位置和朝向的权重（与 mink 的 FrameTask 一样，权重乘在误差上，再平方）。

解法：高斯-牛顿法。每一步
  1. 用 MuJoCo 算各连杆的位姿和雅可比；
  2. 解 (JᵀJ + μI) dq = Jᵀe，μ 是自适应的阻尼（Levenberg-Marquardt：这一步没让目标函数下降就加大 μ 重试）；
  3. 关节限位用“有效集”处理：会越界的关节固定在边界上，其余关节重新求解。
迭代到步长小于 tol 为止。从上一帧的解出发时一般 3–6 步收敛。

和 GMR 的差别：GMR 用 mink 的 SE(3) 对数误差（位置误差和朝向误差有二阶耦合），这里位置和朝向分开算；
GMR 每帧最多迭代十来步且步长受阻尼限制，这里每帧迭代到收敛。两者的差距由 tools/verify_fast_retarget.py 实测。
"""
from dataclasses import dataclass

import mujoco
import numpy as np


@dataclass
class SolveInfo:
    iters: int            # 迭代步数
    converged: bool       # 是否在 max_iter 内收敛
    cost: float           # 最终的目标函数值 f(q)
    pos_err: float        # 有位置权重的连杆里，最大的位置误差（m）
    rot_err: float        # 有朝向权重的连杆里，最大的朝向误差（rad）
    n_at_limit: int       # 停在限位上的关节数


def _rotvec(R):
    """(n, 3, 3) 旋转矩阵 → 轴角向量 (n, 3)。接近 180° 时取矩阵对角元确定转轴。"""
    c = np.clip((np.trace(R, axis1=1, axis2=2) - 1.0) * 0.5, -1.0, 1.0)
    th = np.arccos(c)
    v = np.stack([R[:, 2, 1] - R[:, 1, 2], R[:, 0, 2] - R[:, 2, 0], R[:, 1, 0] - R[:, 0, 1]], 1)
    s = np.where(th < 1e-7, 0.5, th / (2.0 * np.sin(np.clip(th, 1e-7, None))))
    out = v * s[:, None]
    near_pi = th > np.pi - 1e-3
    if near_pi.any():
        for k in np.nonzero(near_pi)[0]:
            A = (R[k] + np.eye(3)) * 0.5                              # ≈ a aᵀ（a 是转轴）
            i = int(np.argmax(np.diag(A)))
            a = A[:, i] / np.sqrt(max(A[i, i], 1e-12))
            if np.dot(a, v[k]) < 0:
                a = -a
            out[k] = a * th[k]
    return out


class FastIK:
    def __init__(self, model, frames, max_iter=30, tol=1e-6, ftol=1e-9, ridge=1e-10):
        """frames：[(连杆名, 位置权重, 朝向权重), ...]。max_iter：每帧最多迭代几步。
        收敛条件：步长（rad 或 m）小于 tol，或目标函数的相对下降小于 ftol。"""
        self.model, self.data = model, mujoco.MjData(model)
        self.names = [f[0] for f in frames]
        self.bid = np.array([mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, n) for n in self.names])
        missing = [n for n, b in zip(self.names, self.bid) if b < 0]
        if missing:
            raise ValueError(f"model has no body named {missing}")
        self.cp = np.array([f[1] for f in frames], np.float64)
        self.cr = np.array([f[2] for f in frames], np.float64)
        self.max_iter, self.tol, self.ftol, self.ridge = int(max_iter), float(tol), float(ftol), float(ridge)
        nv = model.nv
        self.nv, self.n = nv, len(frames)
        # 每个自由度的上下界（qpos 的值）；没有限位的（浮动基座等）为 ±inf
        self.lo, self.hi = np.full(nv, -np.inf), np.full(nv, np.inf)
        self.qadr = np.full(nv, -1)
        for j in range(model.njnt):
            if int(model.jnt_type[j]) in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)):
                d = model.jnt_dofadr[j]
                self.qadr[d] = model.jnt_qposadr[j]
                if model.jnt_limited[j]:
                    self.lo[d], self.hi[d] = model.jnt_range[j]
        self._lim = np.nonzero(np.isfinite(self.lo) | np.isfinite(self.hi))[0]
        self._use_p = np.nonzero(self.cp > 0)[0]
        self._use_r = np.nonzero(self.cr > 0)[0]
        self._jp, self._jr = np.zeros((3, nv)), np.zeros((3, nv))
        self._w = np.concatenate([np.repeat(self.cp[self._use_p], 3), np.repeat(self.cr[self._use_r], 3)])

    # ---- 误差和雅可比
    def _kin(self, q):
        self.data.qpos[:] = q
        mujoco.mj_kinematics(self.model, self.data)

    def _error(self, tp, tR):
        """当前 data 下的加权误差向量，以及未加权的位置、朝向误差。"""
        ep = tp[self._use_p] - self.data.xpos[self.bid[self._use_p]]
        Rb = self.data.xmat[self.bid[self._use_r]].reshape(-1, 3, 3)
        er = _rotvec(tR[self._use_r] @ Rb.transpose(0, 2, 1))          # 世界系下 R* Rᵀ 的轴角
        return np.concatenate([ep.ravel(), er.ravel()]) * self._w, ep, er

    def _jac(self):
        mujoco.mj_comPos(self.model, self.data)
        J = np.zeros((len(self._w), self.nv))
        r = 0
        for k in self._use_p:
            mujoco.mj_jacBody(self.model, self.data, self._jp, None, self.bid[k])
            J[r:r + 3] = self._jp
            r += 3
        for k in self._use_r:
            mujoco.mj_jacBody(self.model, self.data, None, self._jr, self.bid[k])
            J[r:r + 3] = self._jr
            r += 3
        return J * self._w[:, None]

    def _bounded_step(self, H, g, q):
        """解 H dq = g，并保证 q + dq 不越限：越界的自由度固定在边界上，其余的重新解。"""
        nv = self.nv
        lo = np.full(nv, -np.inf); hi = np.full(nv, np.inf)
        qq = q[self.qadr[self._lim]]
        lo[self._lim], hi[self._lim] = self.lo[self._lim] - qq, self.hi[self._lim] - qq
        free = np.ones(nv, bool)
        dq = np.zeros(nv)
        for _ in range(6):
            f = np.nonzero(free)[0]
            rhs = g[f] - H[np.ix_(f, ~free)] @ dq[~free] if (~free).any() else g[f]
            dq[f] = np.linalg.solve(H[np.ix_(f, f)], rhs)
            bad = free & ((dq < lo - 1e-12) | (dq > hi + 1e-12))
            if not bad.any():
                break
            dq[bad] = np.clip(dq[bad], lo[bad], hi[bad])
            free &= ~bad
        return np.clip(dq, lo, hi), int((~free).sum())

    def cost(self, q, tp, tR):
        self._kin(q)
        e, _, _ = self._error(tp, tR)
        return 0.5 * float(e @ e)

    def solve(self, q0, target_pos, target_R, anchor=None, reg=0.0, relative=False):
        """q0：初值（一般是上一帧的解）；target_pos (n, 3)、target_R (n, 3, 3)：各连杆的目标，顺序同 frames。
        anchor、reg：可选。目标函数里加一项 ½·reg·|关节角 − anchor 的关节角|²，把关节拉向 anchor（一般是上一帧的解）。
        在目标定得很死的方向上它几乎不起作用；在几组关节角对应几乎同一个姿态的方向上，它让解留在上一帧附近，不乱跳。
        relative=True 时每个关节的权重取为 reg × 该关节自身在目标函数里的曲率（JᵀJ 的对角元）。
        测试过，效果很差（干净数据上平均误差 5 度以上：链式关节的对角元远大于实际需要运动方向上的曲率），保留只为记录，不要用。
        返回 (q, SolveInfo)。输入里有非有限值时抛 ValueError。"""
        sr = float(np.sqrt(reg)) if (anchor is not None and reg > 0) else 0.0
        aug = lambda e_, q_: e_
        tp, tR = np.asarray(target_pos, np.float64), np.asarray(target_R, np.float64)
        if not (np.isfinite(tp).all() and np.isfinite(tR).all() and np.isfinite(q0).all()):
            raise ValueError("non-finite input")
        m = self.model
        q = np.array(q0, np.float64)
        q[self.qadr[self._lim]] = np.clip(q[self.qadr[self._lim]], self.lo[self._lim], self.hi[self._lim])
        self._kin(q)
        e, ep, er = self._error(tp, tR)
        J_first = self._jac()
        if sr:
            hd = np.nonzero(self.qadr >= 0)[0]                      # 铰链/滑动自由度
            qa = self.qadr[hd]
            a_ref = np.asarray(anchor, np.float64)[qa]
            srj = np.sqrt(reg * (J_first[:, hd] ** 2).sum(0) + 1e-12) if relative else np.full(len(hd), sr)
            Ja = np.zeros((len(hd), self.nv)); Ja[np.arange(len(hd)), hd] = srj
            aug = lambda e_, q_: np.concatenate([e_, srj * (a_ref - q_[qa])])
        e = aug(e, q)
        f = 0.5 * float(e @ e)
        # Levenberg-Marquardt：阻尼 mu 按“实际下降量 / 预测下降量”调整（Nielsen 的更新规则）
        mu, nu, converged, n_lim, it = 0.0, 2.0, False, 0, 0
        eye = np.eye(self.nv)
        for it in range(1, self.max_iter + 1):
            J = J_first if it == 1 else self._jac()
            if sr:
                J = np.vstack([J, Ja])
            H0, g = J.T @ J, J.T @ e
            if it == 1:
                mu = 1e-6 * float(np.diag(H0).max())
            accepted = False
            for _ in range(12):
                dq, n_lim = self._bounded_step(H0 + (mu + self.ridge) * eye, g, q)
                qn = q.copy()
                mujoco.mj_integratePos(m, qn, dq, 1.0)
                self._kin(qn)
                en, epn, ern = self._error(tp, tR)
                en = aug(en, qn)
                fn = 0.5 * float(en @ en)
                pred = float(dq @ g - 0.5 * dq @ (H0 @ dq))             # 线性化模型预测的下降量
                rho = (f - fn) / pred if pred > 1e-300 else (1.0 if fn <= f else -1.0)
                if fn <= f and rho > 0.0:
                    accepted = True
                    mu *= max(1.0 / 3.0, 1.0 - (2.0 * rho - 1.0) ** 3)
                    nu = 2.0
                    break
                mu = max(mu, 1e-9 * float(np.diag(H0).max())) * nu      # 这一步没有让目标函数下降：加大阻尼重试
                nu *= 2.0
            if not accepted:
                self._kin(q)
                converged = True                                         # 任何方向都不再下降：已在（局部）最优
                break
            step, drop = float(np.abs(dq).max()), f - fn
            q, e, ep, er, f = qn, en, epn, ern, fn
            if step < self.tol or drop <= self.ftol * max(f, 1e-12):
                converged = True
                break
        info = SolveInfo(iters=it, converged=converged, cost=f,
                         pos_err=float(np.linalg.norm(ep, axis=1).max()) if len(ep) else 0.0,
                         rot_err=float(np.linalg.norm(er, axis=1).max()) if len(er) else 0.0, n_at_limit=n_lim)
        return q, info
