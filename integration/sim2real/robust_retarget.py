"""套在 GMR 外面的一层：减少在线重定向输出里的突变，同时不增加计算量。GMR 的代码和求解方法不动。

做三件事：
  1. 输入闸门：每个人体点的目标在进求解器之前先过一遍物理上是否可能的检查（速度、相对匀速外推的偏差、角速度）。
     不可能的单帧跳变不放行，先按原速度滑行最多 hold_frames 帧；跳变如果持续存在（比如重新定位），再以限定速度过渡过去。
     一半以上的点同时跳变时（比如丢帧后恢复）不等待，直接以限定速度过渡。
     正常数据原样通过，不加滤波，不引入延迟。gate="monitor" 时只统计不干预，用来在真实数据上先看误报。
  2. 求解：目标函数仍然是 GMR 的（同样的连杆、同样的权重、同样的关节限位）。两种求解方式：
     solver="gmr"：GMR 自己的 mink 求解器，但第一阶段（table1）只在第一帧和 reset 之后做，每帧的追加迭代次数设上限 extra_iters；
     solver="stock"：和原版 GMR 的求解完全一样（每帧两个阶段都做，迭代上限也相同），只多了输入闸门和输出限速；耗时和原版相同。
       真实人体数据上机器人够不到所有目标，这时省掉第一阶段会让解偏离原版（实测腿部关节均方根差 2.3°，见 docs/real_pico_check.md）；
       想让在线参考和“原版 GMR 离线重定向出来的训练数据”保持一致时用这个。
     solver="fast"：连续运行的帧改用 fastik（带限位的 Levenberg-Marquardt，每步是完整的一步而不是 GMR 的阻尼小步），
       第一帧、长时间停顿之后、以及 fastik 给出非有限结果时，仍然用 GMR 自己的求解器。
       anchor_reg > 0 时用上前面几帧的结果：求解最新一帧时把关节往“上一帧的解”拉（权重 anchor_reg，建议 3）。
       目标定得很死的方向几乎不受影响；几组关节角对应几乎同一个姿态的方向上，解会留在上一帧附近，不随噪声乱跳。
       anchor_vel > 0 时改为往“按最近 anchor_frames 帧的平均变化量外推出来的位置”拉：干净数据上滞后更小，
       但噪声大时偶尔会被外推带偏（测试里尾部误差更大），所以默认不用。每帧仍然只解最新的一帧。
  3. 输出限速：关节每帧的变化不超过 joint_vel_limit × 间隔，机器人本来也做不到更快的动作。
     joint_vel_limit 可以是一个数，也可以每个关节一个数（g1_motor_limits.py 按宇树公布的电机数据给出 G1 的值）。

目标准备（缩放、偏移）改成了整批的 numpy 运算，结果和 gmr.update_targets 相同（见 tests/test_robust_retarget.py）。
"""
import numpy as np


def qmul(a, b):
    aw, ax, ay, az = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bw, bx, by, bz = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], -1)


def qrot(q, v):
    w, u = q[..., :1], q[..., 1:]
    t = 2.0 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def qmat(q):
    """单位四元数 (N, 4, wxyz) → 旋转矩阵 (N, 3, 3)。"""
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
                     np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
                     np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], 1)


def qangle(a, b):
    """两组单位四元数之间的夹角（弧度）。"""
    return 2.0 * np.arccos(np.clip(np.abs(np.sum(a * b, -1)), 0.0, 1.0))


def qslerp(a, b, f):
    """从 a 到 b 走 f（0..1，逐行）。b 已与 a 同号。"""
    d = np.clip(np.sum(a * b, -1), -1.0, 1.0)
    th = np.arccos(d)
    s = np.sin(th)
    small = s < 1e-6
    s = np.where(small, 1.0, s)
    wa = np.where(small, 1.0 - f, np.sin((1.0 - f) * th) / s)
    wb = np.where(small, f, np.sin(f * th) / s)
    out = wa[:, None] * a + wb[:, None] * b
    return out / np.linalg.norm(out, axis=-1, keepdims=True)


class RobustRetarget:
    def __init__(self, gmr, rate_hz=90.0, gate="enforce", v_max=20.0, root_v_max=8.0, a_max=1500.0, w_max=50.0, hold_frames=2,
                 joint_vel_limit=30.0, extra_iters=3, tol=1e-3, time_fn=None, report_every_s=None, max_gap_s=0.25, printer=print,
                 solver="gmr", fast_iters=2, fast_tol=1e-4, anchor_reg=0.0, anchor_vel=0.0, anchor_frames=3, limit_feedback=False,
                 upper_root_frame="torso_link", split_iters=(0, 0, 0), split_table1=True, warm_extrap=1.0, warm_arms=False,
                 restart_deg=40.0, restart_margin=0.7, restart_iters=30, joint_range=None):
        import mink
        assert solver in ("gmr", "fast", "stock", "split")
        self.solver, self.anchor_reg = solver, float(anchor_reg)
        self.anchor_vel, self.anchor_frames = float(anchor_vel), max(1, int(anchor_frames))
        self.time_fn, self.report_every_s, self.max_gap_s, self._printer, self._last_report = time_fn, report_every_s, float(max_gap_s), printer, None
        assert gate in ("enforce", "monitor", "off")
        self.mink, self.g = mink, gmr
        self.rate_hz, self.gate = float(rate_hz), gate
        self.a_max, self.w_max, self.hold_frames = float(a_max), float(w_max), int(hold_frames)
        self.extra_iters, self.tol = int(extra_iters), float(tol)
        # joint_range：把 GMR 模型里收窄的关节范围放宽到和训练数据一致。None = 不动；"hip_pitch" / "legs" / "urdf" 是预设
        # （见 g1_motor_limits.py），也可以直接给 {关节名: (下限, 上限)}。会原地修改 gmr.model 并重建求解器的关节范围约束。
        self.joint_range_changes = {}
        if joint_range:
            self._apply_joint_range(joint_range)
        # 输出限速：一个数（所有关节相同）、每个关节一个数的数组，或者“关节名列表 → 数组”的函数（见 g1_motor_limits.py）
        model = getattr(gmr, "model", None)
        self.joint_names = None
        if model is not None:
            import mujoco
            self.joint_names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, k) for k in range(1, model.njnt)]
        if callable(joint_vel_limit):
            assert self.joint_names is not None, "按关节名给限速需要 gmr.model"
            joint_vel_limit = joint_vel_limit(self.joint_names)
        if joint_vel_limit is not None:
            joint_vel_limit = np.asarray(joint_vel_limit, float)
            if self.joint_names is not None:
                joint_vel_limit = np.broadcast_to(joint_vel_limit, (len(self.joint_names),)).copy()
            assert np.all(joint_vel_limit > 0), "joint_vel_limit 必须是正数"
        self.joint_vel_limit = joint_vel_limit
        self.clamp_counts = None                      # 每个关节被限速的帧数
        # limit_feedback=False：限速只作用在输出上，求解器下一帧从它自己上一帧的解出发（和不限速时的求解完全一样）。
        # True 是旧做法：下一帧从限速后的姿态出发。真实数据上这会让手腕被限速时全身一起去补手腕的误差，腿最多偏 13°。
        self.limit_feedback = bool(limit_feedback)
        self.names = list(gmr.human_body_to_task2.keys())
        assert set(self.names) == set(gmr.human_body_to_task1.keys()), "两张表用到的人体点不同，这个封装需要改"
        self.root = self.names.index(gmr.human_root_name)
        self.scale = np.array([gmr.human_scale_table[n] for n in self.names])[:, None]
        self.pos_off = np.stack([np.asarray(gmr.pos_offsets1[n], float) for n in self.names])
        self.rot_off = np.stack([gmr.rot_offsets1[n].as_quat(scalar_first=True) for n in self.names])
        self.tasks1 = [gmr.human_body_to_task1[n] for n in self.names]
        self.tasks2 = [gmr.human_body_to_task2[n] for n in self.names]
        # solver="split"：上下半身分开求解 + 多帧外推起点 + 手臂卡住时换起点重解（见 _solve_split）
        self.split_iters, self.split_table1, self.warm_extrap = tuple(int(x) for x in split_iters), bool(split_table1), float(warm_extrap)
        self.warm_arms = bool(warm_arms)
        self.restart_deg, self.restart_margin, self.restart_iters = float(restart_deg), float(restart_margin), int(restart_iters)
        if solver == "split":
            self._setup_split(upper_root_frame)
        self.vmax = np.full(len(self.names), float(v_max)); self.vmax[self.root] = float(root_v_max)
        self.stats = dict(frames=0, pos_flags=0, rot_flags=0, slew_frames=0, out_clamped=0, fast_fallbacks=0)
        self._fast = None
        if solver == "fast":
            from fastik.solver import FastIK
            frames = [(t.frame_name, float(t.cost[0]), float(t.cost[3])) for t in self.tasks2]
            self._fast = FastIK(gmr.model, frames, max_iter=int(fast_iters), tol=float(fast_tol))
            self._jlo, self._jhi = gmr.model.jnt_range[1:, 0].copy(), gmr.model.jnt_range[1:, 1].copy()
        self.reset()

    def _apply_joint_range(self, joint_range):
        import mujoco
        try:
            from .g1_motor_limits import g1_joint_range
        except ImportError:                           # 作为脚本目录直接导入时
            from g1_motor_limits import g1_joint_range
        g, mink = self.g, self.mink
        model = getattr(g, "model", None)
        assert model is not None, "改关节范围需要 gmr.model"
        for name, (lo, hi) in g1_joint_range(joint_range).items():
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            assert jid >= 0, f"模型里没有关节 {name}"
            assert lo < hi
            old = tuple(float(x) for x in model.jnt_range[jid])
            if old != (lo, hi):
                model.jnt_range[jid] = (lo, hi)
                self.joint_range_changes[name] = (old, (lo, hi))
        # mink 的关节范围约束在构造时读取范围，所以要重建；其他约束（例如速度约束）原样保留
        g.ik_limits = [mink.ConfigurationLimit(model) if isinstance(l, mink.ConfigurationLimit) else l for l in g.ik_limits]

    def __getattr__(self, name):                      # 没有覆盖的属性都转给内部的 GMR 对象（发布程序会直接读它的 configuration 等）
        if name == "g":
            raise AttributeError(name)
        return getattr(self.g, name)

    def summary(self):
        s = self.stats
        return (f"[robust-retarget] gate={self.gate} frames {s['frames']}, position flags {s['pos_flags']}, orientation flags {s['rot_flags']}, "
                f"frames in transition {s['slew_frames']}, output clamped on {s['out_clamped']} frames" + self._clamp_text())

    def _clamp_text(self):
        """哪些关节被限速得最多（真机上看这一行就知道限速有没有削到腿）。"""
        if self.clamp_counts is None or self.joint_names is None:
            return ""
        top = [k for k in np.argsort(-self.clamp_counts)[:4] if self.clamp_counts[k] > 0]
        return "" if not top else " (" + ", ".join(f"{self.joint_names[k].replace('_joint', '')} {int(self.clamp_counts[k])}" for k in top) + ")"

    def reset(self):
        self._x = self._v = self._q = None            # 已放行的目标：x[root] 是根的世界位置，其余是相对根的位置
        self._hold_p = np.zeros(len(self.names), int); self._hold_r = np.zeros(len(self.names), int)
        self._out = None
        self._solve_q = None
        self._t_ns = None
        self._first = True
        self._hist = []                               # 最近几帧解出来的关节角（多帧缓存），用来推断这一帧大概在哪
        self._sol = []

    # ---- 目标准备：与 gmr.update_targets 等价 ----
    def targets(self, human_data, offset_to_ground=False):
        if offset_to_ground:
            raise NotImplementedError("offset_to_ground=True 没有实现（sim2real 用的是 False）")
        g = self.g
        P = np.stack([np.asarray(human_data[n][0], float) for n in self.names])
        Q = np.stack([np.asarray(human_data[n][1], float) for n in self.names])
        root = P[self.root]
        sroot = self.scale[self.root] * root
        P = (P - root) * self.scale + sroot
        P[self.root] = sroot
        Q = qmul(Q, self.rot_off)
        Q = Q / np.linalg.norm(Q, axis=-1, keepdims=True)
        P = P + qrot(Q, self.pos_off)
        P[:, 2] -= g.ground_offset
        return P, Q

    # ---- 输入闸门 ----
    def _gate(self, P, Q, dt):
        x = P - P[self.root]; x[self.root] = P[self.root]
        if self._x is None:
            self._x, self._v, self._q = x.copy(), np.zeros_like(x), Q.copy()
            return P, Q
        Q = np.where(np.sum(Q * self._q, -1, keepdims=True) < 0, -Q, Q)
        dist = np.linalg.norm(x - self._x, axis=1)
        innov = np.linalg.norm(x - (self._x + self._v * dt), axis=1)
        slewing = self._hold_p > self.hold_frames
        # 判断用的间隔不小于名义周期：真实 PICO 的时间戳间隔不均匀（4–8 ms 的短间隔很常见），按实际间隔算的话阈值会随 dt² 缩得很小，
        # 踢腿、跑步时脚的真实快动作会被当成毛刺拦下（真实数据上出现过 6 帧，输出最多偏 9°）。
        # a_max 取 1500 m/s²（90 Hz 下每帧约 19 cm）：PICO 在快速踢腿时脚的位置是一顿一顿地更新的（相邻几帧位移 1 cm、12 cm、2 cm），
        # 取 800 时这种真实数据会被拦下并改动膝、髋的输出（最多 9°）；取 1500 时在查出这个问题的那份实录上不再误拦（合成测试里 15–19 cm 的单帧尖峰因此不再被拦）。
        dt_thr = max(dt, 1.0 / self.rate_hz)
        bad_p = (dist > self.vmax * dt_thr) | (~slewing & (innov > self.a_max * dt_thr * dt_thr))
        ang = qangle(Q, self._q)
        bad_r = ang > self.w_max * dt_thr
        self.stats["pos_flags"] += int(bad_p.sum()); self.stats["rot_flags"] += int(bad_r.sum())
        if self.gate != "enforce":
            self._v = (x - self._x) / dt; self._x, self._q = x.copy(), Q.copy()
            return P, Q
        x_new, v_new = x.copy(), (x - self._x) / dt
        n = len(bad_p)
        if 2 * int(bad_p.sum()) >= n:          # 一半以上的点同时跳：是整体不连续（比如丢帧后恢复），不是个别点的毛刺，不必先等
            self._hold_p[bad_p] = np.maximum(self._hold_p[bad_p], self.hold_frames)
        if 2 * int(bad_r.sum()) >= n:
            self._hold_r[bad_r] = np.maximum(self._hold_r[bad_r], self.hold_frames)
        self._hold_p = np.where(bad_p, self._hold_p + 1, 0)
        coast = bad_p & (self._hold_p <= self.hold_frames)
        slew = bad_p & ~coast
        x_new[coast] = self._x[coast] + self._v[coast] * dt; v_new[coast] = self._v[coast]
        if slew.any():
            step = (x - self._x)[slew]
            step *= np.minimum(1.0, (self.vmax[slew] * dt) / np.maximum(np.linalg.norm(step, axis=1), 1e-12))[:, None]
            x_new[slew] = self._x[slew] + step; v_new[slew] = step / dt
        q_new = Q.copy()
        self._hold_r = np.where(bad_r, self._hold_r + 1, 0)
        keep = bad_r & (self._hold_r <= self.hold_frames)
        turn = bad_r & ~keep
        q_new[keep] = self._q[keep]
        if turn.any():
            q_new[turn] = qslerp(self._q[turn], Q[turn], np.minimum(1.0, self.w_max * dt / np.maximum(ang[turn], 1e-12)))
        self.stats["slew_frames"] += int(slew.any() or turn.any())
        self._x, self._v, self._q = x_new, v_new, q_new
        P_new = x_new + x_new[self.root]; P_new[self.root] = x_new[self.root]
        return P_new, q_new

    # ---- 求解 ----
    def _solve(self, tasks, err_fn, extra):
        g, mink = self.g, self.mink
        dt = g.configuration.model.opt.timestep
        cur = err_fn()
        for _ in range(1 + extra):
            vel = mink.solve_ik(g.configuration, tasks, dt, g.solver, g.damping, limits=g.ik_limits)
            g.configuration.integrate_inplace(vel, dt)
            nxt = err_fn()
            if cur - nxt <= self.tol:
                break
            cur = nxt

    # ---- solver="split" ----
    def _setup_split(self, upper_root_frame):
        """把任务和自由度分成两组：上肢（upper_root_frame 这个刚体下面的所有刚体，G1 上是躯干下面的两条手臂）和其余（骨盆、腿、躯干）。"""
        import mujoco
        m, mink = self.g.model, self.mink
        top = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, upper_root_frame)
        assert top >= 0, f"模型里没有刚体 {upper_root_frame}"

        def branch(body):                              # 这个刚体属于 top 下面的哪个分支；不在 top 下面返回 None
            child = None
            while body > 0:
                if m.body_parentid[body] == top:
                    child = body
                    break
                body = m.body_parentid[body]
            return child

        frame_body = lambda t: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, t.frame_name)   # noqa: E731
        br = [branch(frame_body(t)) for t in self.tasks2]
        self._arm_idx = [k for k, x in enumerate(br) if x is not None]
        self._low_idx = [k for k, x in enumerate(br) if x is None]
        assert self._arm_idx and self._low_idx, "没有分出上肢或下半身的任务"
        self._sides = [[k for k in self._arm_idx if br[k] == x] for x in sorted({br[k] for k in self._arm_idx})]   # 每条手臂的任务
        dof_branch = np.full(m.nv, -1)
        for j in range(m.njnt):
            x = branch(int(m.jnt_bodyid[j]))
            if x is not None:
                dof_branch[int(m.jnt_dofadr[j])] = x
        arm_dofs = np.where(dof_branch >= 0)[0]
        self._side_q = [7 + (np.where(dof_branch == br[side[0]])[0] - 6) for side in self._sides]     # 每条手臂的关节在 qpos 里的下标
        self._arm_q = 7 + (arm_dofs - 6)
        self._freeze = [mink.DofFreezingTask(m, dof_indices=[int(d) for d in range(m.nv) if d not in set(arm_dofs.tolist())])]
        # 换起点重解用的“自然姿态”：手臂微微张开、肘弯约 50°。按关节名取值，不认识的关节取 0；再夹到关节范围内。
        neutral = {"shoulder_pitch": 0.3, "shoulder_roll": 0.25, "elbow": 0.9}
        q0 = np.zeros(m.nq)
        for j in range(1, m.njnt):
            n = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j)
            for key, val in neutral.items():
                if key in n:
                    q0[int(m.jnt_qposadr[j])] = -val if ("right" in n and "roll" in n) else val
        self._neutral_q = np.clip(q0[7:], m.jnt_range[1:, 0], m.jnt_range[1:, 1])
        self._jlo, self._jhi = m.jnt_range[1:, 0].copy(), m.jnt_range[1:, 1].copy()
        self._sol = []                                 # 多帧缓存：最近几帧求解器自己的解和时间间隔，用来外推这一帧的起点

    def _group_err(self, tasks):
        cfg = self.g.configuration
        return float(np.linalg.norm(np.concatenate([t.compute_error(cfg) for t in tasks])))

    def _group_solve(self, tasks, extra, constraints=None):
        g, mink = self.g, self.mink
        dt = g.configuration.model.opt.timestep
        cur = self._group_err(tasks)
        for _ in range(1 + extra):
            vel = mink.solve_ik(g.configuration, tasks, dt, g.solver, g.damping, limits=g.ik_limits, constraints=constraints)
            g.configuration.integrate_inplace(vel, dt)
            nxt = self._group_err(tasks)
            if cur - nxt <= self.tol:
                break
            cur = nxt

    def _side_err_deg(self, side):
        cfg = self.g.configuration
        return max(float(np.degrees(np.linalg.norm(self.tasks2[k].compute_error(cfg)[3:]))) for k in side)

    def _solve_split(self, P, Q, dt):
        """上下半身分开求解。
        1. 起点：用缓存里前两帧的解外推（上一帧 + warm_extrap × 上一帧的变化量 × 间隔之比），起点离答案更近，每个阶段迭代一两次就够。
        2. 先解骨盆、腿、躯干（不看手臂的目标），再把它们固定住单独解手臂。手臂够不到目标时不会再把躯干和腿拖歪。
        3. 手臂卡住（某条手臂的朝向误差超过 restart_deg）时，从自然姿态重新解一次，误差明显更小才采用。"""
        g = self.g
        first = self._first
        if not first and self.warm_extrap > 0 and len(self._sol) >= 2:
            (qa, _), (qb, dtb) = self._sol[-2], self._sol[-1]
            if 0 < dtb < self.max_gap_s and dt < self.max_gap_s:
                q0 = qb.copy()
                f = self.warm_extrap * dt / dtb
                q0[:3] = qb[:3] + f * (qb[:3] - qa[:3])
                q0[7:] = np.clip(qb[7:] + f * (qb[7:] - qa[7:]), self._jlo, self._jhi)
                if not self.warm_arms:                 # 手臂不外推：真实数据上外推手臂会让“卡住后重解”多触发一倍，腿的外推才有收益
                    q0[self._arm_q] = qb[self._arm_q]
                g.configuration.update(q0)
        self._set_mink_targets(P, Q, table1=first or self.split_table1)
        n1, n2, n3 = (g.max_iter,) * 3 if first else self.split_iters
        low1, low2 = [self.tasks1[k] for k in self._low_idx], [self.tasks2[k] for k in self._low_idx]
        arm = [self.tasks2[k] for k in self._arm_idx]
        if first or self.split_table1:
            self._group_solve(low1, n1)
        self._group_solve(low2, n2)
        self._group_solve(arm, n3, self._freeze)
        if self.restart_deg > 0:
            for side, qidx in zip(self._sides, self._side_q):
                e_now = self._side_err_deg(side)
                if e_now > self.restart_deg:
                    keep = np.asarray(g.configuration.data.qpos, float).copy()
                    trial = keep.copy(); trial[qidx] = self._neutral_q[qidx - 7]
                    g.configuration.update(trial)
                    self._group_solve([self.tasks2[k] for k in side], self.restart_iters, self._freeze)
                    if self._side_err_deg(side) < self.restart_margin * e_now:
                        self.stats["restarts"] = self.stats.get("restarts", 0) + 1
                    else:
                        g.configuration.update(keep)
        q = np.asarray(g.configuration.data.qpos, float).copy()
        self._sol.append((q.copy(), dt))               # 存一份拷贝：调用方之后会就地改 q（输出限速）
        del self._sol[:-2]
        return q

    def _prepare(self, human_data, offset_to_ground, t_ns):
        """目标准备 + 闸门。返回 (本帧的间隔 dt, 目标位置, 目标朝向)；输入里有 NaN 时返回 None。"""
        g = self.g
        if t_ns is None and self.time_fn is not None:
            t_ns = int(self.time_fn())
        dt = 1.0 / self.rate_hz
        if t_ns is not None and self._t_ns is not None and t_ns > self._t_ns:
            gap = (t_ns - self._t_ns) * 1e-9
            if gap > self.max_gap_s:                   # 停了很久（暂停、断流）：闸门重新起步，不把恢复后的第一帧当成跳变
                self._x = None; self._hold_p[:] = 0; self._hold_r[:] = 0
                self._first, self._out = True, None    # 求解也按第一帧处理：两个阶段都做、迭代不设上限、这一帧不限速
                if self._solve_q is not None:
                    self.g.configuration.update(self._solve_q); self._solve_q = None
                self._hist = []
            dt = min(max(gap, 1e-3), self.max_gap_s)
        if t_ns is not None:
            self._t_ns = t_ns
        P, Q = self.targets(human_data, offset_to_ground)
        if not (np.isfinite(P).all() and np.isfinite(Q).all()):
            self.stats["pos_flags"] += 1
            return None
        if self.gate != "off":
            P, Q = self._gate(P, Q, dt)
        g.scaled_human_data = {n: [P[j].copy(), Q[j].copy()] for j, n in enumerate(self.names)}   # 发布程序会读它，并且会就地修改
        if self.report_every_s is not None:
            import time
            now = time.monotonic()
            if self._last_report is None:
                self._last_report = now
            elif now - self._last_report >= self.report_every_s:
                self._last_report = now
                self._printer(self.summary())
        return dt, P, Q

    def _set_mink_targets(self, P, Q, table1):
        SE3 = self.mink.SE3
        for t1, t2, row in zip(self.tasks1, self.tasks2, np.concatenate([Q, P], 1)):
            T = SE3(wxyz_xyz=row)
            t2.transform_target_to_world = T
            if table1:
                t1.transform_target_to_world = T

    def update_targets(self, human_data, offset_to_ground=False, t_ns=None):
        """只更新目标、不求解（发布程序的 --skip-retarget 用这个入口）。"""
        out = self._prepare(human_data, offset_to_ground, t_ns)
        if out is not None:
            self._set_mink_targets(out[1], out[2], table1=True)

    def retarget(self, human_data, offset_to_ground=False, t_ns=None):
        g = self.g
        out = self._prepare(human_data, offset_to_ground, t_ns)
        if out is None:
            return (self._out if self._out is not None else np.asarray(g.configuration.data.qpos)).copy()
        dt, P, Q = out
        q = None
        if self._solve_q is not None:                  # 上一帧输出被限速过：先把求解器的状态放回它自己的解
            g.configuration.update(self._solve_q)
            self._solve_q = None
        if self._fast is not None and not self._first:
            q_prev = np.asarray(g.configuration.data.qpos, float).copy()
            anchor = q_prev
            K = self.anchor_frames
            if self.anchor_reg > 0 and self.anchor_vel > 0 and len(self._hist) > K:
                # 用缓存里最近 K 帧的平均变化量外推：这一帧的关节角大概在 上一帧 + 平均每帧变化量
                anchor = q_prev.copy()
                anchor[7:] = np.clip(q_prev[7:] + self.anchor_vel * (self._hist[-1] - self._hist[-1 - K]) / K, self._jlo, self._jhi)
            qf, _info = self._fast.solve(q_prev, P, qmat(Q), anchor=anchor, reg=self.anchor_reg)
            if np.isfinite(qf).all():
                q = qf
                g.configuration.update(q)              # 发布程序读的是 configuration 里的姿态
            else:
                self.stats["fast_fallbacks"] += 1
        if self.solver == "split":
            q = self._solve_split(P, Q, dt)
        if q is None:
            two = self._first or self.solver == "stock"   # solver="stock"：每帧都做两个阶段，和原版 GMR 的求解完全一样
            self._set_mink_targets(P, Q, table1=two)
            if two:
                self._solve(g.tasks1, g.error1, g.max_iter)
                self._solve(g.tasks2, g.error2, g.max_iter)
            else:
                self._solve(g.tasks2, g.error2, self.extra_iters)
            q = np.asarray(g.configuration.data.qpos, float).copy()
        self._hist.append(q[7:].copy())
        del self._hist[:-(self.anchor_frames + 1)]
        if self._out is not None and self.joint_vel_limit is not None:
            lim = self.joint_vel_limit * dt
            d = q[7:] - self._out[7:]
            dc = np.clip(d, -lim, lim)
            if np.any(dc != d):
                self.stats["out_clamped"] += 1
                self.clamp_counts = (dc != d).astype(int) + (0 if self.clamp_counts is None else self.clamp_counts)
                if self.gate != "monitor":             # monitor 模式只计数，不改输出
                    if not self.limit_feedback:
                        self._solve_q = q.copy()       # 求解器自己的解，下一帧求解前放回去
                    q[7:] = self._out[7:] + dc
                    g.configuration.update(q)          # 发布程序读的是 configuration 里的姿态，所以限速后的结果要写回去
        self._out, self._first = q, False
        self.stats["frames"] += 1
        return q.copy()
