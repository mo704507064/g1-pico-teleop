"""手的保护修正：网络和手腕解算给出的姿态里，手（或前臂）要穿进大腿、骨盆、躯干或另一只手时，把手臂推出来，刚好贴着表面。

网络是按平均误差学的，肩肘差几度，手就差三四厘米；手自然垂着贴着腿时必然有一部分时间在腿里面，换修好的标签再训也改不掉。
真实录制 134 秒（v7 输出，按 roto 的橡胶手网格量）：手穿身体超过 5 mm 的时间 40.7% → 1.6%，最深 67 → 18 mm；手腕中位挪 6 mm；手臂加速度 37 → 42；每拍 0.3 ms。
  - 每只手臂 7 个关节，求最小的改动量，使每一对的距离 ≥ GAP；手的朝向尽量不变。没有要碰到时改动量是 0，姿态原样输出。
  - 从上一拍的改动量（逐渐衰减）接着算，不会在大腿前后两侧来回跳；每拍变化不超过 RATE。只用当前拍，不增加延时。
  - 只动手臂；腿、腰、根不动。
模型用 assets/g1_hand_guard.xml：训练的碰撞模型 + 两根胸口胶囊（训练的那个躯干只有腰上一小截，手埋进胸口看不见）。各数据集的成绩：tools/check_hand_guard.py。
用在手腕解算、腿的保护之后；输出只发给策略，不喂回网络。每次重新开始遥操作要 reset()。
"""
import mujoco
import numpy as np

GAP, NEAR, DECAY, RATE, ALPHA = 0.005, 0.06, 0.85, np.radians(8.0), 0.3       # 米：离表面至少这么远、近到多少才算进来；改动量每拍衰减；每拍最大变化；平滑系数
ARM = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")
MOVE = ("wrist_yaw_link", "wrist_pitch_link", "elbow_link")                    # 会撞上身体的部分
BODY = ("pelvis", "torso_link", "waist_yaw_link", "waist_roll_link", "left_hip_pitch_link", "right_hip_pitch_link", "left_hip_roll_link", "right_hip_roll_link", "left_hip_yaw_link", "right_hip_yaw_link", "left_knee_link", "right_knee_link")


class HandGuard:
    def __init__(self, model, gap=GAP, near=NEAR, decay=DECAY, rate=RATE, alpha=ALPHA, iters=4, turn=0.15, damping=1e-4):
        m = self.m = model; self.d = mujoco.MjData(m); self.gap, self.near, self.decay, self.rate, self.iters, self.turn, self.damping, self.alpha = gap, near, decay, rate, iters, turn, damping, alpha
        B = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n); col = [g for g in range(m.ngeom) if m.geom_contype[g] or m.geom_conaffinity[g]]; of = lambda n: [g for g in col if m.geom_bodyid[g] == B(n)] if B(n) >= 0 else []
        body = [g for n in BODY for g in of(n)]; self.arm = []; self.ball = {}
        for s, o in (("left", "right"), ("right", "left")):
            js = np.array([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{s}_{x}_joint") for x in ARM]); assert (js >= 0).all()
            P = [(a, b) for n in MOVE for a in of(f"{s}_{n}") for b in body if not (n == "elbow_link" and m.geom_bodyid[b] == B("torso_link"))] + [(a, b) for a in of(f"{s}_wrist_yaw_link") for n in MOVE for b in of(f"{o}_{n}")]
            self.arm.append((js, m.jnt_qposadr[js], P, B(f"{s}_wrist_yaw_link"))); self.ball[id(P)] = np.array([a for a, _ in P]), np.array([b for _, b in P]), np.array([m.geom_rbound[a] + m.geom_rbound[b] for a, b in P]) + self.near
        self.reset()

    def reset(self):
        self.delta = np.zeros((2, 7)); self.active = 0.0                          # active：这一拍手臂被推开的最大关节角（弧度）

    def _near(self, P):
        """离得近的几对：距离、手臂这边的最近点、把手推开的方向"""
        m, d = self.m, self.d; o = []; ft = np.zeros(6); (A, B, far) = self.ball[id(P)]; v = d.geom_xpos[A] - d.geom_xpos[B]
        for i in np.flatnonzero((v * v).sum(1) <= far * far).tolist():           # 先用包围球一次筛掉离得远的
            a, b = P[i]
            r = mujoco.mj_geomDistance(m, d, a, b, self.near, ft)
            if r < self.near:
                n = ft[:3] - ft[3:]; k = np.linalg.norm(n)
                if k > 1e-9:
                    o.append((r, ft[:3].copy(), n / k * (1.0 if r > 0 else -1.0)))
        return o

    def step(self, q):
        """q (36,) → 修正后的 q（新数组）"""
        m, d = self.m, self.d; q = np.asarray(q, np.float64); out = q.copy()
        for s, (js, ad, P, hand) in enumerate(self.arm):
            lo, hi = m.jnt_range[js, 0], m.jnt_range[js, 1]; y = out.copy(); start = self.decay * self.delta[s]
            y[ad] = np.clip(q[ad] + start, lo, hi)
            for _ in range(self.iters):
                d.qpos[:] = y; mujoco.mj_kinematics(m, d); C = [c for c in self._near(P) if c[0] < self.gap - 1e-4]
                if not C:
                    break
                ax = d.xaxis[js]; J = np.stack([np.cross(ax, p - d.xanchor[js]) @ n for _, p, n in C]); e = np.array([self.gap - r for r, _, _ in C])
                W = np.linalg.inv(np.eye(7) * 0.02 + self.turn * ax @ ax.T)     # 代价：关节改动 + 手的转动；于是优先用不转手的组合
                L = np.linalg.solve(J @ W @ J.T + self.damping * np.eye(len(C)), e); L = np.maximum(L, 0); y[ad] = np.clip(y[ad] + np.clip(W @ J.T @ L, -0.25, 0.25), lo, hi)
            want = y[ad] - q[ad]; self.delta[s] += np.clip(self.alpha * (want - self.delta[s]), -self.rate, self.rate); self.delta[s][np.abs(self.delta[s]) < 1e-5] = 0; out[ad] = np.clip(q[ad] + self.delta[s], lo, hi)
        self.active = float(np.abs(self.delta).max()); return out


def run(model, Q, **k):
    g = HandGuard(model, **k); o = np.empty_like(np.asarray(Q, float)); act = np.zeros(len(Q))
    for i, q in enumerate(Q):
        o[i] = g.step(q); act[i] = g.active
    return o, act
