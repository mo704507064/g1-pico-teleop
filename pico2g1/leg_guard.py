"""腿的保护修正：网络的脚踝明显偏离人的脚踝时，用几步阻尼最小二乘把髋、膝拉回去。

网络在很少见的姿势（倒地翻滚、踉跄）上会把膝盖弯得不够：LAFAN1 pushAndStumble1 第 38.3 秒人的膝盖弯 110°，roto 114°，网络只有 75°，脚踝偏二十多厘米。
腿弯多少从人体点上直接看得出来，所以不必等网络学会：目标 = 比例 × 人的（脚踝、膝 − 髋中点）+ 平时的固定偏差（机器人和人的髋、踝中心位置不同，骨盆坐标系里是常数）。
  - 脚踝偏差不到 LO 时完全不动；LO..HI 之间逐渐介入；平时（走、蹲、跪）几乎不会触发。
  - 修正量做一阶平滑，每拍变化不超过 RATE，不会带来突变；只用当前拍的数据，不增加延时。
  - 只动髋的三个关节和膝；踝、根位置不动。
输出只用于发给策略，不要喂回网络当“上一拍”（那是网络自己的输出）。每次重新开始遥操作要 reset()。
"""
import mujoco
import numpy as np

from . import rotonet as RN

LO, HI, ALPHA, RATE = 0.06, 0.10, 0.4, np.radians(4.0)                         # 米、米、平滑系数、每拍最大变化
OFFSET = np.array([[0.011, 0.007, -0.112], [0.000, 0.020, -0.113]])              # 左腿 踝、膝：机器人连杆原点（相对骨盆）减去 比例 × 人的点（相对髋中点），骨盆坐标系；右腿 y 取反
LEGS = ("hip_pitch", "hip_roll", "hip_yaw", "knee")


def human_legs(H, c):
    """17 点 (..., 17, 3)、比例 c → (..., 2 腿, 踝/膝, 3)，相对髋中点，已乘比例。"""
    o = RN.body_origin(H)[..., None, None, :]; A = RN.A
    return (np.stack([np.stack([H[..., A[s + "_ankle"], :], H[..., A[s + "_knee"], :]], -2) for s in "lr"], -3) - o) * c


class LegGuard:
    def __init__(self, model, lo=LO, hi=HI, alpha=ALPHA, rate=RATE, iters=4, damping=0.02, offset=OFFSET):
        self.m, self.d = model, mujoco.MjData(model); self.lo, self.hi, self.alpha, self.rate, self.iters, self.damping = lo, hi, alpha, rate, iters, damping
        self.off = np.stack([offset, offset * [1, -1, 1]]); J = mujoco.mjtObj.mjOBJ_JOINT; B = mujoco.mjtObj.mjOBJ_BODY; self.legs = []
        for s in ("left", "right"):
            js = np.array([mujoco.mj_name2id(model, J, f"{s}_{x}_joint") for x in LEGS]); assert (js >= 0).all()
            self.legs.append((mujoco.mj_name2id(model, B, s + "_ankle_roll_link"), mujoco.mj_name2id(model, B, s + "_knee_link"), js, model.jnt_qposadr[js]))
        self.reset()

    def reset(self):
        self.delta = np.zeros((2, 4)); self.active = 0.0                          # active：这一拍介入的程度 0..1（两条腿取大的）

    def step(self, q, H, c):
        """q (36,) 网络这一拍的姿态；H (17, 3) 同一时刻人体实测的点（脚已校准）；c 位置比例。返回修正后的 q（新数组）。"""
        m, d = self.m, self.d; q = np.asarray(q, np.float64); out = q.copy(); d.qpos[:] = q; mujoco.mj_kinematics(m, d)
        R = np.zeros(9); mujoco.mju_quat2Mat(R, q[3:7]); R = R.reshape(3, 3); tgt = human_legs(np.asarray(H, np.float64), c) + self.off @ R.T
        X = np.array([[d.xpos[a], d.xpos[k]] for a, k, _, _ in self.legs]) - q[:3]; self.active = 0.0
        for s, (ab, kb, js, ad) in enumerate(self.legs):
            w = float(np.clip((np.linalg.norm(X[s, 0] - tgt[s, 0]) - self.lo) / (self.hi - self.lo), 0, 1)); w = w * w * (3 - 2 * w); want = np.zeros(4)
            if w > 0:
                self.active = max(self.active, w); goal = X[s] + w * (tgt[s] - X[s]) + q[:3]; y = q.copy()
                for _ in range(self.iters):
                    d.qpos[:] = y; mujoco.mj_kinematics(m, d); Jm, r = np.zeros((6, 4)), np.zeros(6)
                    for i, (b, wt) in enumerate(((ab, 1.0), (kb, 0.5))):
                        r[3 * i:3 * i + 3] = wt * (goal[i] - d.xpos[b])
                        for k, j in enumerate(js):
                            if not (b == kb and k == 3):                          # 膝关节不影响膝的位置
                                Jm[3 * i:3 * i + 3, k] = wt * np.cross(d.xaxis[j], d.xpos[b] - d.xanchor[j])
                    dq = np.linalg.solve(Jm.T @ Jm + self.damping ** 2 * np.eye(4), Jm.T @ r)
                    y[ad] = np.clip(y[ad] + np.clip(dq, -0.3, 0.3), m.jnt_range[js, 0], m.jnt_range[js, 1])
                want = y[ad] - q[ad]
            self.delta[s] += np.clip(self.alpha * (want - self.delta[s]), -self.rate, self.rate)
            if np.abs(self.delta[s]).max() < 1e-5:
                self.delta[s] = 0.0
            out[ad] = np.clip(q[ad] + self.delta[s], m.jnt_range[js, 0], m.jnt_range[js, 1])
        return out


def points_at(c, P, t, last=None):
    """不等间隔的采样时刻 c 上的点 → 时刻 t（一个数或一组）的点，线性插值。last：到这一拍为止已经到达的最新样本的下标，后面的不能用（用最新的那个顶上）。"""
    t = np.asarray(t); i = np.clip(np.searchsorted(c, t, side="right") - 1, 0, len(c) - 1); j = np.minimum(i + 1, len(c) - 1)
    if last is not None:
        i, j = np.minimum(i, last), np.minimum(j, last)
    w = np.where(j > i, np.clip((t - c[i]) / np.maximum(c[j] - c[i], 1e-9), 0, 1), 0.0)[..., None, None]
    return P[i] * (1 - w) + P[j] * w


def run(model, q, H, c, **kw):
    """一整段：q (N, 36)、H (N, 17, 3) → 修正后的 (N, 36)、每拍介入程度 (N,)。"""
    g = LegGuard(model, **kw); Y, a = [], []
    for x, h, k in zip(q, H, np.broadcast_to(c, len(q))):
        Y.append(g.step(x, h, float(k))); a.append(g.active)
    return np.array(Y), np.array(a)
