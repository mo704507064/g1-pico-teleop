"""踩着的脚不动：把 PICO 拖着滑的脚，按“踩在地上的脚不会动”还原。放在网络前面，逐样本算，不看将来的数据，不加延时。

原因（2026-12-18 两次真实录制，2027-01-01 量的）：走动和小跑时，PICO 给的身体位移（来自头显）是准的，腿前后摆的幅度却报小了，踩着地的脚跟着身体往前滑，
速度是身体的 20–40%；动捕的人是 0–2%。重定向网络照着做，参考里的脚也滑 33–42%，机器人做不到：脚滑着走，要么走不到位，要么蹭地。

做法：一只脚够低（踝和脚尖都贴着地面）、而且比身体慢，就是踩着；踩着时脚的水平移动都扣掉，扣掉的量记在 e 里；抬起来以后 e 按 RELEASE_S 放掉，摆动还是人自己的摆动。
膝盖按原来的骨长和弯的方向重新算，脚尖跟着踝平移，高度、身体、手都不碰。“踩着”是 0–1 连续变的，没有开关。

离线工具用 hold_all，和逐样本算的完全一样。试过让网络在这一步之后的点上重新学、把留下的位置偏差补回来：踩地的脚又滑起来（走动 5% → 14–19%），所以网络照原来的人体点训练。
"""
import numpy as np

from .pico_feet import bend
from .rotonet import A, FLAT_FOOT_DOWN, body_origin

LOW_Z = (0.03, 0.06)                                                            # 踝、脚尖比平放时高出多少开始不算、完全不算踩着（米）
SLOWER = (0.75, 1.1)                                                            # 脚的速度是身体的几成开始不算、完全不算踩着
STILL = 0.12                                                                    # 身体几乎不动时，脚慢于这个速度（米/秒）的若干成算踩着
SPEED_S, RELEASE_S = 0.03, 0.12                                                 # 速度平滑、抬脚后放掉的时间常数（秒）
MOST = 0.25                                                                     # 最多挪多少（米）
GAP_S = 0.1                                                                     # 两个样本隔这么久就不猜中间发生了什么
ANK, TOE = [A["l_ankle"], A["r_ankle"]], [A["l_toe"], A["r_toe"]]
HIP, KNEE = [A["l_hip"], A["r_hip"]], [A["l_knee"], A["r_knee"]]


def levels(P, low):
    """站着时踝的高度 low → (踝, 脚尖) 平放在地上时的高度；脚长从 P (..., 17, 3) 里量"""
    return float(low), float(low) - float(np.median(np.linalg.norm(np.asarray(P)[..., TOE, :] - np.asarray(P)[..., ANK, :], axis=-1))) * float(np.sin(FLAT_FOOT_DOWN))


def shift(P, e):
    """两只脚的踝和脚尖水平挪 e (..., 2, 2)，膝盖重新算；P (..., 17, 3) → 新的 P"""
    P = np.array(P, np.float64); a = P[..., ANK, :]; new = a.copy(); new[..., :2] += e; k, n = bend(P[..., HIP, :], P[..., KNEE, :], a, new); P[..., KNEE, :] = k; P[..., ANK, :] = n; P[..., TOE, :] += n - a
    return P


class FootHold:
    """用法：h = FootHold(踝高, 脚尖高)；每来一个样本 P = h(t, P)。P 可以是 (17, 3)，也可以是一批 (B, 17, 3)（同样的时刻）"""

    def __init__(self, ankle_low, toe_low):
        self.low = np.array([ankle_low, toe_low]); self.reset()

    def reset(self):
        self.t = None; self.e = self.w = None

    def __call__(self, t, P):
        P = np.asarray(P, np.float64); one = P.ndim == 2; P = P[None] if one else P; h = body_origin(P)[:, None, :2]; f = np.stack((P[:, ANK], P[:, TOE]), 2); x = np.concatenate((f[..., :2], np.broadcast_to(h[:, :, None], (len(P), 2, 1, 2))), 2)       # x (B, 脚, 踝/脚尖/身体, xy)
        if self.t is None:
            self.v = np.zeros_like(x); self.e = np.zeros((len(P), 2, 2)); self.w = np.zeros((len(P), 2))
        elif t - self.t > GAP_S:                                                  # 断过：速度重新量，挪的量照常放掉
            self.v[:] = 0; self.e *= np.exp(-(t - self.t) / RELEASE_S)
        elif t > self.t:
            dt = t - self.t; d = x - self.x; self.v += (1 - np.exp(-dt / SPEED_S)) * (d / dt - self.v); s = np.linalg.norm(self.v, axis=-1); ramp = lambda y, lim: np.clip((y - lim[0]) / (lim[1] - lim[0]), 0, 1)
            w = (1 - ramp(f[..., 2] - self.low, LOW_Z)).prod(-1) * (1 - ramp(s[..., :2].min(-1) / np.maximum(s[..., 2], STILL), SLOWER)); e = (self.e - w[..., None] * d[:, :, 0]) * np.exp(-(1 - w) * dt / RELEASE_S)[..., None]
            self.e = e * np.minimum(1, MOST / np.maximum(np.linalg.norm(e, axis=-1, keepdims=True), 1e-9)); self.w = w
        self.t, self.x = t, x; Q = shift(P, self.e); return Q[0] if one else Q


def hold_all(t, P, low):
    """一整段（离线）：P (T, 17, 3) 或 (B, T, 17, 3)，low 是站着时踝的高度。和逐样本算的完全一样"""
    P = np.asarray(P); one = P.ndim == 3; X = P[None] if one else P; h = FootHold(*levels(X[0], low)); Q = np.stack([h(float(t[i]), X[:, i]) for i in range(len(t))], 1); return Q[0] if one else Q
