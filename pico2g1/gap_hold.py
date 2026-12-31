"""PICO 断流时的处理：断流期间不用网络盲猜的结果，顺着断流前的速度减速停住；恢复后在 blend 拍内平滑接回网络的输出。

放在腿部保护和手腕解算之后、进缓冲区之前，每 20 ms 调一次 step(q, age)：q (36,) 是这一拍的完整姿态，age 是最新样本有多旧（秒）。
没断流、也不在接回过程中时原样返回，不加任何延时和滤波。
"""
import numpy as np


def qmul(a, b):
    w, x, y, z = a; W, X, Y, Z = b
    return np.array([w * W - x * X - y * Y - z * Z, w * X + x * W + y * Z - z * Y, w * Y - x * Z + y * W + z * X, w * Z + x * Y - y * X + z * W])


def rel(a, b):
    """从 b 转到 a 的旋转向量（世界系）"""
    d = qmul(a, b * np.array([1, -1, -1, -1])); d = d if d[0] >= 0 else -d; s = np.linalg.norm(d[1:])
    return d[1:] * (2 * np.arctan2(s, d[0]) / s if s > 1e-9 else 2.0)


def turn(q, r):
    t = np.linalg.norm(r); d = np.r_[np.cos(t / 2), r * (np.sin(t / 2) / t if t > 1e-9 else .5)]; o = qmul(d, q)
    return o / np.linalg.norm(o)


def diff(a, b):
    return np.r_[a[:3] - b[:3], rel(a[3:7], b[3:7]), a[7:] - b[7:]]


def add(q, d):
    return np.r_[q[:3] + d[:3], turn(q[3:7], d[3:6]), q[7:] + d[6:]]


class GapHold:
    def __init__(self, limit_s=0.050, decay=0.85, blend=5):
        self.limit, self.decay, self.blend = limit_s, decay, blend; self.reset()

    def reset(self):
        self.out = self.vel = self.off = None; self.k = 0; self.in_gap = False

    def step(self, q, age):
        q = np.asarray(q, float)
        if self.out is None:
            self.out, self.vel = q.copy(), np.zeros(35); return q
        if age > self.limit:
            self.vel = self.vel * self.decay; o = add(self.out, self.vel); self.in_gap = True; self.off = None
        else:
            if self.in_gap:                                                # 恢复的第一拍：记下“减速停住的位置”和网络的差，之后逐拍减到 0
                self.off = diff(add(self.out, self.vel * self.decay), q); self.k = 0; self.in_gap = False
            if self.off is not None:
                self.k += 1; u = self.k / (self.blend + 1); w = 1 - u * u * (3 - 2 * u); o = add(q, w * self.off)
                if self.k >= self.blend:
                    self.off = None
            else:
                o = q.copy()
            self.vel = diff(o, self.out)
        self.out = o
        return o


def run(q, age, **kw):
    """整段回放：q (N, 36)，age (N,) 秒 → (N, 36)"""
    g = GapHold(**kw)
    return np.stack([g.step(a, b) for a, b in zip(q, age)])
