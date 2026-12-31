"""最小步宽：两只脚左右太近时，两条腿一起稍微外张，免得一只脚往前摆的时候绊到另一条腿。

真人的腿可以擦着过去，G1 的脚宽、腿粗，过不去。2026-12-27 测试里有一段约 1.6 m/s 的小跑，两脚中心左右最近 4.6 cm：T9 在仿真里滞后 20 ms 摔 9/64、25 ms 摔 27/64，全是左脚挂到右小腿；把两腿之间的碰撞关掉就 0/128。加上这个保护：0/32 和 2/32（不加 7/32 和 14/32）。
  - 量两只脚中心在骨盆朝向的左右距离；不到 SLOW（慢动作）～WIDTH（快动作）时两边髋侧摆各外张一样多，踝侧摆反着转同样的角度（鞋底倾斜不变），身体高度跟着改一点（支撑脚的高度不变）。
  - 脚正在靠拢时提前 AHEAD 拍开始张；张开后慢慢收回（RELEASE），走路、跑步时就基本保持不动，不会一步一抖。
  - 蹲到底、跪、躺、一只脚抬得很高时逐渐退出。只用当前拍，不增加延时；一次正运动学 + 几十次加减乘，不用解方程。
  - 只动髋侧摆、踝侧摆和根的高度。
用在腿的保护之后、断流处理之前；输出只发给策略，不喂回网络。每次重新开始遥操作要 reset()。
"""
from math import exp

import mujoco
import numpy as np

WIDTH, SLOW, SPEED, AHEAD, MAX, RELEASE, ALPHA = 0.14, 0.10, (1.5, 3.0), 2.0, 0.21, np.radians(0.05), 0.3     # 快时、慢时的步宽（米）；两脚前后相对速度多少算慢、算快（米/秒）；拍；每条腿最多外张（弧度）；每拍收回多少；两级平滑的系数


def ramp(x, a, b):
    return 0.0 if x <= a else 1.0 if x >= b else (x - a) / (b - a)


class StepGuard:
    def __init__(self, model, width=WIDTH, slow=SLOW, speed=SPEED, ahead=AHEAD, limit=MAX, release=RELEASE, alpha=ALPHA):
        m = self.m = model; self.d = mujoco.MjData(m); self.width, self.slow, self.speed, self.ahead, self.limit, self.release, self.alpha = width, min(slow, width), speed, ahead, limit, release, alpha; j = lambda n: m.joint(n + "_joint").id
        self.foot = [m.body(s + "_ankle_roll_link").id for s in ("left", "right")]; self.hip = [j(s + "_hip_roll") for s in ("left", "right")]; ank = [j(s + "_ankle_roll") for s in ("left", "right")]
        self.ah, self.aa = [int(m.jnt_qposadr[x]) for x in self.hip], [int(m.jnt_qposadr[x]) for x in ank]; self.rh, self.ra = [m.jnt_range[x].tolist() for x in self.hip], [m.jnt_range[x].tolist() for x in ank]; self.reset()

    def reset(self):
        self.last = None; self.v = self.hold = self.a = self.active = 0.0                  # active：这一拍每条腿外张多少（弧度）

    def step(self, q):
        """q (36,) → 修正后的 q（新数组）"""
        d = self.d; out = np.array(q, np.float64); d.qpos[:] = out; mujoco.mj_kinematics(self.m, d); w, x, y, z = out[3:7].tolist(); (lx, ly, lz), (rx, ry, rz) = d.xpos[self.foot].tolist(); c, s = 1 - 2 * (y * y + z * z), 2 * (w * z + x * y); n = (c * c + s * s) ** 0.5
        if n < 1e-6:                                                             # 骨盆朝正上或正下：没有“左右”
            c, s, n = 1.0, 0.0, 1.0
        nx, ny = -s / n, c / n; gap = (lx - rx) * nx + (ly - ry) * ny; fwd = (lx - rx) * ny - (ly - ry) * nx; close = 0.0
        if self.last is not None:
            close = min(0.0, gap - self.last[0]); self.v = max(50 * abs(fwd - self.last[1]), 0.98 * self.v)   # 两脚前后相对速度：立刻跟上，约 1 秒退掉
        self.last = gap, fwd; width = self.slow + (self.width - self.slow) * ramp(self.v, *self.speed); dz, g = [0.0, 0.0], 0.0
        for i, (px, py, pz), sg in ((0, (lx, ly, lz), 1.0), (1, (rx, ry, rz), -1.0)):  # 髋侧摆转一点，脚往哪走：转轴 × (脚 − 轴心)，外张方向为正
            ax, ay, az = d.xaxis[self.hip[i]].tolist(); ox, oy, oz = d.xanchor[self.hip[i]].tolist(); bx, by, bz = px - ox, py - oy, pz - oz; g += (ay * bz - az * by) * nx + (az * bx - ax * bz) * ny; dz[i] = sg * (ax * by - ay * bx)
        use = ramp(1 - 2 * (x * x + y * y), 0.6, 0.8) * ramp(float(out[2]) - min(lz, rz), 0.45, 0.6) * ramp(-abs(lz - rz), -0.5, -0.35)
        need = min(max((width - gap - self.ahead * close) / max(g, 0.5), 0.0), self.limit) * use; self.hold = max(need, self.hold - self.release, 0.0) if use > 0 else max(self.hold - 4 * self.release, 0.0)
        self.a += self.alpha * (self.hold - self.a); self.active += self.alpha * (self.a - self.active); v = self.active
        if v < 1e-5:
            return out
        for i, sg in ((0, 1.0), (1, -1.0)):
            h, k = self.ah[i], self.aa[i]; out[h] = min(max(out[h] + sg * v, self.rh[i][0]), self.rh[i][1]); out[k] = min(max(out[k] - sg * v, self.ra[i][0]), self.ra[i][1])
        e = 1 / (1 + exp(min(max((lz - rz) / 0.01, -30), 30))); drop = 0.5 * v * v * (float(d.xanchor[self.hip[0]][2]) - min(lz, rz)); out[2] -= v * (e * dz[0] + (1 - e) * dz[1]) + drop; return out


def run(model, Q, **k):
    g = StepGuard(model, **k); o = np.empty_like(np.asarray(Q, float)); act = np.zeros(len(Q))
    for i, q in enumerate(Q):
        o[i] = g.step(q); act[i] = g.active
    return o, act
