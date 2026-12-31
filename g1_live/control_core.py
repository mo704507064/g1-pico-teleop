"""控制这一侧：机器人状态 + 参考 → 策略 → 29 个电机的目标角；状态机和保护都在这里。自己不看时钟，实机和仿真同一份代码。

    step(now, state, frames, want) → Command
    state：State（关节角、角速度、身体朝向 wxyz、机体系角速度、时刻）；frames：这一拍新到的参考 [(拍号 k, q (36,), 状态)]；want：按键要求的模式

模式
    damp    阻尼：kp = 0，只留 kd，机器人慢慢软下去。启动时、按 B、任何保护触发都进这里
    stand   慢慢走到站立姿态并保持（机器人必须吊着或扶着：这时没有平衡控制）
    follow  策略控制

保护（任何一条都进阻尼，并且要重新按键才能出来）
    状态太旧、策略给出坏值、关节角速度离谱、身体倾斜或高度和参考差太多（和训练里判定“摔了”的标准相同）、连续几拍超时
目标角不按关节限位截断：策略靠“目标越过限位”来出力矩（整段录制里踝关节的目标最多越过 92°），截断会让它站不稳；力矩上限由电机自己保证。
参考断了（动作进程卡住或退出）：先用已有的帧往前走，用完后减速停住，0.5 秒后慢慢回到站立，不摔。
"""
import json
import os
from collections import deque

import numpy as np

from pico2g1.gap_hold import add, diff

from .motion_core import Place, qmul, smooth, yaw_of

STATE_MAX_AGE = 0.040                                                           # 秒：机器人状态旧过这么多就停
TILT = np.cos(np.radians(50.0)); TILT_HOLD = 3                                   # 身体竖直方向和参考的夹角超过 50°，连续 3 拍（60 ms）
QD_MAX = 60.0                                                                   # rad/s：G1 最快的关节额定 37，超过这么多说明读数坏了
LATE_TICKS = 5                                                                  # 连续几拍没赶上
LOST_S = 0.5                                                                    # 参考断了这么久就慢慢回站立
STAND_S = 3.0                                                                   # 进入 stand 时用几秒走到站立姿态


DAMP_KD = 3.0                                                                   # 阻尼时每个关节的 kd 至少这么大（宇树 G1 控制器 Passive 状态的值）


class State:
    __slots__ = ("t", "q", "qd", "quat", "omega", "tau")

    def __init__(self, t, q, qd, quat, omega, tau=None):
        self.t, self.q, self.qd, self.quat, self.omega, self.tau = t, np.asarray(q, float), np.asarray(qd, float), np.asarray(quat, float), np.asarray(omega, float), tau


class Command:
    __slots__ = ("q", "kp", "kd", "mode", "why", "action")

    def __init__(self, q, kp, kd, mode, why="", action=None):
        self.q, self.kp, self.kd, self.mode, self.why, self.action = q, kp, kd, mode, why, action


def inv_rotate(q, v):
    """世界系的 v 转到机体系：R(q)ᵀ v"""
    w, u = q[0], -q[1:]; return v + 2 * np.cross(u, np.cross(u, v) + w * v)


class Reference:
    """参考轨迹：拍号 k → 姿态。缺帧时怎么走也在这里定"""

    def __init__(self, keep=64):
        self.F, self.keep, self.newest, self.stand, self.state = {}, keep, None, None, "wait"; self.vel = np.zeros(35); self.lost = 0; self.made = set()

    def put(self, k, q, state):
        if state == "paused" and self.stand is None:
            self.stand = np.asarray(q, float).copy()
        if self.newest is not None and k <= self.newest and k not in self.made:
            return                                                              # 迟到的：那一拍已经过去
        if self.made and self.newest is not None and k > self.newest:            # 断过、自己补过帧：水平位置和朝向接到现在的参考上，免得跳
            last = self.F[self.newest]; p = Place(); p.set(q, last); self.shift = p; self.blend = 0.0; self.start = last.copy()
        self.state = state; self.raw = (k, np.asarray(q, float)); q = np.asarray(q, float)
        if getattr(self, "shift", None) is not None:
            q = self.shift(q)
            if self.blend < 1.0:
                self.blend = min(1.0, self.blend + 0.02); d = diff(self.start, q); d[:2] = 0; q = add(q, (1 - smooth(self.blend)) * d)
        self._set(k, q); self.made = set(); self.lost = 0

    def _set(self, k, q):
        if self.newest is not None and k > self.newest + 1:                      # 中间缺的帧：按两头插出来
            a = self.F[self.newest]; d = diff(q, a); n = k - self.newest
            for j in range(1, min(n, self.keep)):
                self.F[k - n + j] = add(a, d * j / n)
        if self.newest is not None:
            self.vel = diff(q, self.F.get(k - 1, q))
        self.F[k] = q; self.newest = k
        for j in [j for j in self.F if j < k - self.keep]:
            del self.F[j]

    def fill(self, k):
        """保证到第 k 拍都有帧：没有就减速停住，久了回站立"""
        while self.newest is not None and self.newest < k:
            self.lost += 1; a = self.F[self.newest]; self.vel = self.vel * 0.85; q = add(a, self.vel)
            if self.lost * 0.02 > LOST_S and self.stand is not None:
                p = Place(); p.set(self.stand, q); d = diff(p(self.stand), q); d[:2] = 0; q = add(q, d * 0.04)
            n = self.newest + 1; self.F[n] = q; self.newest = n; self.made.add(n)

    def window(self, f, n):
        lo = min(self.F); return np.stack([self.F[max(j, lo)] if j <= self.newest else self.F[self.newest] for j in range(f, f + n)])


class ControlCore:
    def __init__(self, models, buffer_ms=75, threads=1):
        import onnxruntime as ort
        o = ort.SessionOptions(); o.intra_op_num_threads = threads; o.inter_op_num_threads = 1; self.net = ort.InferenceSession(os.path.join(models, "policy.onnx"), o, providers=["CPUExecutionProvider"]); c = self.c = json.load(open(os.path.join(models, "policy.json")))
        self.q0, self.scale, self.kp, self.kd, self.effort, self.lo, self.hi = (np.array(c[k], float) for k in ("default", "action_scale", "kp", "kd", "effort", "lower", "upper")); self.J, self.H = len(self.q0), c["hist"]
        self.set_buffer(buffer_ms); self.ref = Reference(); self.mode, self.why = "damp", "刚启动"; self.zero = np.zeros(self.J); self.soft = np.maximum(self.kd, DAMP_KD); self.late = 0; self.tilt = 0; self.ms = 0.0; self.warm()

    def set_buffer(self, ms):
        """75 = 60 ms 前瞻 + 15 ms 容错；55、35、15 只缩短前瞻，15 ms 容错都在"""
        assert ms in (75, 55, 35, 15), ms; self.W = (int(ms) + 5) // 20

    def warm(self):
        f = dict(proprio=np.zeros(self.H * (3 * self.J + 6), np.float32), root_quat_hist=np.tile(np.array([1, 0, 0, 0] * 2, np.float32), self.H), ref_joint_pos=np.zeros(5 * self.J, np.float32), ref_root=np.tile(np.array([0, 0, .8, 1, 0, 0, 0], np.float32), 5), known=np.array([4], np.int64))
        for _ in range(20):
            self.net.run(None, f)

    # ---- 模式 ----
    def damp(self, why):
        if self.mode != "damp":
            self.why = why
        self.mode = "damp"

    def request(self, want, state, k):
        """按键要求换模式。返回说明（没换成时说为什么）"""
        if want == "damp":
            was = self.mode; self.damp("按键"); return "" if was == "damp" else "阻尼"
        if want == "stand":
            if self.mode == "stand":
                return ""                                                        # 已经在站立：不重新开始（按 A + B 时 A 总是先按下）
            if self.mode == "follow":
                return "正在跟随：要停就按 B"
            self.mode, self.n, self.start = "stand", 0, state.q.copy(); return "慢慢走到站立姿态"
        if want == "follow":
            if self.mode != "stand" or self.n * 0.02 < STAND_S:
                return "要先进站立，等它走到位"
            if self.ref.newest is None or self.ref.state not in ("paused", "live") or self.ref.made:
                return "没有收到参考动作：先标定"
            if self._up(state.quat)[2] < np.cos(np.radians(25)):
                return "机器人没竖直：先扶正"
            self._begin(state, k); self.mode = "follow"; return "开始跟随"
        return ""

    def _up(self, quat):
        return -inv_rotate(quat, np.array([0, 0, -1.0]))

    def _begin(self, s, k):
        f = k - self.W; self.ref.fill(k); r = self.ref.window(f, 1)[0]; a = yaw_of(r[3:7]) - yaw_of(s.quat); self.turn = np.array([np.cos(a / 2), 0, 0, np.sin(a / 2)]); self.last = np.zeros(self.J); x = self._proprio(s); self.hist = deque([x] * self.H, self.H); y = np.r_[qmul(self.turn, s.quat), r[3:7]]; self.qh = deque([y] * self.H, self.H); self.tilt = 0; self.late = 0

    def _proprio(self, s):
        return np.concatenate([s.q - self.q0, s.qd, s.omega, inv_rotate(s.quat, np.array([0, 0, -1.0])), self.last])

    # ---- 每拍 ----
    def step(self, now, k, state, frames=(), want=None, late=False):
        """now 秒；k 这一拍的拍号（参考的第 k 帧 = 第 k 拍 − 15 ms 的真人）；late：上一拍没赶上"""
        import time
        for f in frames:
            self.ref.put(*f)
        note = ""
        if state is None or now - state.t > STATE_MAX_AGE or not all(np.isfinite(x).all() for x in (state.q, state.qd, state.quat, state.omega)):
            self.damp("机器人状态没有更新" if state is None or now - state.t > STATE_MAX_AGE else "机器人状态里有坏值")
        if state is not None and want:
            note = self.request(want, state, k)
        if self.mode == "damp" or state is None:
            return Command(state.q.copy() if state is not None else self.q0.copy(), self.zero, self.soft, "damp", self.why), note
        if np.abs(state.qd).max() > QD_MAX:
            self.damp(f"关节转得太快（{np.abs(state.qd).max():.0f} rad/s）"); return Command(state.q.copy(), self.zero, self.soft, "damp", self.why), note
        if self.mode == "stand":
            self.n += 1; goal = self.ref.stand[7:] if self.ref.stand is not None else self.q0; return Command(self.start + (goal - self.start) * smooth(self.n * 0.02 / STAND_S), self.kp, self.kd, "stand"), note
        # follow
        self.late = self.late + 1 if late else 0
        if self.late >= LATE_TICKS:
            self.damp("连续几拍没算完"); return Command(state.q.copy(), self.zero, self.soft, "damp", self.why), note
        f = k - self.W; real = max([j for j in self.ref.F if j not in self.ref.made] or [f]); known = int(np.clip(real - f, 1, self.W)); self.ref.fill(k); known = self.W if self.ref.made and real - f < 1 else known
        R = self.ref.window(f, 5); up = self._up(state.quat); ur = self._up(R[0][3:7]); self.tilt = self.tilt + 1 if float(up @ ur) < TILT and abs(up[2] - ur[2]) > 0.3 else 0
        if self.tilt >= TILT_HOLD:
            self.damp("身体倾斜和参考差太多：要摔了"); return Command(state.q.copy(), self.zero, self.soft, "damp", self.why), note
        self.hist.append(self._proprio(state)); self.qh.append(np.r_[qmul(self.turn, state.quat), R[0][3:7]]); t = time.perf_counter()
        a = self.net.run(None, dict(proprio=np.concatenate(self.hist).astype(np.float32), root_quat_hist=np.concatenate(self.qh).astype(np.float32), ref_joint_pos=R[:, 7:].reshape(-1).astype(np.float32), ref_root=R[:, :7].reshape(-1).astype(np.float32), known=np.array([known], np.int64)))[0].astype(float); self.ms = 1000 * (time.perf_counter() - t); self.known = known
        if not np.isfinite(a).all() or np.abs(a).max() > 50:
            self.damp("策略给出坏值"); return Command(state.q.copy(), self.zero, self.soft, "damp", self.why), note
        self.last = a; return Command(self.q0 + self.scale * a, self.kp, self.kd, "follow", action=a), note
