"""动作这一侧：PICO 的样本 → 踩着的脚不动 → 重定向网络 → 腿部保护、最小步宽、手腕、断流处理、手部保护 → 每 20 ms 一帧参考。

全部按传进来的时刻计算，自己不看时钟；实机、回放、仿真用的是同一份代码。
    core.add(t, body_pose)      来一个 PICO 样本：t 是换到本机时钟上的采样时刻（秒），body_pose (24, 7) 是 SDK 原样
    core.calibrate()            用最近几秒站直不动的样本标定（腿长、脚、地面高度）
    core.live(True / False)     开始 / 暂停跟随。暂停时参考慢慢回到站立，开始时慢慢接到真人
    core.tick(now)              → Frame：now − 15 ms 那一刻的参考
步骤和离线工具 tools/compare_mimiclite_gmr_vs_net.py 相同（tests/test_g1_live.py 逐拍对过）。
"""
import json
import os
from collections import deque

import numpy as np

from pico2g1 import rotonet as RN
from pico2g1.foot_hold import FootHold, levels
from pico2g1.gap_hold import GapHold, add, diff
from pico2g1.hand_guard import HandGuard
from pico2g1.leg_guard import LegGuard, points_at
from pico2g1.step_guard import StepGuard
from pico2g1.wrist import WristSolver, pico_hand_rotations

NAMES = ["Pelvis", "Left_Hip", "Right_Hip", "Spine1", "Left_Knee", "Right_Knee", "Spine2", "Left_Ankle", "Right_Ankle", "Spine3", "Left_Foot", "Right_Foot", "Neck", "Left_Collar", "Right_Collar", "Head", "Left_Shoulder", "Right_Shoulder",
         "Left_Elbow", "Right_Elbow", "Left_Wrist", "Right_Wrist", "Left_Hand", "Right_Hand"]
STEP = 0.02; KEEP = 60                                                            # 每拍 20 ms；保留最近多少个样本
GAP_S = 0.050                                                                   # 最新样本旧过这么多算断流（和 gap_hold 的默认相同）
LONG_GAP_S = 0.30                                                               # 断这么久以后，恢复时重新对齐水平位置和朝向，不追过去
SLEEP_S = 5.0                                                                   # 跟随中断这么久：回站立并停止跟随，要人重新按 X
FLOOR_TOL = 0.05                                                                # 开始跟随时，站着的脚和标定时的高度最多差这么多（米）
MERGE_S = 1.0                                                                   # 开始、暂停、长断流恢复时，用这么久平滑过渡


def smooth(u):
    u = min(max(u, 0.0), 1.0); return u * u * (3 - 2 * u)


def yaw_of(q):
    return np.arctan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))


def qmul(a, b):
    w, x, y, z = a; W, X, Y, Z = b; return np.array([w * W - x * X - y * Y - z * Z, w * X + x * W + y * Z - z * Y, w * Y - x * Z + y * W + z * X, w * Z + x * Y - y * X + z * W])


class Place:
    """水平平移 + 绕竖直轴转：把真人那边的世界系接到当前参考上"""

    def __init__(self):
        self.yaw, self.xy = 0.0, np.zeros(2)

    def set(self, src, dst):
        """让 src (36,) 变换后的水平位置和朝向等于 dst"""
        self.yaw = yaw_of(dst[3:7]) - yaw_of(src[3:7]); self.xy = dst[:2] - self.rot(src[:2])

    def rot(self, v):
        c, s = np.cos(self.yaw), np.sin(self.yaw); return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])

    def __call__(self, q):
        o = q.copy(); o[:2] = self.rot(q[:2]) + self.xy; o[3:7] = qmul(np.array([np.cos(self.yaw / 2), 0, 0, np.sin(self.yaw / 2)]), q[3:7]); return o


class Samples:
    """样本的环形缓冲，连同逐样本更新的朝向（rotonet.stable_heading 的在线写法）"""

    def __init__(self, stable):
        self.stable = stable; self.t, self.raw, self.P, self.psi = deque(maxlen=KEEP), deque(maxlen=KEEP), deque(maxlen=KEEP), deque(maxlen=KEEP); self.th = None

    def add(self, t, raw, P):
        th = float(RN.heading(P))
        if not self.stable or not self.psi:
            psi = th
        else:
            dt = max(t - self.t[-1], 1e-4); w = float(RN.heading_weight(P)); cap = RN.HEADING_RATE * dt; wrap = lambda a: (a + np.pi) % (2 * np.pi) - np.pi
            x = self.psi[-1] + w * float(np.clip(wrap(th - self.th), -cap, cap)); rec = w * RN.HEADING_RECOVER * dt; psi = x + float(np.clip(wrap(th - x), -rec, rec))
        self.th = th; self.t.append(t); self.raw.append(raw); self.P.append(P); self.psi.append(psi)


class Frame:
    __slots__ = ("t", "q", "age", "state", "info")

    def __init__(self, t, q, age, state, info):
        self.t, self.q, self.age, self.state, self.info = t, q, age, state, info       # state：wait 没数据 / uncal 没标定 / paused / live


class MotionCore:
    def __init__(self, models, body_xml, guard_xml, names=NAMES, threads=1, cross=False, hold=True):
        import mujoco
        import onnxruntime as ort
        o = ort.SessionOptions(); o.intra_op_num_threads = threads; o.inter_op_num_threads = 1; self.net = ort.InferenceSession(os.path.join(models, "retarget.onnx"), o, providers=["CPUExecutionProvider"]); self.ck = json.load(open(os.path.join(models, "retarget.json")))
        self.m = mujoco.MjModel.from_xml_path(body_xml); self.d = mujoco.MjData(self.m); self.mj = mujoco; self.ank = [b for b in range(self.m.nbody) if "ankle_roll" in self.m.body(b).name]
        self.names, self.k_len, self.NP, self.z_tgt = list(names), float(self.ck["k_len"]), int(self.ck["n_prev"]), float(self.ck["z_stand"])
        self.leg_guard, self.step_guard, self.hand_guard, self.wrist = LegGuard(self.m), StepGuard(self.m), HandGuard(mujoco.MjModel.from_xml_path(guard_xml)), WristSolver(self.m); self.gap = GapHold(limit_s=GAP_S); self.place = Place(); self.hold, self.foot_hold = hold, None; self.cross = cross      # cross：不用最小步宽，脚可以交叉（要 T10 以后的策略，它自己会躲开另一条腿）
        self.history = deque(maxlen=int(8 * 95)); self.s = Samples(self.ck.get("heading") == "stable"); self.cal = None; self.on = False; self.ref = None; self.lost = 0.0; self.merge = 1.0; self.forget()

    # ---- 网络 ----
    def forget(self):
        """忘掉已定下的帧（长断流之后、重新开始时）"""
        self.prev = []; self.leg_guard.reset(); self.step_guard.reset(); self.hand_guard.reset(); self.wrist.reset()

    def _feet(self, q):
        self.d.qpos[:] = q; self.mj.mj_kinematics(self.m, self.d); return self.d.xpos[self.ank].copy()

    def _anchor(self, q_prev, q, k=0.05, v_th=0.04, h=0.025):
        """支撑脚定根（train_rotonet.make_anchor）"""
        a, b = self._feet(q_prev), self._feet(q); d = a[:, :2] - b[:, :2]; sig = lambda x: 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30))); w = sig((self.z_tgt + h - b[:, 2]) / 0.008) * sig((v_th - np.linalg.norm(d, axis=1) / STEP) / 0.01); W = w.sum()
        if W > 1e-3:
            q = q.copy(); q[:2] += (1.0 - k) * (w[:, None] * d).sum(0) / W * min(1.0, W)
        return q

    def _infer(self, s, now, prev, ground):
        """一拍网络：now 时已到达的样本 s → 已定根的 (36,)"""
        n = len(s.t); i = np.maximum(n - 1 - np.arange(44), 0); t = np.array(s.t); age = now - t[i][None]; sel = np.take_along_axis(i[None], RN.pick_inputs(age, np.ones_like(age, bool)), 1)[0]
        P = np.stack([s.P[j] for j in sel])[None]; X, fr = RN.window_features(P, now - t[sel][None], np.array([ground]), np.array([self.cal["leg"]]), self.ck["feat"], yaw=np.array([s.psi[sel[-1]]]))
        pf = RN.prev_features([prev[max(len(prev) - 1 - j, 0)][None] for j in range(self.NP)], fr, self.k_len) if prev else np.zeros((1, self.NP * RN.N_OUT + 1))
        q = RN.decode_output(self.net.run(None, {"x": np.concatenate([X, pf], 1).astype(np.float32)})[0], fr, self.k_len)[0]
        return self._anchor(prev[-1], q) if prev else q

    # ---- 标定 ----
    def still(self, seconds=3.0):
        """最近这几秒站直不动吗：样本够、髋和手腕几乎没动、腿是直的。返回 (是否, 原因)"""
        H = [h for h in self.history if h[0] > (self.history[-1][0] if self.history else 0) - seconds]
        if len(H) < 60 * seconds:
            return False, "数据不够"
        P = np.stack([h[2] for h in H]); move = max(float(np.ptp(P[:, RN.A[n]], axis=0).max()) for n in ("pelvis", "l_ankle", "r_ankle", "l_wri", "r_wri")); leg = float(np.median(RN.leg_length(P))); hip = float(np.median(RN.body_origin(P)[:, 2] - np.minimum(P[:, RN.A["l_ankle"], 2], P[:, RN.A["r_ankle"], 2])))
        return (False, f"动了 {100 * move:.0f} cm") if move > 0.06 else (False, "腿没站直") if hip < 0.93 * leg else (True, "")

    def calibrate(self, seconds=5.0, force=False):
        """站直不动时调用。返回 (成功, 说明)"""
        ok, why = self.still(min(seconds, 3.0))
        if not ok and not force:
            return False, "站直不动几秒再标定：" + why
        t1 = self.history[-1][0]; H = [h for h in self.history if h[0] > t1 - seconds]; P = np.stack([h[2] for h in H]); c = RN.calibrate_feet(P); P = RN.apply_foot_calibration(P, c); cal = dict(foot=c, leg=float(np.median(RN.leg_length(P)))); g0 = RN.ground_height(P)
        cal["low"] = float(np.median(P[:, [RN.A["l_ankle"], RN.A["r_ankle"]], 2].min(1))); self.cal = cal; s0 = [(h[0], h[1], p) for h, p in zip(H, P)]; ticks = np.arange(s0[0][0] + 0.55, t1, STEP)[-160:]

        def stand(ground):
            s, prev, k = Samples(self.s.stable), [], 0
            for now in ticks:
                while k < len(s0) and s0[k][0] <= now - 0.004:
                    s.add(*s0[k]); k += 1
                prev.append(self._infer(s, now, prev, ground))
            return np.array(prev[50:])
        foot = lambda Q: float(np.median([self._feet(q)[:, 2] for q in Q[::4]])); Q0 = stand(g0); f0 = foot(Q0); g1 = g0 - 0.02; Q1 = stand(g1); f1 = foot(Q1)
        for _ in range(8):                                                       # 割线法：调“站立时脚踝的高度”，直到机器人站立时脚的高度等于训练数据里的
            if abs(f1 - self.z_tgt) < 5e-4 or abs(f1 - f0) < 1e-6:
                break
            g2 = float(np.clip(g1 + (self.z_tgt - f1) * (g1 - g0) / (f1 - f0), g1 - 0.03, g1 + 0.03)); g0, f0, g1 = g1, f1, g2; Q1 = stand(g1); f1 = foot(Q1)
        cal.update(ground=g1, shift=self.z_tgt - f1 if abs(f1 - self.z_tgt) > 0.002 else 0.0); q = np.median(Q1, axis=0); q[3:7] /= np.linalg.norm(q[3:7]); q[2] += cal["shift"]; q[:2] = 0; q[3:7] = qmul(np.array([np.cos(-yaw_of(q[3:7]) / 2), 0, 0, np.sin(-yaw_of(q[3:7]) / 2)]), q[3:7])
        a, _ = self.wrist.solve(q, *self._hands(H[-1][1], yaw_of(np.median(Q1, axis=0)[3:7]))); self.wrist.reset(); self.stand = self.hand_guard.step(a); self.hand_guard.reset(); self.ref = self.stand.copy() if self.ref is None else self.ref
        s = Samples(self.s.stable); self.foot_hold = FootHold(*levels(P, cal["low"])) if self.hold else None                 # PICO 里踩着的脚会被身体拖着滑，先还原（pico2g1/foot_hold.py）
        for h in list(self.history)[-KEEP:]:
            s.add(h[0], h[1], self._points(h[0], h[2]))
        self.s = s; self.on = False; self.forget(); return True, f"腿长 {100 * cal['leg']:.1f} cm，机器人站立时脚高 {1000 * f1:.1f} mm（目标 {1000 * self.z_tgt:.1f}）"

    def _hands(self, raw, yaw=0.0):
        R = pico_hand_rotations(raw, self.names); c, s = np.cos(-yaw), np.sin(-yaw); Z = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]]); return Z @ R["left"], Z @ R["right"]

    # ---- 每拍 ----
    def add(self, t, body_pose):
        raw = np.asarray(body_pose, np.float64)
        if raw.shape != (24, 7) or not np.isfinite(raw).all() or np.abs(raw[:, :3]).max() > 50 or (self.history and t <= self.history[-1][0]):
            return False
        P = RN.pico_anat((raw[None, :, :3] @ np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]]).T), self.names)[0]; self.history.append((t, raw, P))
        if self.cal is not None:
            self.s.add(t, raw, self._points(t, P))
        return True

    def _points(self, t, P):
        """一个样本的人体点：脚按标定修正，踩着的脚不让滑"""
        P = RN.apply_foot_calibration(P[None], self.cal["foot"])[0]; return self.foot_hold(t, P) if self.hold else P

    def live(self, on):
        self.why = ""
        if on and (self.cal is None or not self.s.t):
            self.why = "还没标定"; return False
        if on:                                                                   # 头显睡过、重新定过位，地面高度会变：站着的那只脚应当还在标定时的高度
            low = float(np.median([min(p[RN.A["l_ankle"], 2], p[RN.A["r_ankle"], 2]) for p in list(self.s.P)[-30:]])) - self.cal["low"]
            if abs(low) > FLOOR_TOL:
                self.why = f"脚的高度和标定时差 {100 * low:+.0f} cm：站直，按 Y 重新标定"; return False
        if on != self.on:
            self.on = on; self.lost = 0.0; self.merge = 0.0; self.start = self.ref.copy()
            if on:
                self.forget(); self.gap.reset(); self.fresh = True
        return True

    def _human(self, now):
        """真人这一刻的机器人姿态（真人那边的世界系），断流时是减速停住的那个"""
        t = np.array(self.s.t); age = now - t[-1]
        q = self._infer(self.s, now, self.prev, self.cal["ground"]); self.prev = (self.prev + [q])[-self.NP:]; q = q.copy(); q[2] += self.cal["shift"]; at = now - RN.COMMIT_S
        k = max(int(np.searchsorted(t, at, side="right")) - 1, 0); P = np.stack([self.s.P[k], self.s.P[min(k + 1, len(t) - 1)]])             # 只取 at 前后两个样本
        q = self.leg_guard.step(q, points_at(t[k:k + 2], P, at, last=len(t) - 1 - k), self.k_len / self.cal["leg"]); q = q if self.cross else self.step_guard.step(q); R = pico_hand_rotations(self.s.raw[int(np.argmin(np.abs(t - at)))], self.names); q, _ = self.wrist.solve(q, R["left"], R["right"])
        return self.gap.step(q, age), age

    def tick(self, now):
        age = now - self.history[-1][0] if self.history else float("inf"); info = dict(leg=0.0, step=0.0, hand=0.0)
        if self.cal is None:
            return Frame(now - RN.COMMIT_S, None, age, "uncal" if self.history else "wait", info)
        if self.on and age > SLEEP_S:                                            # 断太久（头显睡着、程序切到后台）：不自动接上，要人再按 X
            self.live(False)
        if self.on:
            if self.gap.in_gap and age <= GAP_S and self.lost > LONG_GAP_S:           # 断了很久才恢复：网络从头开始，水平位置和朝向接到现在的参考上
                self.forget(); self.gap.reset(); self.fresh = True; self.merge = 0.0; self.start = self.ref.copy()
            h, _ = self._human(now); self.lost = age if age > GAP_S else 0.0
            if self.fresh:
                self.place.set(h, self.ref); self.fresh = False
            h = self.place(h)
        else:
            h = self.stand.copy(); p = Place(); p.set(h, self.ref); h = p(h)
        self.merge = min(1.0, self.merge + STEP / MERGE_S); w = smooth(self.merge)
        q = h if w >= 1.0 else self._between(h, w); g = self.hand_guard.step(q); info.update(leg=float(self.leg_guard.active), step=float(self.step_guard.active), hand=float(self.hand_guard.active)); self.ref = q; return Frame(now - RN.COMMIT_S, g, age, "live" if self.on else "paused", info)

    def _between(self, h, w):
        """过渡：从开始那一刻的参考走到 h。水平位置和朝向已经对齐，只有姿态和高度在变"""
        d = diff(self.start, h); d[:2] = 0; return add(h, (1 - w) * d)
