"""量真机电机的模型：阶跃响应、刚度、阻尼、干摩擦、延时。机器人必须吊着，脚离地。

    python -m g1_live.measure_motor --models models/ --robot g1 --iface enP8p1s0      每个关节约 12 秒，29 个约 6 分钟；存原始数据，再自己拟合
    python -m g1_live.measure_motor --models models/ --fit 数据.npz                    只拟合已有的数据，不连接机器人
    python -m g1_live.measure_motor --models models/ --self-test                       不连接机器人：用参数已知的假电机检查方法准不准
做法：保持吊着的姿势，一次只动一个关节：0.06 和 0.12 弧度（3.4° 和 6.9°）的台阶各一来一回，再以 0.25 弧度/秒慢慢来回一趟，重复 3 遍。
然后在全身仿真里放同样的指令，找出最像的一组：
    力矩 = 刚度倍数·kp·(滤过的目标 − 角度) − 阻尼倍数·kd·速度 − 干摩擦；目标先晚“延时”毫秒，再过时间常数为“响应”的一阶滤波
这组数用来定训练的随机范围（integration/partymimic/motor_model.py）。部署时发的 kp、kd 不改。
"""
import argparse
import json
import os
import time

import numpy as np

from . import link
from .control_core import DAMP_KD, Command

AMP, HOLD, SPEED, REP = (0.06, 0.12), 0.40, 0.25, 3; DT, SEND = 0.001, 0.02; NAMES = ("延时", "响应", "刚度", "阻尼", "干摩擦")


def cycle():
    """一遍动作：每 20 ms 一个目标偏移（弧度）"""
    n = int(round(HOLD / SEND)); u = [x for a in AMP for x in [a] * n + [0.0] * n]; r = np.arange(SEND, AMP[1] / SPEED + 1e-9, SEND) * SPEED; return np.array(u + list(r) + list(r[::-1]) + list(-r) + list(-r[::-1]) + [0.0] * (n // 2))


class Bench:
    """吊着的全身仿真，1 ms 一步"""

    def __init__(self, c, q0):
        from .robot_sim import SimRobot
        from .run_sim import ASSETS
        self.c, self.q0 = c, np.asarray(q0, float); R = self.R = SimRobot(os.path.join(ASSETS, "g1_train_collision.xml"), c, 0, 0, 0.0); R.m.opt.timestep = DT; R.hang = np.array([0, 0, .85]); self.kp, self.kd = np.array(c["kp"]), np.array(c["kd"]); R.reset(self.q0, (0, 0, .85, 1, 0, 0, 0)); R.apply(self.q0, self.kp, self.kd)
        self.hold(1500); self.s0 = R.d.qpos.copy()

    def hold(self, n):
        for _ in range(n):
            self.step()

    def step(self):
        R = self.R; d = R.d; p, v = d.qpos[:3], d.qvel[:3]; d.xfrc_applied[1, :3] = 3000 * (R.hang - p) - 300 * v + [0, 0, 9.81 * R.weight]; w = d.qvel[3:6]; A = d.xmat[1].reshape(3, 3); d.xfrc_applied[1, 3:] = 300 * np.cross(A[:, 2], [0, 0, 1.0]) - 30 * A @ w; R.mj.mj_step(R.m, d)

    def play(self, j, u, x, tail=0):
        """关节 j 按 u（每 20 ms 一个偏移）动；x = 延时 ms、响应 ms、刚度倍数、阻尼倍数、干摩擦 N·m。返回每毫秒的角度、速度"""
        R, m, d = self.R, self.R.m, self.R.d; D, tau, sk, sd, dry = x; d.qpos[:] = self.s0; d.qvel[:] = 0; kp, kd = self.kp.copy(), self.kd.copy(); kp[j] *= sk; kd[j] *= sd; m.dof_frictionloss[:] = 0; m.dof_frictionloss[R.va[j]] = max(dry, 0); R.apply(self.q0, kp, kd); g = 1 - np.exp(-DT / max(tau * 1e-3, 1e-5))
        N = int(round(len(u) * SEND / DT)) + tail; U = np.repeat(np.r_[u, np.full(tail // 20 + 1, u[-1])], int(round(SEND / DT)))[:N]; t = np.arange(N) - D; cmd = np.interp(np.floor(t) + 0.0, np.arange(N), U, left=0.0) * (1 - (t % 1)) + np.interp(np.floor(t) + 1.0, np.arange(N), U, left=0.0) * (t % 1); s = 0.0; Q, V = np.empty(N), np.empty(N)
        for k in range(N):
            s += g * (cmd[k] - s); d.ctrl[j] = self.q0[j] + s; self.step(); Q[k], V[k] = d.qpos[R.qa[j]], d.qvel[R.va[j]]
        return Q, V


def fit(B, j, u, t, q, v):
    """t（秒，从第一个指令发出算起）、q、v：几遍平均后的测量。返回 (参数, 剩下的角度误差 弧度)"""
    lo, hi, h = np.array([0, 0, .4, .2, 0]), np.array([60, 40, 1.8, 3.0, .12 * B.c["effort"][j]]), np.array([1.0, 1.0, .04, .06, .006 * B.c["effort"][j]]); K = np.arange(int(round(len(u) * SEND / DT))) * DT; ok = (t >= 0) & (t < K[-1])

    def res(x):
        Q, V = B.play(j, u, x); a, b = np.interp(t[ok], K, Q), np.interp(t[ok], K, V); e = a - q[ok]; return np.r_[(e - e.mean()) / .002, (b - v[ok]) / .25] / np.sqrt(ok.sum())
    best = None
    for d0 in (6.0, 18.0, 32.0):
        x = np.array([d0, 3.0, 1.0, 1.0, .004 * B.c["effort"][j]]); r = res(x); lam = 1e-2
        for _ in range(12):
            J = np.stack([(res(np.clip(x + h * e, lo, hi)) - r) / max((np.clip(x + h * e, lo, hi) - x) @ e, 1e-9) if (np.clip(x + h * e, lo, hi) - x) @ e > 0 else (r - res(x - h * e)) / h[i] for i, e in enumerate(np.eye(5))], 1); S = J * h; moved = False
            for _ in range(5):
                y = np.clip(x + h * np.linalg.solve(S.T @ S + lam * np.eye(5) * np.trace(S.T @ S) / 5, -S.T @ r), lo, hi); n = res(y)
                if n @ n < r @ r:
                    moved = np.abs((y - x) / h).max() > .05; x, r, lam = y, n, lam * .3; break
                lam *= 5
            if not moved:
                break
        if best is None or r @ r < best[0]:
            best = (r @ r, x)
    Q, _ = B.play(j, u, best[1]); e = np.interp(t[ok], K, Q) - q[ok]; return best[1], float(np.sqrt(((e - e.mean()) ** 2).mean()))


def average(rec, j, period):
    """rec：时刻、角度、速度 (n, 1 + 29 + 29)，每遍的开头时刻 starts → 按每遍开头对齐后平均，1 ms 一个点"""
    L, starts = rec; t = np.arange(0, period, .001); Q = [np.interp(t, L[:, 0] - s, L[:, 1 + j]) for s in starts]; V = [np.interp(t, L[:, 0] - s, L[:, 30 + j]) for s in starts]; return t, np.mean(Q, 0), np.mean(V, 0)


def fit_file(path, c, out=None):
    z = np.load(path, allow_pickle=False); L, S, q0 = z["log"], z["starts"], z["q0"]; u = cycle(); B = Bench(c, q0); R = []
    print(f"{'关节':<26}{'延时ms':>7}{'响应ms':>7}{'刚度':>7}{'阻尼':>7}{'干摩擦N·m':>9}{'占最大力矩':>8}{'拟合误差°':>8}", flush=True)
    for j in sorted(set(S[:, 0].astype(int))):
        s = S[S[:, 0] == j, 1]; w = L[(L[:, 0] > s.min() - .1) & (L[:, 0] < s.max() + len(u) * SEND + .1)]; t, q, v = average((w, s), j, len(u) * SEND - .01); x, e = fit(B, j, u, t[::4], q[::4], v[::4]); R.append(np.r_[j, x, e]); print(f"{c['joints'][j].replace('_joint', ''):<26}{x[0]:>8.1f}{x[1]:>9.1f}{x[2]:>9.2f}{x[3]:>9.2f}{x[4]:>10.2f}{100 * x[4] / c['effort'][j]:>10.1f}%{np.degrees(e):>10.2f}", flush=True)
    R = np.array(R); f = R[:, 5] / np.array(c["effort"])[R[:, 0].astype(int)]; a = R[:, 1] + R[:, 2]; p = lambda x: "中位 %.2f，5%%–95%% %.2f–%.2f" % (np.median(x), *np.percentile(x, [5, 95]))
    print(f"\n延时 + 响应（毫秒）：{p(a)}，最慢 {c['joints'][int(R[np.argmax(a), 0])]} {a.max():.1f}\n刚度倍数：{p(R[:, 3])}\n阻尼倍数：{p(R[:, 4])}\n干摩擦占最大力矩：{p(f)}", flush=True)
    if out:
        np.savez_compressed(out, table=R, names=np.array(NAMES))
    return R


def self_test(c, joints=(0, 1, 3, 4, 5, 18), seed=0):
    """假电机：参数随机、只有它自己知道，角度和速度加上读数噪声，每 2 ms 读一次"""
    q0 = np.array(c["default"]); B = Bench(c, q0); rng = np.random.default_rng(seed); u = cycle(); E = []; print("假电机的真值 → 量出来的（延时 ms、响应 ms、刚度、阻尼、干摩擦 N·m）", flush=True)
    for j in joints:
        x = np.array([rng.uniform(4, 25), rng.uniform(0, 10), rng.uniform(.75, 1.25), rng.uniform(.6, 1.4), rng.uniform(0, .03) * c["effort"][j]]); Q, V = B.play(j, u, x); t = np.arange(len(Q)) * DT; t2 = np.arange(0, t[-1], .002); q = np.mean([np.interp(t2, t, Q) + .0015 * rng.normal(size=len(t2)) for _ in range(REP)], 0); v = np.mean([np.interp(t2, t, V) + .08 * rng.normal(size=len(t2)) for _ in range(REP)], 0); y, e = fit(B, j, u, t2[::2], q[::2], v[::2]); E.append(np.r_[y[:4] - x[:4], (y[4] - x[4]) / c["effort"][j], y[0] + y[1] - x[0] - x[1]]); print(f"{c['joints'][j]:<26}{np.round(x, 2)} → {np.round(y, 2)}", flush=True)
    E = np.abs(E).max(0); print(f"最大误差：延时 {E[0]:.1f} ms，响应 {E[1]:.1f} ms，两项之和 {E[5]:.1f} ms，刚度 {100 * E[2]:.0f}%，阻尼 {100 * E[3]:.0f}%，干摩擦 {100 * E[4]:.2f}% 的最大力矩", flush=True); return E


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("--models", required=True); ap.add_argument("--robot", choices=("sim", "g1")); ap.add_argument("--iface", default="enP8p1s0"); ap.add_argument("--joints", default="", help="只测这几个，逗号隔开的编号；默认全部 29 个"); ap.add_argument("--out", default="measure_motor.npz"); ap.add_argument("--fit"); ap.add_argument("--self-test", action="store_true"); a = ap.parse_args(); c = json.load(open(os.path.join(a.models, "policy.json")))
    if a.self_test:
        return self_test(c)
    if a.fit:
        return fit_file(a.fit, c, os.path.splitext(a.fit)[0] + "_fit.npz")
    from .run_control import connect
    link.stoppable(); kp, kd, lo, hi = (np.array(c[k]) for k in ("kp", "kd", "lower", "upper")); R = connect(a.robot or "sim", a.iface); soft = Command(None, np.zeros(29), np.maximum(kd, DAMP_KD), "damp"); log, starts, tau = [], [], []; last = [None, 0.0]; done = False; u = cycle(); J = [int(x) for x in a.joints.split(",")] if a.joints else list(range(29)); print(link.realtime(None, 50), flush=True)

    def run(targets, gain=1.0):
        """targets：每 20 ms 一个目标；每 0.5 ms 看一次有没有新读数。返回第一个指令发出的时刻"""
        t0 = time.monotonic(); i = 0; first = None
        while (now := time.monotonic()) - t0 < len(targets) * SEND:
            if i < len(targets) and now >= t0 + i * SEND:
                R.write(Command(targets[i], kp * gain, kd, "hold")); first = first or time.monotonic(); i += 1
            s = R.read()
            if s is not None and s.t != last[1]:
                last[0], last[1] = s, s.t; log.append(np.r_[time.monotonic(), s.q, s.qd]); tau.append(np.zeros(29) if s.tau is None else np.asarray(s.tau, float))
                if abs(s.quat[1]) > 0.35 or abs(s.quat[2]) > 0.35 or np.abs(s.qd).max() > 15:
                    raise RuntimeError("身体歪了或关节转得太快")
            elif now - last[1] > 0.1 and last[0] is not None and now - t0 > 0.2:
                raise RuntimeError("状态没有更新")
            time.sleep(0.0005)
        return first
    try:
        t0 = time.monotonic()
        while last[0] is None and time.monotonic() - t0 < 3:
            last[0] = R.read(); time.sleep(0.01)
        if last[0] is None:
            raise RuntimeError("收不到机器人状态")
        q0 = np.clip(last[0].q.copy(), lo + 0.16, hi - 0.16); print("慢慢用力保持当前姿势…", flush=True)
        for g in np.linspace(0.1, 1, 20):
            run([q0] * 5, g)
        run([q0] * 50)
        for n, j in enumerate(J):
            T = np.repeat(q0[None], len(u), 0); T[:, j] += u
            for _ in range(REP):
                starts.append((j, run(T)))
            print(f"[{n + 1}/{len(J)}] {c['joints'][j]} 测完", flush=True)
        done = True
    except (KeyboardInterrupt, RuntimeError) as e:
        print(f"!! 停止：{e or '按了 Ctrl-C'}", flush=True)
    finally:
        t0 = time.monotonic()
        while time.monotonic() - t0 < 3 and (s := R.read()) is not None:            # 不管怎么结束，都先阻尼 3 秒
            soft.q = s.q; R.write(soft); time.sleep(0.02)
        R.close()
    S = np.array(starts, float).reshape(-1, 2); full = [j for j in J if (S[:, 0] == j).sum() == REP]; S = S[np.isin(S[:, 0], full)]
    if len(S):
        np.savez_compressed(a.out, log=np.array(log), tau=np.array(tau), starts=S, q0=q0, done=done); print(f"\n{'全部测完' if done else '没测完，只存测完的关节'}：{a.out}。机器人已经松劲，可以断电。\n下面拟合，每个关节约半分钟到一分半，不再动机器人；不想等就按 Ctrl-C，把这个文件发回来也行\n", flush=True)
        try:
            fit_file(a.out, c, os.path.splitext(a.out)[0] + "_fit.npz")
        except KeyboardInterrupt:
            print(f"没拟合完，没关系：数据在 {a.out}", flush=True)


if __name__ == "__main__":
    main()
