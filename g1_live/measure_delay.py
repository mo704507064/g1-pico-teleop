"""实测延时：发出指令 → 在读数里看到关节动起来。机器人必须吊着，脚离地。

    python -m g1_live.measure_delay --models models/ --robot sim           接仿真（run_sim 要先开着）
    python -m g1_live.measure_delay --models models/ --robot g1 --iface enP8p1s0
做法：吊着保持当前姿势，逐个关节发 0.1 弧度（约 6°）的小台阶，来回各几次；把几次的速度曲线按发指令的时刻对齐、平均，再和“没有延时时应有的反应”（同样的台阶在仿真里算出来的）比，差多少毫秒就是延时。
量到的是“电机 + 传感器”的总延时。再加上控制程序自己的计算时间，要小于 30 ms（T10 训练时练到 30 ms）。T10 在仿真里总延时 10 / 20 / 30 ms 时，录制的动作、举手走路、小跑和交叉步都做得到；慢跑、交叉步等前六级都过了再试。旧策略 T9 不要跑。
"""
import argparse
import json
import os
import time

import numpy as np

from . import link
from .control_core import DAMP_KD, Command
from .run_control import connect

TEST = (("左踝俯仰", 4), ("右踝俯仰", 10), ("左膝", 3), ("右膝", 9), ("左肘", 18), ("右肘", 25)); STEP = 0.10


GRID = np.arange(-0.08, 0.15, 0.001)


def standard(c, q0, j, sg, models):
    """同样的台阶，在没有延时、没有噪声的仿真里关节速度怎么变（1 ms 一个点）：拿来当标准反应"""
    from .robot_sim import SimRobot
    from .run_sim import ASSETS
    R = SimRobot(os.path.join(ASSETS, "g1_train_collision.xml"), c, 0, 0, 0.0); R.m.opt.timestep = 0.001; R.reset(q0, (0, 0, .85, 1, 0, 0, 0)); R.hang = np.array([0, 0, .85]); kp, kd = np.array(c["kp"]), np.array(c["kd"]); q = q0.copy(); q[j] += STEP if sg < 0 else 0; R.apply(q, kp, kd)
    R.advance(10.0)                                                              # 1 ms 一步，走满 2 秒：先让姿势稳住
    q[j] = q0[j] + (STEP if sg > 0 else 0); R.apply(q, kp, kd); v = [sg * R.d.qvel[R.va[j]]]
    for _ in range(int(GRID[-1] / .001)):
        R.mj.mj_step(R.m, R.d); v.append(sg * R.d.qvel[R.va[j]])
    return np.array(v)


def onset(W, T):
    """W：几次台阶的速度曲线 (n, len(GRID))，按方向翻正、按发指令的时刻对齐；T：标准反应。找让两者最像的平移量（秒）；看不出动作返回 None"""
    v = np.mean(W, 0); v = v - np.median(v[GRID < 0]); t = np.arange(len(T)) * .001; D = np.arange(-0.005, 0.08, 0.0005); e = []; g = []
    for d in D:
        y = np.interp(GRID - d, t, T, left=0.0, right=T[-1]); k = float(y @ v / max(y @ y, 1e-9)); g.append(k); e.append(((v - k * y) ** 2).sum())
    i = int(np.argmin(e)); return float(D[i]) if g[i] > 0.3 and 1 - e[i] / max((v ** 2).sum(), 1e-9) > 0.5 else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("--models", required=True); ap.add_argument("--robot", choices=("sim", "g1"), required=True); ap.add_argument("--iface", default="enP8p1s0"); ap.add_argument("--repeat", type=int, default=6); ap.add_argument("--out", default="measure_delay.npz"); a = ap.parse_args(); link.stoppable()
    c = json.load(open(os.path.join(a.models, "policy.json"))); kp, kd = np.array(c["kp"]), np.array(c["kd"]); lo, hi = np.array(c["lower"]), np.array(c["upper"]); R = connect(a.robot, a.iface); soft = Command(None, np.zeros(29), np.maximum(kd, DAMP_KD), "damp"); log = []; last = [None, 0.0]; done = False
    print(link.realtime(None, 50), flush=True)

    def run(q, seconds, gain=1.0):
        """保持目标 q，每 2 ms 读一次，每 20 ms 重发一次"""
        t0 = time.monotonic(); nxt = t0; first = None
        while (now := time.monotonic()) - t0 < seconds:
            if now >= nxt:
                R.write(Command(q, kp * gain, kd, "hold")); first = first or time.monotonic(); nxt += 0.02
            s = R.read()
            if s is not None and s.t != last[1]:
                last[0], last[1] = s, s.t; log.append(np.r_[time.monotonic(), s.q, s.qd])
                if abs(s.quat[1]) > 0.35 or abs(s.quat[2]) > 0.35 or np.abs(s.qd).max() > 25:
                    raise RuntimeError("身体歪了或关节转得太快")
            elif now - last[1] > 0.1 and last[0] is not None and now - t0 > 0.2:
                raise RuntimeError("状态没有更新")
            time.sleep(0.0005)
        return first
    out = {}
    try:
        t0 = time.monotonic()
        while last[0] is None and time.monotonic() - t0 < 3:
            last[0] = R.read(); time.sleep(0.01)
        if last[0] is None:
            raise RuntimeError("收不到机器人状态")
        q0 = np.clip(last[0].q.copy(), lo + 0.12, hi - 0.12); print("慢慢用力保持当前姿势…", flush=True)
        for g in np.linspace(0.1, 1, 10):
            run(q0, 0.2, g)
        for name, j in TEST:
            W = []; T = [standard(c, q0, j, sg, a.models) for sg in (1, -1)]; T = np.mean(T, 0)
            for i in range(a.repeat):
                for sg in (1, -1):
                    q = q0.copy(); q[j] += STEP if sg > 0 else 0; t = run(q, 0.35); L = np.array([x for x in log if x[0] > t - 0.1]); W.append(sg * np.interp(GRID, L[:, 0] - t, L[:, 30 + j]))
            W = np.array(W); rng = np.random.default_rng(0); d = [y for y in (onset(W[rng.integers(0, len(W), len(W))], T) for _ in range(40)) if y is not None]     # 重复抽样：看结果稳不稳
            out[name] = d; print(f"{name}：" + (f"中位 {1000 * np.median(d):.1f} ms，波动 {1000 * np.percentile(d, 5):.1f}～{1000 * np.percentile(d, 95):.1f} ms（{len(W)} 次台阶）" if len(d) >= 30 else "!! 看不出动作，检查这个关节"), flush=True)
        done = True
    except (KeyboardInterrupt, RuntimeError) as e:
        print(f"!! 停止：{e or '按了 Ctrl-C'}", flush=True)
    finally:
        t0 = time.monotonic()
        while time.monotonic() - t0 < 3 and (s := R.read()) is not None:            # 不管怎么结束，都先阻尼 3 秒
            soft.q = s.q; R.write(soft); time.sleep(0.02)
        R.close()
    md = {n: 1000 * float(np.median(d)) for n, d in out.items() if len(d) >= 30}
    if md:
        m, w = float(np.median(list(md.values()))), max(md, key=md.get); np.savez_compressed(a.out, names=list(md), median_ms=list(md.values())); print(f"\n电机 + 传感器：一般 {m:.1f} ms，最慢的是{w} {md[w]:.1f} ms（测试方法本身的误差约 ±2 ms）\n结论：" + ("!! 没测完，不能用这个结果：先查为什么停" if not done or len(md) < len(TEST) else "可以继续（慢跑、交叉步等 L1–L6 都过了再试）" if md[w] <= 27 else "偏大：只做慢动作，先查原因" if md[w] <= 32 else "!! 太大：不要跟随。先查程序，不行就把训练的延时范围加大重训"))

if __name__ == "__main__":
    main()
