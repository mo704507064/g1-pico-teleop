"""发布链路的时序仿真：比较几种“触发方式 + 时间戳来源 + 容错”下，策略拿到的参考帧有多准、多旧、多常卡住。

只仿真时序，不涉及重定向精度。假设都写在下面的参数里，换成实测值重跑即可：
    python tools/sim_publish_chain.py --period_ms 11.1 --period_jit_ms 1.5 --link_ms 4 --link_jit_ms 3

链路：头显采样（约 90 Hz，间隔有波动）→ 无线到电脑（固定耗时 + 抖动）→ 发布端 → 策略端时钟对齐 → 按时间插值的缓冲区
      → 策略每 20 ms 取“现在 − 容错”时刻的帧。
参考信号是一个关节做 2 Hz、幅度 0.5 rad 的正弦摆动（峰值角速度 6.3 rad/s，相当于快速挥臂）。
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from integration.sim2real.clock import MinOffsetClockAligner  # noqa: E402
from integration.sim2real.pico_gate import SampleGate  # noqa: E402

NS = 1_000_000


def truth(t_ns, freq=2.0, amp=0.5):
    return amp * np.sin(2 * np.pi * freq * np.asarray(t_ns, np.float64) * 1e-9)


def headset(a, rng):
    n = int(a.seconds * 1000 / a.period_ms)
    gaps = np.clip(rng.normal(a.period_ms, a.period_jit_ms, n), 0.5 * a.period_ms, 3 * a.period_ms)
    t_true = (np.cumsum(gaps) * NS).astype(np.int64) + 2_000_000_000
    lat = ((a.link_ms + rng.exponential(a.link_jit_ms, n)) * NS).astype(np.int64)
    arrive = np.maximum.accumulate(t_true + lat)
    raw = t_true + 777_000_000_000                                   # 头显自己的时钟
    return raw, arrive, t_true


def publish(mode, raw, arrive, t_true, a, stamp_source="pico", timer_hz=30.0, work_ms=1.3):
    """返回发布出去的包：(时间戳, 策略端收到的时刻, 内容对应的真实采样时刻)。"""
    out = []
    if mode == "timer":                                             # 固定频率取一次最新帧，时间戳 = 读取时刻，不判重
        step = int(1e9 / timer_hz)
        for t in range(int(arrive[0]) + step, int(arrive[-1]), step):
            j = int(np.searchsorted(arrive, t, side="right")) - 1
            out.append((t, t + int((work_ms + a.send_ms) * NS), t_true[j]))
    else:                                                           # 高频轮询，新样本才发布
        gate = SampleGate(stamp_source)
        step = int(1e9 / a.poll_hz)
        for t in range(int(arrive[0]), int(arrive[-1]), step):
            j = int(np.searchsorted(arrive, t, side="right")) - 1
            if j >= 0 and gate.maybe_new(int(raw[j])):
                s = gate.update(int(raw[j]), t, pose=np.array([j]))
                if s is not None:
                    out.append((s, t + int((work_ms + a.send_ms) * NS), t_true[j]))
    return np.array(out, np.int64)


def policy(pk, tol_ms, tick_ms=20.0):
    """策略端：时钟对齐 + 按时间插值；取不到（比最新样本还新）时重复最新一帧。返回各项统计。"""
    al = MinOffsetClockAligner()
    aligned = np.array([al.align_time(int(s), int(r), i) for i, (s, r, _) in enumerate(pk)], np.int64)
    recv, t_content = pk[:, 1], pk[:, 2]
    val = truth(t_content)
    skip = 300
    c = np.median(aligned[skip:] - t_content[skip:])                 # 时间戳相对真实采样时刻的固定偏移
    ticks = np.arange(recv[skip], recv[-1], int(tick_ms * NS))
    tol = int(tol_ms * NS)
    err, late, age = [], 0, []
    for t in ticks:
        k = int(np.searchsorted(recv, t, side="right"))              # 此刻已收到前 k 包
        ts, vs = aligned[:k], val[:k]
        q = t - tol
        age.append(t - ts[-1])
        if q >= ts[-1]:
            late += 1
            got = vs[-1]
        else:
            i = int(np.searchsorted(ts, q, side="right"))
            w = (q - ts[i - 1]) / max(ts[i] - ts[i - 1], 1)
            got = vs[i - 1] + w * (vs[i] - vs[i - 1])
        err.append(got - truth(q - c))
    err = np.degrees(np.asarray(err)); age = np.asarray(age) / NS
    return dict(rate_hz=1e9 * (len(pk) - 1) / (pk[-1, 1] - pk[0, 1]), rms_deg=float(np.sqrt(np.mean(err ** 2))),
                p99_deg=float(np.percentile(np.abs(err), 99)), late_pct=100.0 * late / len(ticks),
                age_p999_ms=float(np.percentile(age, 99.9)), delay_ms=(c + tol) / NS)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=180.0); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--period_ms", type=float, default=11.1, help="头显采样间隔的均值")
    ap.add_argument("--period_jit_ms", type=float, default=1.5, help="采样间隔的标准差")
    ap.add_argument("--link_ms", type=float, default=4.0, help="头显到电脑的最小耗时")
    ap.add_argument("--link_jit_ms", type=float, default=3.0, help="头显到电脑的耗时抖动（指数分布的均值）")
    ap.add_argument("--poll_hz", type=float, default=500.0); ap.add_argument("--send_ms", type=float, default=0.5)
    ap.add_argument("--gmr_ms", type=float, default=25.0, help="GMR 在线求解一帧的耗时（只用于 30 Hz 那一行）")
    a = ap.parse_args(argv)
    raw, arrive, t_true = headset(a, np.random.default_rng(a.seed))
    rows = [
        ("30 Hz 定时, 读取时刻, GMR", publish("timer", raw, arrive, t_true, a, timer_hz=30.0, work_ms=a.gmr_ms), 40),
        ("90 Hz 定时, 读取时刻", publish("timer", raw, arrive, t_true, a, timer_hz=90.0), 20),
        ("新样本触发, 读取时刻", publish("gate", raw, arrive, t_true, a, "recv"), 20),
        ("新样本触发, 头显时间戳", publish("gate", raw, arrive, t_true, a, "pico"), 20),
    ]
    print(f"{'方案':28s} {'容错':>5s} {'发布Hz':>7s} {'误差RMS°':>9s} {'误差p99°':>9s} {'卡住%':>7s} {'年龄p99.9':>10s} {'落后ms':>7s}")
    res = {}
    for name, pk, tol in rows:
        r = policy(pk, tol); res[(name, tol)] = r
        print(f"{name:28s} {tol:5d} {r['rate_hz']:7.1f} {r['rms_deg']:9.3f} {r['p99_deg']:9.3f} {r['late_pct']:7.2f} {r['age_p999_ms']:10.1f} {r['delay_ms']:7.1f}")
    print("\n新样本触发 + 头显时间戳，不同容错：")
    pk = rows[3][1]
    for tol in (10, 15, 20, 25, 30, 40):
        r = policy(pk, tol); res[("sweep", tol)] = r
        print(f"  容错 {tol:2d} ms: 卡住 {r['late_pct']:6.2f}% 的节拍, 误差 RMS {r['rms_deg']:.3f}°, 落后 {r['delay_ms']:.1f} ms")
    return res


if __name__ == "__main__":
    main()
