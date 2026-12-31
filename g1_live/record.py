"""把每一拍的状态、指令、参考存下来，结束时打印一份小结。

    python -m g1_live.record --out logs/2026-12-28_01.npz         边跑边录（start.sh 会自动开）
    python -m g1_live.record --report logs/2026-12-28_01.npz      重看小结
同时把 PICO 的原始数据存成 同名_pico.npz（tools/pico_raw_recording.py 能直接读），回放、换人测试、补训练数据都用它。
每行：时刻、拍号、目标角 29、kp、关节角 29、速度 29、身体朝向 4、转动速度 3、力矩 29、策略正在跟的参考 36
"""
import argparse
import os
import time

import numpy as np

from . import link

COL = dict(t=0, k=1, cmd=slice(2, 31), kp=31, q=slice(32, 61), qd=slice(61, 90), quat=slice(90, 94), omega=slice(94, 97), tau=slice(97, 126), ref=slice(126, 162))


def report(X, mode, ahead=4, printer=print):
    """小结。误差：机器人和“此刻的人”（参考往后 ahead 帧）的关节角之差"""
    f = mode == "follow"; printer(f"共 {len(X)} 拍（{(X[-1, 0] - X[0, 0]):.0f} 秒），跟随 {f.sum() * .02:.0f} 秒")
    ch = [i for i in range(1, len(mode)) if mode[i] != mode[i - 1]]
    for i in ch:
        printer(f"  {X[i, 0] - X[0, 0]:7.1f} 秒：{mode[i - 1]} → {mode[i]}")
    if f.sum() < 100:
        return {}
    idx = np.flatnonzero(f); idx = idx[idx + ahead < len(X)]; leg = list(range(12)); arm = list(range(15, 29)); q = X[:, COL["q"]]; r = X[:, COL["ref"]][:, 7:]; e = np.degrees(q[idx] - r[idx + ahead]); e0 = np.degrees(q[idx] - r[idx]); w = X[idx][:, COL["quat"]]; up = 1 - 2 * (w[:, 1] ** 2 + w[:, 2] ** 2)
    run = np.array_split(idx, np.flatnonzero(np.diff(idx) > 1) + 1); acc = np.concatenate([np.diff(q[s][:, leg], 2, axis=0) for s in run if len(s) > 3]) / 4e-4; sm = lambda x: np.stack([np.convolve(x[:, j], np.ones(9) / 9, "same") for j in range(x.shape[1])], 1); d = np.concatenate([(e0_ - sm(e0_))[8:-8] for s in run if len(s) > 30 for e0_ in [np.degrees(q[s][:, leg] - r[s][:, leg])]] or [np.zeros((1, 12))])
    o = dict(leg=float(np.sqrt((e[:, leg] ** 2).mean())), arm=float(np.sqrt((e[:, arm] ** 2).mean())), acc=float(np.sqrt((acc ** 2).mean())), shake=float(np.sqrt((d ** 2).mean())), tilt=float(np.degrees(np.arccos(np.clip(up.min(), -1, 1)))), tau=float(np.abs(X[idx][:, COL["tau"]]).max()), late=int((np.diff(X[idx, 1]) > 1).sum()))
    printer(f"和此刻的人差：腿 {o['leg']:.1f}°，手臂 {o['arm']:.1f}°；腿部加速度 {o['acc']:.1f}；腿抖 {o['shake']:.2f}°；身体最大倾斜 {o['tilt']:.0f}°；最大力矩 {o['tau']:.0f} N·m；漏拍 {o['late']} 次"); return o


def stalls(recv_ns, printer=print):
    """PICO 数据的卡顿：相邻两个样本到达的间隔。75 ms 缓冲盖得住约 30 ms；100 ms 以上时参考动作会减速停一下"""
    d = np.diff(np.maximum.accumulate(np.asarray(recv_ns, np.int64))) * 1e-6
    if len(d) < 100:
        return {}
    i = int(d.argmax()); o = dict(rate=1000 * len(d) / d.sum(), p99=float(np.percentile(d, 99)), n60=int((d >= 60).sum()), n100=int((d >= 100).sum()), longest=float(d[i]), at=float(d[:i].sum() / 1000))
    printer(f"PICO 数据：平均 {o['rate']:.0f} 个样本/秒，间隔 99% {o['p99']:.0f} ms；卡顿 60 ms 以上 {o['n60']} 次，其中 100 ms 以上 {o['n100']} 次，最长 {o['longest']:.0f} ms（第 {o['at']:.0f} 秒）"); return o


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("--out"); ap.add_argument("--report"); ap.add_argument("--buffer", type=int, default=75); a = ap.parse_args(); link.stoppable(); ahead = (a.buffer + 5) // 20
    if a.report:
        z = np.load(a.report); report(z["X"], z["mode"], int(z["ahead"])); o = os.path.splitext(a.report)[0] + "_pico.npz"; return os.path.exists(o) and stalls(np.load(o)["recv_mono_ns"])
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True); s, pico = link.sub("log"), link.sub("pico"); X, M, raw = [], [], []
    try:
        while True:
            for b in link.drain(s):
                M.append(b[:6].decode().strip()); X.append(np.frombuffer(b[6:], float))
            raw += link.drain(pico)
            time.sleep(0.05)
    except KeyboardInterrupt:
        pass
    raw = [r for r in map(link.unpack_sample, raw) if r[2]]
    if raw:
        from .motion_core import NAMES
        o = os.path.splitext(a.out)[0] + "_pico.npz"; np.savez_compressed(o, device_ts_ns=np.array([r[0] for r in raw]), recv_mono_ns=np.array([r[1] for r in raw]), body_pose=np.stack([r[4] for r in raw]).astype(np.float32), names=np.array(NAMES), phases=np.array(["live"]), phase=np.zeros(len(raw), np.int64)); print(f"PICO 原始数据存在 {o}（{len(raw)} 个样本）")
    if X:
        X, M = np.stack(X), np.array(M); np.savez_compressed(a.out, X=X.astype(np.float64), mode=M, ahead=ahead); print(f"记录存在 {a.out}"); report(X, M, ahead)
    if raw:
        stalls([r[1] for r in raw])


if __name__ == "__main__":
    main()
