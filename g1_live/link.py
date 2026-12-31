"""进程之间传数据：ZMQ（本机 ipc），定长二进制。任何一个进程退出、重启，别的都不受影响。"""
import os
import struct
import time

import numpy as np

DIR = os.environ.get("G1LIVE_IPC", "/tmp/g1_live"); STATES = ("wait", "uncal", "paused", "live"); A, B, X, Y = 1, 2, 4, 8
_S, _F, _R, _C = struct.Struct("<qqBB168d"), struct.Struct("<qBBd36d"), struct.Struct("<d29d29d4d3d29d"), struct.Struct("<29d29d29d")


def addr(name):
    os.makedirs(DIR, exist_ok=True); return f"ipc://{DIR}/{name}"


def pub(name):
    import zmq
    s = zmq.Context.instance().socket(zmq.PUB); s.setsockopt(zmq.LINGER, 0); s.setsockopt(zmq.SNDHWM, 200); s.bind(addr(name)); return s


def sub(name, latest=False):
    import zmq
    s = zmq.Context.instance().socket(zmq.SUB); s.setsockopt(zmq.LINGER, 0); s.setsockopt(zmq.RCVHWM, 400); s.setsockopt(zmq.SUBSCRIBE, b"")
    if latest:
        s.setsockopt(zmq.CONFLATE, 1)
    s.connect(addr(name)); return s


def drain(s):
    import zmq
    o = []
    while True:
        try:
            o.append(s.recv(zmq.DONTWAIT))
        except zmq.Again:
            return o


def pack_sample(dev_ns, recv_ns, has_pose, buttons, pose):
    return _S.pack(dev_ns, recv_ns, has_pose, buttons, *np.asarray(pose, float).ravel())


def unpack_sample(b):
    x = _S.unpack(b); return x[0], x[1], bool(x[2]), x[3], np.array(x[4:]).reshape(24, 7)


def pack_frame(k, state, buttons, age, q):
    return _F.pack(k, STATES.index(state), buttons, min(age, 1e6), *(np.zeros(36) if q is None else q))


def unpack_frame(b):
    x = _F.unpack(b); return x[0], STATES[x[1]], x[2], x[3], np.array(x[4:])


def pack_state(s):
    return _R.pack(s.t, *s.q, *s.qd, *s.quat, *s.omega, *(np.zeros(29) if s.tau is None else s.tau))


def unpack_state(b):
    from .control_core import State
    x = np.array(_R.unpack(b)); return State(x[0], x[1:30], x[30:59], x[59:63], x[63:66], x[66:95])


def pack_command(c):
    return _C.pack(*c.q, *c.kp, *c.kd)


def unpack_command(b):
    x = np.array(_C.unpack(b)); return x[:29], x[29:58], x[58:]


class Ticker:
    """每 20 ms 一拍，按 CLOCK_MONOTONIC 的整 20 ms 对齐（几个进程用同一个钟）。phase_ms：比整拍晚多少开始"""

    def __init__(self, phase_ms=0.0):
        from . import TICK_NS
        self.T, self.phase = TICK_NS, int(phase_ms * 1e6); self.k = None; self.late = False; self.skipped = 0

    def wait(self):
        """睡到下一拍，返回 (拍号 k, 整拍时刻 秒)。上一拍没赶完就跳过错过的"""
        now = time.monotonic_ns() - self.phase; nxt = now // self.T + 1; self.late = self.k is not None and nxt > self.k + 1; self.skipped += max(nxt - self.k - 1, 0) if self.k is not None else 0
        self.k = nxt; end = nxt * self.T + self.phase
        while True:
            d = end - time.monotonic_ns()
            if d <= 0:
                break
            time.sleep((d - 200_000) * 1e-9 if d > 400_000 else 0)
        return self.k, self.k * self.T * 1e-9


def realtime(core=None, priority=40):
    """尽量不被别的程序打断：绑核、实时优先级。没有权限时照常运行，返回说明"""
    o = []
    if os.environ.get("G1LIVE_NORT"):
        return "没有设优先级"
    try:
        if core is not None and core in os.sched_getaffinity(0):
            os.sched_setaffinity(0, {core}); o.append(f"绑在 CPU {core}")
    except OSError as e:
        o.append(f"没绑核（{e.strerror}）")
    try:
        os.sched_setscheduler(0, os.SCHED_FIFO, os.sched_param(priority)); o.append("实时优先级")
    except (OSError, AttributeError):
        o.append("普通优先级（没有权限用实时优先级）")
    import gc
    gc.collect(); gc.freeze(); gc.disable(); return "，".join(o)


def stoppable():
    """Ctrl-C 和 kill 都变成 KeyboardInterrupt，好让程序收尾（后台启动的进程默认会忽略 Ctrl-C）"""
    import signal

    def stop(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGINT, stop); signal.signal(signal.SIGTERM, stop)


class Times:
    """耗时统计，毫秒"""

    def __init__(self):
        self.x = []

    def add(self, ms):
        self.x.append(ms)

    def text(self):
        if len(self.x) < 5:
            return "没有数据"
        a = np.array(self.x); return f"中位 {np.median(a):.2f}  99% {np.percentile(a, 99):.2f}  最大 {a.max():.2f} ms（{len(a)} 拍）"
