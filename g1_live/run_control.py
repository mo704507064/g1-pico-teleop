"""进程 2：读机器人状态 → 策略 → 发电机指令，并负责所有保护。

    python -m g1_live.run_control --models models/ --robot sim                          接仿真
    python -m g1_live.run_control --models models/ --robot g1 --iface enP8p1s0            接真机
手柄：A 站立，A + B 跟随，B 阻尼。键盘（本终端）：1 站立，2 跟随，空格 阻尼，q 退出（先阻尼 3 秒）。
"""
import argparse
import os
import select
import sys
import time

import numpy as np

from . import link
from .control_core import ControlCore, State


class SimLink:
    def __init__(self, *_):
        self.s, self.c, self.last = link.sub("state", latest=True), link.pub("command"), None

    def read(self):
        for b in link.drain(self.s):
            self.last = link.unpack_state(b)
        return self.last

    def write(self, c):
        self.c.send(link.pack_command(c))

    def close(self):
        pass


class G1Link:
    """真机：宇树的 C++ 接口 unitree_interface（后台收状态，读到的总是最新一份）。没有在真机上跑过"""

    def __init__(self, iface):
        import subprocess
        import unitree_sdk2py                                                    # noqa: F401  缺包就在这里停下，不碰机器人
        import importlib.util
        if importlib.util.find_spec("unitree_interface") is None:
            raise SystemExit("缺 unitree_interface")
        subprocess.run([sys.executable, "-m", "g1_live.g1_debug", iface], check=True, timeout=30)
        import unitree_interface as U
        self.r = U.create_robot(iface, U.RobotType.G1, U.MessageType.HG); self.r.set_control_mode(U.ControlMode.PR); self.key, self.t = None, 0.0

    def read(self):
        s = self.r.read_low_state(); q, qd, quat, w, tau = (np.asarray(x, float) for x in (s.motor.q[:29], s.motor.dq[:29], s.imu.quat, s.imu.omega, s.motor.tau_est[:29])); key = np.r_[q, qd, w].tobytes()
        if key != self.key:                                                      # 接口不给时间戳：读数一直不变就说明没有更新（陀螺仪和速度每次都有微小变化）
            self.key, self.t = key, time.monotonic()
        return State(self.t, q, qd, quat, w, tau) if np.any(quat) else None

    def write(self, c):
        m = self.r.create_zero_command(); m.q_target = np.asarray(c.q, np.float32); m.dq_target = np.zeros(29, np.float32); m.tau_ff = np.zeros(29, np.float32); m.kp = np.asarray(c.kp, np.float32).tolist(); m.kd = np.asarray(c.kd, np.float32).tolist(); self.r.write_low_command(m)

    def close(self):
        if callable(getattr(self.r, "close", None)):
            self.r.close()


def connect(robot, iface):
    """接仿真或真机。真机要人先确认已经吊好"""
    if robot == "sim":
        return SimLink()
    print("!! 接上真机后，宇树自带的平衡会关掉，站着的机器人会倒。\n!! 确认：吊架吃住力、周围 2 米没人、急停在手边。", flush=True)
    if input("都确认了就输入 吊好了 ，再按回车：").strip() != "吊好了":
        raise SystemExit("没有确认，没有连接机器人")
    return G1Link(iface)


class Keys:
    def __init__(self):
        self.old = None
        if sys.stdin.isatty():
            import termios
            import tty
            self.old = termios.tcgetattr(sys.stdin); tty.setcbreak(sys.stdin)

    def get(self):
        return sys.stdin.read(1) if self.old and select.select([sys.stdin], [], [], 0)[0] else ""

    def close(self):
        if self.old:
            import termios
            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, self.old)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("--models", required=True); ap.add_argument("--robot", choices=("sim", "g1"), required=True); ap.add_argument("--iface", default="enP8p1s0"); ap.add_argument("--buffer", type=int, default=75, choices=(75, 55, 35, 15))
    ap.add_argument("--lead-ms", type=float, default=5.0, help="比动作进程的整拍晚几毫秒开始：要大过动作进程的耗时"); ap.add_argument("--core", type=int, default=None); ap.add_argument("--seconds", type=float, default=0); ap.add_argument("--auto", action="store_true", help="只用于仿真：自动站立、自动跟随"); a = ap.parse_args(argv); link.stoppable()
    if a.auto and a.robot != "sim":
        raise SystemExit("--auto 只能用在仿真里")
    C = ControlCore(a.models, a.buffer); R = connect(a.robot, a.iface); motion, log = link.sub("motion"), link.pub("log"); K = Keys(); T = link.Ticker(a.lead_ms); calc, total, miss = link.Times(), link.Times(), 0; btn = 0; mode = ""; t0 = time.monotonic(); t_auto = 0; quitting = None; known = {}
    print(f"控制进程就绪：缓冲 {a.buffer} ms；" + link.realtime(a.core, 50), flush=True)
    try:
        while (not a.seconds or time.monotonic() - t0 < a.seconds) and (quitting is None or time.monotonic() - quitting < 3):
            k, _ = T.wait(); t1 = time.monotonic_ns(); frames = []; press = 0
            for raw in link.drain(motion):
                n, st, b, age, q = link.unpack_frame(raw); press |= b & ~btn; btn = b
                if st in ("paused", "live"):
                    frames.append((n, q, st))
            key = K.get(); want = "damp" if key in (" ", "q") or press & link.B and not btn & link.A else "follow" if key == "2" or (btn & link.A and btn & link.B and press) else "stand" if key == "1" or press & link.A else None
            if key == "q":
                quitting = time.monotonic()
            if a.auto and frames and time.monotonic() > t_auto:
                want = {"damp": "stand" if not C.why or C.why == "刚启动" else None, "stand": "follow"}.get(C.mode); t_auto = time.monotonic() + 3.2
            s = R.read(); c, note = C.step(time.monotonic(), k, s, frames, want if quitting is None else "damp", T.late); R.write(c); t2 = time.monotonic_ns()
            if c.mode == "follow":
                calc.add((t2 - t1) * 1e-6); total.add((t2 - k * T.T) * 1e-6); miss += not frames; known[C.known] = known.get(C.known, 0) + 1
            if note:
                print(note, flush=True)
            if c.mode != mode:
                mode = c.mode; print({"damp": f"【阻尼】{c.why}", "stand": "【站立】吊着或扶着机器人", "follow": "【跟随】"}[mode], flush=True)
            log.send(c.mode.ljust(6).encode() + np.r_[time.monotonic(), k, c.q, c.kp[0], *((s.q, s.qd, s.quat, s.omega, s.tau if s.tau is not None else np.zeros(29)) if s is not None else (np.zeros(94),)), C.ref.window(k - C.W, 1)[0] if C.ref.F else np.zeros(36)].tobytes())
    except KeyboardInterrupt:
        end = time.monotonic()
        while time.monotonic() - end < 3 and R.read() is not None:                 # Ctrl-C：先阻尼 3 秒再退出
            s = R.read(); C.damp("退出"); R.write(C.step(time.monotonic(), 0, s)[0]); time.sleep(0.02)
    finally:
        K.close(); R.close()
    print(f"控制进程：读状态 + 策略 + 发指令 {calc.text()}\n从整拍到指令发出（含动作进程和等待） {total.text()}\n没等到这一拍参考的 {miss} 拍，跳过 {T.skipped} 拍；已知帧数 {dict(sorted(known.items()))}；最后状态 {C.mode} {C.why if C.mode == 'damp' else ''}", flush=True)


if __name__ == "__main__":
    main()
