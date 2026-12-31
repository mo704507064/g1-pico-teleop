"""仿真的 G1，按真实时间跑，代替真机接在控制进程后面。"""
import argparse
import json
import os
import time

import numpy as np

from . import link
from .control_core import Command
from .robot_sim import DT, SimRobot

ASSETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__); ap.add_argument("--models", required=True); ap.add_argument("--motor-ms", type=float, default=10); ap.add_argument("--like", type=float, default=0.0, help="电机多像这台真机（robot/g1.json）：0 = 理想，1 = 量出来的样子"); ap.add_argument("--seconds", type=float, default=0); ap.add_argument("--core", type=int, default=None); ap.add_argument("--hang", type=float, default=9.0, help="进跟随之后多久松开吊架由控制进程决定；这里是最长吊多少秒"); a = ap.parse_args(argv); link.stoppable()
    c = json.load(open(os.path.join(a.models, "policy.json"))); R = SimRobot(os.path.join(ASSETS, "g1_train_collision.xml"), c, a.motor_ms, 0, 1.0); a.like > 0 and R.like(os.path.join(ASSETS, "..", "robot", "g1.json"), a.like); R.reset(np.array(c["default"]), (0, 0, .85, 1, 0, 0, 0)); R.hang = np.array([0, 0, .85]); cmd, out, ctl = link.sub("command"), link.pub("state"), link.sub("log")
    print("仿真的 G1 就绪；" + link.realtime(a.core, 30), flush=True); t0 = time.monotonic(); n = 0; low = 9.0; slow = 0; drop = None
    try:
        while not a.seconds or time.monotonic() - t0 < a.seconds:
            for b in link.drain(cmd):
                q, kp, kd = link.unpack_command(b); R.write(Command(q, kp, kd, ""))
            for b in link.drain(ctl):
                if b[:6] == b"follow" and drop is None:
                    drop = R.t + 0.5
            if drop and R.t > drop:
                R.hang = None
            if R.hang is None:
                low = min(low, R.d.qpos[2])
            R.advance(DT); s = R.read(); s.t = time.monotonic(); out.send(link.pack_state(s)); n += 1; w = t0 + n * DT - time.monotonic()
            if w > 0:
                time.sleep(w)
            else:
                slow += 1; t0 -= min(w, 0) if w < -0.1 else 0
    except KeyboardInterrupt:
        pass
    print(f"仿真的 G1：{n * DT:.0f} 秒，{'从没松开吊架' if drop is None else '松开吊架后骨盆最低 %.2f m，现在 %.2f m' % (low, R.d.qpos[2])}；没跟上真实时间的 {100 * slow / max(n, 1):.1f}%", flush=True)


if __name__ == "__main__":
    main()
