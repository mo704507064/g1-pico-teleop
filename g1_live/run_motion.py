"""进程 1：PICO 样本 → v7 和各种保护 → 每 20 ms 发一帧参考。

    python -m g1_live.run_motion --models models/
手柄：X 站直不动时按 = 标定；标定后 X = 开始 / 暂停跟随；Y = 重新标定（先暂停）。A、B 转给控制进程。
"""
import argparse
import os
import time

from . import link
from .motion_core import MotionCore

ASSETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets")


def main(argv=None):
    from integration.sim2real.clock import MinOffsetClockAligner
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("--models", required=True); ap.add_argument("--core", type=int, default=None); ap.add_argument("--cross", action="store_true", help="不用最小步宽保护，脚可以交叉（只配 T10 以后的策略）"); ap.add_argument("--no-hold", action="store_true", help="不还原被拖着滑的脚（只用来对比）"); ap.add_argument("--seconds", type=float, default=0); ap.add_argument("--auto", type=float, default=0, help="只用于重放测试：收到数据这么多秒后自动标定，再过 5 秒自动开始跟随"); a = ap.parse_args(argv); link.stoppable()
    M = MotionCore(a.models, os.path.join(ASSETS, "g1_train_collision.xml"), os.path.join(ASSETS, "g1_hand_guard.xml"), cross=a.cross, hold=not a.no_hold); pico, out = link.sub("pico"), link.pub("motion"); clock = MinOffsetClockAligner(); T = link.Ticker(); used, ages = link.Times(), link.Times(); btn = 0; first = None; auto = 0
    print("动作进程就绪；" + ("脚可以交叉（没有最小步宽保护）；" if a.cross else "最小步宽保护开着，脚不会交叉；") + ("" if not a.no_hold else "踩着的脚不还原；") + link.realtime(a.core), flush=True); t0 = time.monotonic(); said = None
    try:
        while not a.seconds or time.monotonic() - t0 < a.seconds:
            k, now = T.wait(); press = 0
            for raw in link.drain(pico):
                dev, recv, has, b, pose = link.unpack_sample(raw); press |= b & ~btn; btn = b
                if has:
                    M.add(clock.align_time(dev, recv) * 1e-9, pose); first = first or now
            if a.auto and first:
                if auto == 0 and now - first > a.auto:
                    press |= link.X; auto = 1
                elif auto == 1 and now - first > a.auto + 5:
                    press |= link.X; auto = 2
            if press & link.X or press & link.Y:
                if M.cal is None or press & link.Y:
                    M.live(False); ok, why = M.calibrate(); print(("标定好了：" if ok else "没标定：") + why, flush=True); continue
                ok = M.live(not M.on); print("没有开始：" + M.why if not ok else "开始跟随" if M.on else "暂停，回到站立", flush=True)
            F = M.tick(now); out.send(link.pack_frame(k, F.state, btn, F.age, F.q)); used.add((time.monotonic_ns() - k * T.T) * 1e-6)
            if F.state == "live":
                ages.add(1000 * F.age)
            if F.state != said:
                said = F.state; print({"wait": "没有 PICO 数据", "uncal": "有数据了：站直不动，按 X 标定", "paused": "暂停中：按 X 开始跟随", "live": "跟随中"}[said], flush=True)
    except KeyboardInterrupt:
        pass
    print("动作进程：从整拍到发出 " + used.text() + f"；跳过 {T.skipped} 拍\n最新样本的年龄 " + ages.text(), flush=True)


if __name__ == "__main__":
    main()
