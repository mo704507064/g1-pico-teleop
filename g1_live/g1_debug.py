"""让 G1 交出控制权：关掉宇树自带的运动程序，进入调试模式。必须在单独的进程里做（和 unitree_interface 抢同一套通信）。

!! 运行后机器人不再自己保持平衡：站着的会倒。先用吊架吊好。
"""
import sys
import time


def main(iface):
    from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize
    ChannelFactoryInitialize(0, iface); c = MotionSwitcherClient(); c.SetTimeout(5.0); c.Init()
    for _ in range(10):
        code, r = c.CheckMode()
        if code != 0 or r is None:
            raise SystemExit(f"问不到 G1 当前的模式（{code}）：检查网口名和网线")
        if not r.get("name"):
            print("G1 已经在调试模式", flush=True); return
        print(f"关掉宇树的运动程序：{r['name']}", flush=True); c.ReleaseMode(); time.sleep(1.0)
    raise SystemExit("没能进入调试模式")


if __name__ == "__main__":
    main(sys.argv[1])
