"""只读 G1 的传感器，不发任何指令，也不改变机器人的模式。量更新频率、噪声、倾斜、温度，并和训练时的噪声比。

    python -m g1_live.check_robot --iface enP8p1s0            机器人站着或吊着不动，量 10 秒
    python -m g1_live.check_robot --sim                       不接机器人，检查这个程序自己
"""
import argparse
import json
import os
import time

import numpy as np

TRAIN = dict(q=0.01, qd=0.5, omega=0.2, tilt=0.05)                                  # 训练时每次随机偏多少（半幅）：弧度、弧度/秒、弧度/秒、重力方向


def judge(t, q, qd, quat, omega, joints, printer=print):
    """返回 (是否都达标, 结果 dict)。t 秒 (N,)；其余 (N, 29)、(N, 29)、(N, 4)、(N, 3)"""
    dt = np.diff(t) * 1000; g = np.stack([2 * (quat[:, 1] * quat[:, 3] - quat[:, 0] * quat[:, 2]), 2 * (quat[:, 2] * quat[:, 3] + quat[:, 0] * quat[:, 1]), 1 - 2 * (quat[:, 1] ** 2 + quat[:, 2] ** 2)], 1); half = lambda x: np.percentile(np.abs(x - np.median(x, 0)), 99, axis=0)
    r = dict(rate=1000 / dt.mean(), gap99=float(np.percentile(dt, 99)), gap=float(dt.max()), q=float(half(q).max()), qd=float(half(qd).max()), omega=float(half(omega).max()), tilt=float(half(g).max()), lean=float(np.degrees(np.arccos(np.clip(np.median(g[:, 2]), -1, 1)))), bias=float(np.abs(np.median(omega, 0)).max()))
    row = [("状态更新频率", f"{r['rate']:.0f} 次/秒，最长间隔 {r['gap']:.1f} ms", r["rate"] >= 200 and r["gap"] <= 20, "≥ 200 次/秒，最长间隔 ≤ 20 ms")]
    for k, n, u, f in (("q", "关节角度噪声", "°", 57.3), ("qd", "关节速度噪声", " rad/s", 1), ("omega", "转动速度噪声", " rad/s", 1), ("tilt", "倾斜噪声", "°", 57.3)):
        row.append((n, f"±{r[k] * f:.3f}{u}", r[k] <= 2 * TRAIN[k], f"≤ ±{2 * TRAIN[k] * f:.2f}{u}（训练噪声的 2 倍）"))
    row.append(("不动时的转动速度", f"{r['bias']:.3f} rad/s", r["bias"] <= 0.1, "≤ 0.1 rad/s"))
    for n, v, ok, w in row:
        printer(f"[{'达标' if ok else '!! 不达标'}] {n}：{v}；要求 {w}")
    worst = np.argsort(-half(qd))[:3]; printer("速度噪声最大的关节：" + "，".join(f"{joints[i]} ±{half(qd)[i]:.3f}" for i in worst) + f"\n身体倾斜 {r['lean']:.1f}°（和水平仪量的比，差超过 2° 要检查陀螺仪）"); r["ok"] = all(x[2] for x in row); return r["ok"], r


def real(iface, seconds):
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_
    X, extra = [], {}

    def on(m):
        X.append([time.monotonic()] + [m.motor_state[i].q for i in range(29)] + [m.motor_state[i].dq for i in range(29)] + list(m.imu_state.quaternion) + list(m.imu_state.gyroscope)); extra["m"] = m
    ChannelFactoryInitialize(0, iface); s = ChannelSubscriber("rt/lowstate", LowState_); s.Init(on, 10); print(f"只读 {seconds:.0f} 秒，机器人不要动…", flush=True); time.sleep(seconds + 0.5)
    if len(X) < 50:
        raise SystemExit(f"!! 只收到 {len(X)} 份状态：检查网口名（ip -br link）和机器人是否开机")
    m = extra["m"]; T = [np.max(m.motor_state[i].temperature) for i in range(29)]; print(f"机型编号 mode_machine = {m.mode_machine}；电机最高温度 {max(T)}°C（第 {int(np.argmax(T)) + 1} 个）"); return np.array(X)


def fake(models, seconds):
    from .robot_sim import SimRobot
    from .run_sim import ASSETS
    c = json.load(open(os.path.join(models, "policy.json"))); R = SimRobot(os.path.join(ASSETS, "g1_train_collision.xml"), c, 0, 0, 1.0); R.reset(np.array(c["default"]), (0, 0, .85, 1, 0, 0, 0)); R.hang = np.array([0, 0, .85]); R.apply(np.array(c["default"]), np.array(c["kp"]), np.array(c["kd"])); R.advance(3); X = []
    for _ in range(int(seconds / .005)):
        R.advance(.005); s = R.read(); X.append(np.r_[s.t, s.q, s.qd, s.quat, s.omega])
    return np.array(X)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("--iface", default="enP8p1s0"); ap.add_argument("--seconds", type=float, default=10); ap.add_argument("--sim", action="store_true"); ap.add_argument("--models", default="models"); ap.add_argument("--out", default="check_robot.npz"); a = ap.parse_args()
    X = fake(a.models, a.seconds) if a.sim else real(a.iface, a.seconds); np.savez_compressed(a.out, X=X)
    J = ["左髋俯仰", "左髋侧摆", "左髋旋转", "左膝", "左踝俯仰", "左踝侧摆", "右髋俯仰", "右髋侧摆", "右髋旋转", "右膝", "右踝俯仰", "右踝侧摆", "腰旋转", "腰侧摆", "腰俯仰"] + [s + n for s in "左右" for n in ("肩俯仰", "肩侧摆", "肩旋转", "肘", "腕滚转", "腕俯仰", "腕偏转")]
    ok, _ = judge(X[:, 0], X[:, 1:30], X[:, 30:59], X[:, 59:63], X[:, 63:66], J); print("结论：" + ("都达标" if ok else "有不达标的，先不要往下做") + f"；数据存在 {a.out}")
