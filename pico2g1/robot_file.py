"""这台真机的参数表 robot/g1.json：训练、考试、桌面仿真都从这一份读，不再各写各的数。

表里只放量出来的数（tools/robot_from_logs.py 从真机记录算），训练抽多宽由 plan() 按“证据有几份”统一决定：
    出力 effort   关节实际给出的力 / 电机报告的力（髋、膝、踝从站立和慢走的重力反推；其余没量过，按 1）
    刚度 kp、阻尼 kd   电机执行的倍数，不含出力
    干摩擦 dry    N·m
    滞后 lag_ms   读到状态 → 力矩变成新指令
    断流 stall    PICO 数据每分钟断几次、每次多久
每台仿真机器人抽一个“像不像这台真机”的程度 s：0 = 理想电机，1 = 量出来的样子，更大 = 比量出来的还差。偏差按量出来的那个样子一起变，再给每个关节加各自的随机。
策略看不到这些数，动力学模型和价值网络看得到。PartyMimic 的拷贝里放的是这个文件的原样（realbot.py），所以这里只用 numpy。
"""
import json
import re

import numpy as np

GROUP = ((r".*_(hip_(pitch|roll|yaw)|knee)_joint", 0), (r".*_ankle_.*_joint", 1), (r"waist_.*_joint", 2), (r".*_(shoulder_.*|elbow|wrist_.*)_joint", 3))


def groups(names):
    """髋膝、踝、腰、手臂：同一组的电机一起偏弱"""
    out = [[g for p, g in GROUP if re.fullmatch(p, n)] for n in names]; assert all(len(g) == 1 for g in out), names
    return np.array([g[0] for g in out])


def load(path, names):
    """表 → 按 names 的关节顺序排好的数组；有关节对不上就报错"""
    z = json.load(open(path, encoding="utf-8")); assert z.get("格式") == 1, f"{path} 不是真机参数表"
    miss = [n for n in names if n not in z["joints"]]; assert not miss, f"{path} 里没有 {miss}"
    o = {k: np.array([z["joints"][n][k] for n in names], float) for k in ("effort", "kp", "kd", "dry")}
    assert all(np.isfinite(v).all() for v in o.values()) and (o["effort"] > .4).all() and (o["kd"] > .2).all() and (o["dry"] >= 0).all(), "参数表里有离谱的数"
    o.update(group=groups(names), lag_ms=float(z["lag_ms"]), walks=int(z["evidence"]["walks"]), hung=int(z["evidence"]["hung"]), stall=z["stall"]); return o


def plan(m):
    """证据越少，练得越宽。只有一份走路记录时，宽到把 T11 验证过的范围也包进去"""
    good = m["walks"] >= 3 and m["hung"] >= 1
    return dict(s=(0.0, 1.3 if good else 1.6), group=(.95, 1.03) if good else (.92, 1.04), kp=.10 if good else .15, kd=.25 if good else .35, dry=(0.0, 1.5 if good else 2.0),
                lag=(max(m["lag_ms"] - 7, 2.0), m["lag_ms"] + 12) if good else (min(5.0, max(m["lag_ms"] - 8, 2.0)), max(30.0, m["lag_ms"] + 12)), tau=(0.0, 5.0 if good else 8.0))


def at(m, s):
    """程度 s 时每个关节的 (出力, 刚度, 阻尼, 干摩擦)：刚度、阻尼已经乘上出力。s 是一个数，或 (n, 1)"""
    e = np.clip(1 + s * (m["effort"] - 1), .6, 1.05); return e, e * np.clip(1 + s * (m["kp"] - 1), .7, 1.3), e * np.clip(1 + s * (m["kd"] - 1), .4, 2.3), np.maximum(s, 0) * m["dry"]


def draw(m, n, rng, p=None):
    """n 台仿真机器人：字典 effort、kp、kd、dry，都是 (n, 关节数)"""
    p = p or plan(m); J = len(m["effort"]); u = lambda r, *k: rng.uniform(*r, size=(n, *k)); s = u(p["s"], 1); e, kp, kd, dry = at(m, s); g = u(p["group"], 4)[:, m["group"]]; e = np.clip(e * g, .55, 1.08)
    return dict(effort=e, kp=kp * g * u((1 - p["kp"], 1 + p["kp"]), J), kd=kd * g * u((1 - p["kd"], 1 + p["kd"]), J), dry=dry * u(p["dry"], J), s=s[:, 0])


def bounds(m, p=None):
    """kp、kd、dry 的中心和半宽，给网络做归一化；固定种子，训练和考试算出来一样"""
    d = draw(m, 20000, np.random.default_rng(0), p); return {k: ((d[k].min(0) + d[k].max(0)) / 2, np.maximum((d[k].max(0) - d[k].min(0)) / 2, 1e-6)) for k in ("kp", "kd", "dry")}


def stalls(m, n, rng, start=60):
    """n 拍（20 ms）里哪些拍断流：按记录到的频率和长短抽"""
    q = np.array(m["stall"]["ms"], float); t = start; out = np.zeros(n, bool); gap = 3000.0 / max(m["stall"]["per_min"], 1e-6)
    while True:
        t += int(max(rng.exponential(gap), 25)); k = int(round(np.interp(rng.random(), np.linspace(0, 1, len(q)), q) / 20))
        if t + k >= n - 10:
            return out
        out[t: t + k] = True; t += k
