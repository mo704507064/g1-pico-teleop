#!/usr/bin/env python3
"""T16：腿不抖。打在打过 balance.py v1 的 PartyMimic 拷贝上（单独一份拷贝）；不给 --card 时行为不变。

    python3 integration/partymimic/calm.py <打过 balance.py v1 的拷贝>

为什么：T11 走路时膝和踝 4 Hz 以上的抖动是参考的 2–4 倍（9-12 动作：踝 1.24° 对 0.40°，膝 2.33° 对 0.88°），噪声全关也一样，f3 和 12-29 真机也一样：是策略自己在抖。
在运行时滤波没用：指令滤波 0.7 更抖，0.5 两次都摔（滤波加延时，延时越大越抖）。原来“指令比动作多抖”那一项把手臂也平均进去（占一半以上），目标还定成 T11 的 1.05 倍，等于没要求改。
改的是那一项怎么算：腿上 12 个关节的速度比参考多出来的部分。站着时参考不动，动就是抖；0.25 rad/s 以内不罚；落地后 0.4 秒只算一半，留给缓冲。不直接罚指令：电机软（踝 28 N·m/rad），指令本来就要大幅变才有力矩。
"""
import os
import sys

MARK = "calm.py v1"
SCORE = [('"torque", "smooth", "legs"', '"torque", "calm", "legs"'),
         ('''    # smooth: setpoint change beyond the reference's motion, all joints
    x = mdp.alpha * (a - a_prev) - m.qd[f] * mdp.card_dt
    rate = (x**2).mean(-1).add(1e-10).sqrt()
''', '''    # calm: the leg joints' speed beyond the reference's (at rest, every motion is shaking); half of it right after a landing
    rate = ((qd - m.qd[f]).index_select(-1, mdp.card_legs) ** 2).mean(-1).add(1e-10).sqrt()
    calm = (1 - 0.5 * land) * sat(torch.relu(rate - 0.25) / 0.6)
'''),
         ('sat(torque), sat(rate / 0.1)), -1)', 'sat(torque), calm), -1)'),
         ('        prepare(mdp.motion)\n', '''        prepare(mdp.motion)
        legs = [i for i, n in enumerate(env.robot.joint_names) if any(k in n for k in ("hip", "knee", "ankle"))]
        assert len(legs) == 12, legs
        mdp.card_legs = torch.tensor(legs, dtype=torch.long, device=dev)
''')]


def apply(root):
    src = os.path.join(root, "src", "partymimic", "scorecard.py"); mark = os.path.join(root, ".calm"); base = os.path.join(root, ".balance")
    if os.path.exists(mark):
        if open(mark).read().strip() == MARK:
            return False
        raise SystemExit(f"!! {root} 打过另一版改动：换一份干净的拷贝")
    if not os.path.exists(base) or "v1" not in open(base).read():
        raise SystemExit(f"!! {root} 还没有打 balance.py v1")
    s = open(src, encoding="utf-8").read()
    for a, b in SCORE:
        if s.count(a) != 1:
            raise SystemExit(f"!! scorecard.py 和预期的版本不同（{a.strip()[:60]} 出现 {s.count(a)} 次）")
        s = s.replace(a, b)
    compile(s, src, "exec"); open(src, "w", encoding="utf-8").write(s); open(mark, "w").write(MARK + "\n"); return True


if __name__ == "__main__":
    print("改好了" if apply(sys.argv[1]) else "已经改过")
