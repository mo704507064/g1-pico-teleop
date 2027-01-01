"""评分表（robot/exam.json）：仿真考试和真机记录用同一张表打分。

    python -m pico2g1.score_card T11 robot.json motor.json move.json     考试结果（stress.py --set robot / motor / move 的 --out），第一个参数是基准；没考的那场不算
    python -m pico2g1.score_card --sim T11 robot.json             把 T11 的仿真成绩存成 robot/sim.json，以后和真机记录比
规则只有三种写法：一个数、“基准×1.05”、“基准+2”。摔的次数把整场加起来；其余只看“这台真机”那几种情况的平均。
"""
import json
import os
import re
import sys

CARD = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "robot", "exam.json")


KINDS = ("走", "跑", "跳", "踢")                                                       # stress.py --set move 的四类


def rules(path=CARD):
    return json.load(open(path, encoding="utf-8"))["考试"]


def limit(rule, base):
    """→ (方向, 数)；基准没有就给 None"""
    k = "至少" if "至少" in rule else "至多"; v = rule[k]
    if not isinstance(v, str):
        return k, float(v)
    m = re.fullmatch(r"基准(?:([×+])([\d.]+))?", v); assert m, v
    return k, None if base is None else base if not m[1] else base * float(m[2]) if m[1] == "×" else base + float(m[2])


def summary(cases, prefix="这台真机，"):
    """stress.py 一个策略的结果 → {指标: 数}；fall 是整场，其余是名字这样开头的几种情况按步数、时间加权的平均"""
    on = [c for c in cases if c["name"].startswith(prefix)] or cases; o = dict(fall=sum(c["fall"] for c in cases), runs=sum(c["n"] for c in cases))
    for k, w in (("lift", "steps"), ("low", "steps"), ("kick", "kicks"), ("rock", "lands"), ("bounce", "lands"), ("flat", "lands"), ("hop", "lands"), ("width", "sec"), ("tilt", "sec"), ("wrist", "sec"), ("ankle", "sec"), ("acc", "sec"), ("shake", "sec"), ("full", "sec"), ("hit", "sec"), ("extra", "wsec"), ("wob", "lands"), ("ankle_own", "sec"), ("tilt_own", "sec"), ("late_leg", "sec"), ("late_arm", "sec")):
        x = [(c[k], c[w]) for c in on if c.get(w) and c.get(k) is not None and c[k] == c[k]]; o[k] = sum(a * b for a, b in x) / sum(b for _, b in x) if x else None
    o["slack"] = max((c.get("slack", 0) for c in cases), default=0); return o


def by_kind(cases):
    """走跑跳踢那一场（move）→ {"跑.shake": 数, …, "fall": 除了走，一共摔几次}：同一类的几种情况按时间平均"""
    o = dict(fall=sum(c["fall"] for c in cases if not c["name"].startswith("走")))
    for k in KINDS:
        on = [c for c in cases if c["name"].startswith(k)]
        for x in ("late_leg", "late_arm", "fullness", "shake", "rock", "bounce", "flat", "hop", "lift", "wob", "flown", "fly", "fly_wob", "wrist"):
            v = [(c[x], c["sec"]) for c in on if c.get(x) is not None and c[x] == c[x]]
            if v:
                o[f"{k}.{x}"] = sum(a * b for a, b in v) / sum(b for _, b in v)
    return o


def by_run(cases):
    """真走真跑那一场 → {"跑.share": 数, …}：走、跑按参考里那一刻分开（gait_marks.running），抬脚按摆腿次数平均，其余按时间"""
    o = dict(fall=sum(c["fall"] for c in cases)); mean = lambda v: sum(a * b for a, b in v) / sum(b for _, b in v) if v else None
    for k, n in (("walk", "走"), ("run", "跑")):
        for x in ("share", "drag", "yaw", "turn", "toe", "way"):
            o[f"{n}.{x}"] = mean([(c[f"{k}_{x}"], c[f"{k}_swings"]) for c in cases if c.get(f"{k}_swings", 0) >= 10 and c.get(f"{k}_{x}") is not None and c[f"{k}_{x}"] == c[f"{k}_{x}"]])
    for x in ("late_leg", "late_arm", "fullness", "shake", "rock", "hop", "flat", "wob", "flown"):
        o[x] = mean([(c[x], c["sec"]) for c in cases if c.get(x) is not None and c[x] == c[x]])
    return o


def like_real(cases, prefix="这台真机，"):
    """仿真成绩里和真机记录能比的那一份（脚底高度以低的那只脚为准）：存成 robot/sim.json，g1_live/score.py 用"""
    o = summary(cases, prefix); on = [c for c in cases if c["name"].startswith(prefix) and c.get("rel")]
    for k, w in (("lift_ref", "steps"), ("lift", "steps"), ("low", "steps"), ("rock", "lands"), ("bounce", "lands"), ("kick", "kicks")):
        x = [(c["rel"][k], c[w]) for c in on if c["rel"].get(k) is not None and c[w]]; o[k] = sum(a * b for a, b in x) / sum(b for _, b in x) if x else None
    return o


def grade(value, base, say=print, names=("新", "基准"), path=CARD):
    """value、base：{(场次, 指标) 或 指标: 数}。打印一张表，返回没过和没测到的项"""
    bad, group = [], None; say(f"{'':2}{names[1]:>10}{names[0]:>10}{'要求':>12}   ")
    for r in rules(path):
        k = (r["set"], r["key"]) if "set" in r else r["key"]; v, b = value.get(k), base.get(k) if base else None
        if r.get("set") != "run" and any(isinstance(q, tuple) and q[0] == "run" for q in value) and "shake" not in value:
            continue                                                                     # 只考了真走真跑
        if r.get("set") in ("move", "run") and not any(isinstance(q, tuple) and q[0] == r["set"] for q in value):
            continue                                                                     # 这一场没考
        note = "只记录" in r; d, x = ("至多", None) if note else limit(r, b)
        if r["组"] != group:
            group = r["组"]; say(group)
        ok = None if v is None or x is None else v >= x - 1e-9 if d == "至少" else v <= x + 1e-9
        if not ok and not note:
            bad.append(r["名"] + ("（没测到）" if ok is None else ""))
        f = lambda y: "—" if y is None else f"{y:.0f}" if r["key"] == "fall" else f"{y:.1f}" if abs(y) >= 10 else f"{y:.2f}"      # noqa: E731
        say(f"  {f(b):>10}{f(v):>10}{'' if note else ('≥' if d == '至少' else '≤') + f(x):>12}   {'记录' if note else '没测' if ok is None else '过' if ok else '没过'}  {r['名']}")
    return bad


def main(argv=None):
    a = argv or sys.argv[1:]
    if a[0] == "--sim":
        o = os.path.join(os.path.dirname(CARD), "sim.json"); json.dump({a[1]: like_real(json.load(open(a[2], encoding="utf-8"))[a[1]])}, open(o, "w", encoding="utf-8"), ensure_ascii=False, indent=1); return print("存在 " + o)
    ref, S = a[0], {}
    for p in a[1:]:
        z = json.load(open(p, encoding="utf-8")); names = [c["name"] for c in next(iter(z.values()))]; kind = "run" if any(n.startswith("真走真跑") for n in names) else "robot" if any(n.startswith("这台真机") for n in names) else "move" if any(n.startswith("跑，") for n in names) else "motor"
        for n, c in z.items():
            if kind in ("move", "run"):
                S.setdefault(n, {}).update({(kind, k): v for k, v in (by_kind if kind == "move" else by_run)(c).items()}); continue
            s = summary(c); S.setdefault(n, {})[kind, "fall"] = s.pop("fall")
            if kind == "robot":
                S[n].update(s)
    assert ref in S, f"结果里没有 {ref}"
    for n in S:
        if n != ref and ("shake" in S[n] or ("run", "shake") in S[n]):
            v, b = S[n], S[ref]; print(f"\n== {n} 和 {ref} 比 ==")
            if v.get("late_leg") is not None and b.get("late_leg") is not None:
                print(f"比人晚：腿 {v['late_leg']:.0f} ms（{ref} {b['late_leg']:.0f}），手 {v['late_arm']:.0f} ms（{ref} {b['late_arm']:.0f}）")
            if v.get("slack"):                                                      # 腿故意晚到的策略：脚踝、倾斜和它自己该到的位置比，两边都这样算
                print("腿是故意晚到的：脚踝、身体倾斜两项按“对齐以后”比"); v, b = ({**x, "ankle": x.get("ankle_own"), "tilt": x.get("tilt_own")} for x in (v, b))
            bad = grade(v, b, names=(n, ref)); print(f"{n}：" + ("全部过了，可以换" if not bad else f"{len(bad)} 项没过：" + "、".join(bad)))


if __name__ == "__main__":
    main()
