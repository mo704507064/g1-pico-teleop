#!/usr/bin/env python3
"""从真机记录算出参数表 robot/g1.json（格式和用法见 pico2g1/robot_file.py）。

    python3 tools/robot_from_logs.py --models g1_live/models --walk logs/a.npz logs/b.npz --hung logs/a_motor_fit.npz --weight 34.1 --out robot/g1.json

--walk    走路或站立的记录（g1_live/record.py 存的 .npz；同名的 _pico.npz 在旁边就一起算断流）。每份至少 60 秒跟随
--hung    吊着量电机的拟合结果（check.sh motor 存的 _fit.npz）
--weight  称出来的总重（公斤，连电池和手）。没称就按模型的 33.3 公斤，“出力”会跟着差同样的比例
怎么算：
    刚度、阻尼   报告的力矩 = kp·(指令 − 角度) − kd·速度，直接对记录做最小二乘。看的是电机照不照指令办
    出力、干摩擦 慢动作时，重力 = 出力 × 报告的力矩 + 干摩擦 + 脚底的支撑力；把支撑力消掉再拟合。看的是报告的力有多少真的到了关节上
                 髋俯仰、膝、踝俯仰能这样算；髋侧摆、髋旋、踝侧摆不行（两脚之间互相较劲的力看不出来，仿真里真值是 1 也只算出 0.7），前两个按髋俯仰和膝的平均
                 用仿真数据核对过：真值 0.8–1 时，算出来的偏低 3–6%，CAL 就是这个修正；踝的干摩擦会低估一些
    几份记录取中位数；差得多的关节会列出来。吊着量的刚度 = 出力 × 刚度（不受体重影响），两边差超过 10% 就提醒
不猜：没量到的关节出力按 1，表里写明“没量”。
"""
import argparse
import json
import os
import sys

import numpy as np

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); sys.path.insert(0, R)
from pico2g1.robot_file import groups                                                   # noqa: E402

LEGS = ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll"); CAL = {0: 1.03, 3: 1.045, 4: 1.06}; XML = os.path.join(R, "assets", "g1_train_collision.xml")


def read(path, c):
    """一份记录 → q、qd、tau、cmd、kp、kd、quat（wxyz）、w，只留跟随的拍；cmd 是上一拍发出、这一拍读状态时已经生效的那个"""
    z = np.load(path, allow_pickle=False)
    if "X" in z.files:
        from g1_live.record import COL
        X = z["X"]; f = z["mode"] == "follow"; g = lambda k: X[:, COL[k]]; o = dict(q=g("q"), qd=g("qd"), tau=g("tau"), quat=g("quat"), w=g("omega"), cmd=np.r_[g("cmd")[:1], g("cmd")[:-1]], gain=np.r_[X[:1, COL["kp"]], X[:-1, COL["kp"]]] / c["kp"][0])
    else:                                                                              # 12-29 那次测试转出来的格式
        f = z["mode"] == "policy"; assert [str(n) for n in z["names"]] == c["joints"], "关节顺序不同"; o = dict(q=z["q"], qd=z["qd"], tau=z["tau"], quat=z["quat"], w=z["w"], cmd=np.r_[z["cmd"][:1], z["cmd"][:-1]], gain=np.ones(len(z["q"])))
    i = np.flatnonzero(f & (o["gain"] > .99)); i = i[100:-50]; return {k: np.asarray(v, float)[i] for k, v in o.items()}


def drive(d, c):
    """每个关节照指令办得准不准：(刚度倍数, 阻尼倍数, R²)"""
    kp, kd = np.array(c["kp"]), np.array(c["kd"]); out = []
    for j in range(29):
        Y = d["tau"][:, j]; X = np.stack((d["cmd"][:, j] - d["q"][:, j], -d["qd"][:, j], np.ones(len(Y))), 1); s, *_ = np.linalg.lstsq(X, Y, rcond=None); out.append((s[0] / kp[j], s[1] / kd[j], 1 - ((X @ s - Y) ** 2).sum() / max(((Y - Y.mean()) ** 2).sum(), 1e-9)))
    return np.array(out)


def torque(d, names, weight=None, blocks=12, seed=0):
    """腿上六种关节的出力和干摩擦：(6, 6) 列 = 出力、5%、95%、干摩擦、5%、95%；还有用了多少拍、R²"""
    import mujoco
    from scipy.linalg import null_space
    m = mujoco.MjModel.from_xml_path(XML); k = weight / float(m.body_subtreemass[1]) if weight else 1.0; m.body_mass[:] *= k; m.body_inertia[:] *= k; a = mujoco.MjData(m); qa = [m.joint(n).qposadr[0] for n in names]; va = np.array([m.joint(n).dofadr[0] for n in names]); F = [m.body(s + "_ankle_roll_link").id for s in ("left", "right")]
    K = np.ones(5) / 5; sm = lambda x: np.apply_along_axis(lambda y: np.convolve(y, K, "same"), 0, x); v, t = sm(d["qd"]), sm(d["tau"]); acc = np.abs(np.gradient(v, axis=0) * 50)[:, :12].max(1); ok = np.flatnonzero((np.abs(v[:, :12]).max(1) < .6) & (acc < 3) & (np.abs(d["w"]).max(1) < .25)); A, B = [], []; jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv)); use = np.r_[np.arange(6), va[:12]]
    if len(ok) < 600:
        return None, len(ok), 0.0
    for i in ok[:: max(1, len(ok) // 3000)]:
        a.qpos[:] = 0; a.qpos[3:7] = d["quat"][i]; a.qpos[qa] = d["q"][i]; a.qvel[:] = 0; mujoco.mj_forward(m, a); J = []
        for f in F:
            mujoco.mj_jacBody(m, a, jp, jr, f); J += [jp.copy(), jr.copy()]
        U = null_space(np.vstack(J)[:, use]); T = np.zeros((18, 12))
        for q in range(6):
            for s in (q, q + 6):
                T[6 + s, q] = t[i, s]; T[6 + s, 6 + q] = -np.tanh(v[i, s] / .03)
        A.append(U.T @ T); B.append(U.T @ a.qfrc_bias[use])

    def fit(I):
        X, y = np.vstack([A[i] for i in I]), np.concatenate([B[i] for i in I]); s, *_ = np.linalg.lstsq(X, y, rcond=None); return s, 1 - ((X @ s - y) ** 2).sum() / (y ** 2).sum()
    s, r2 = fit(range(len(A))); P = np.array_split(np.arange(len(A)), blocks); rng = np.random.default_rng(seed); b = np.array([fit(np.concatenate([P[j] for j in rng.integers(0, blocks, blocks)]))[0] for _ in range(200)]); lo, hi = np.percentile(b, [5, 95], 0); return np.stack((s[:6], lo[:6], hi[:6], s[6:], lo[6:], hi[6:]), 1), len(ok), float(r2)


def build(c, walks, hung=(), weight=None, stall=None, lag=None, say=print):
    names = c["joints"]; J = {n: dict(effort=1.0, kp=1.0, kd=1.0, dry=0.0, 出力量过=False) for n in names}; D, E, note, sec = [], [], [], 0.0
    for p in walks:
        d = read(p, c); n = len(d["q"]); sec += n / 50; x = drive(d, c); D.append(x); e, k, r2 = torque(d, names, weight); say(f"{os.path.basename(p)}：跟随 {n / 50:.0f} 秒；刚度倍数中位 {np.median(x[:, 0]):.2f}，阻尼倍数 {x[:, 1].min():.2f}–{x[:, 1].max():.2f}（腿的拟合 R² 最低 {x[:12, 2].min():.3f}）；慢动作 {k} 拍" + ("，太少，算不了出力" if e is None else f"，出力拟合 R² {r2:.3f}"))
        if x[:12, 2].min() < .99:
            note.append(f"{os.path.basename(p)} 的拟合 R² 只有 {x[:12, 2].min():.3f}（真机一般在 0.998 以上）：读数噪声大或指令对不上时刻，刚度、阻尼会偏低，不要用这份")
        if e is not None:
            E.append(e)
            for q in range(6):
                say(f"    {LEGS[q]:<12} 出力 {e[q, 0]:.2f}（{e[q, 1]:.2f}–{e[q, 2]:.2f}） 干摩擦 {e[q, 3]:.1f} N·m（{e[q, 4]:.1f}–{e[q, 5]:.1f}）")
    if D:
        D = np.array(D); x = np.median(D, 0); sym = lambda y: np.array([np.mean([y[names.index(n)], y[names.index(n.replace("left_", "@").replace("right_", "left_").replace("@", "right_"))]]) for n in names])
        for j, (a, b) in enumerate(zip(sym(x[:, 0]), sym(x[:, 1]))):
            J[names[j]].update(kp=round(float(a), 3), kd=round(float(b), 3))
            if len(D) > 1 and np.ptp(D[:, j, 1]) > .15 * D[:, j, 1].mean():
                note.append(f"{names[j]} 的阻尼几份记录对不上：{np.round(D[:, j, 1], 2).tolist()}")
    if E:
        E = np.array(E); e = np.median(E, 0); val = {q: float(np.clip(e[q, 0] * k, .5, 1.0)) for q, k in CAL.items() if e[q, 2] - e[q, 1] < .2 and .5 < e[q, 0] < 1.15}; ref = np.mean([val[q] for q in (0, 3) if q in val]) if 0 in val or 3 in val else None
        for n in names[:12]:
            q = next(i for i, k in enumerate(LEGS) if k in n)
            if q in val:
                J[n].update(effort=round(val[q], 3), 出力量过=True)
            elif q in (0, 1, 2, 3) and ref is not None:
                J[n].update(effort=round(float(ref), 3))
            J[n].update(dry=round(float(np.clip(e[q, 3], 0, 5)), 2))
        note.append("只有髋俯仰、膝、踝俯仰的出力是算出来的；髋侧摆、髋旋按前两个的平均，踝侧摆、腰、手臂按 1。吊着量过就都有了") if not hung else None
    for n, g in zip(names, groups(names)):
        if g >= 2:
            J[n]["dry"] = {2: .3, 3: .15}[int(g)]                                       # 腰、手臂没法从站立里算，先用小数；吊着量过就换掉
    H = []
    for p in hung:
        t = np.load(p, allow_pickle=False)["table"]; H.append(t); assert len(t), p
    for j, n in enumerate(names):
        r = np.array([t[t[:, 0] == j][0] for t in H if (t[:, 0] == j).any()])
        if len(r):
            r = np.median(r, 0); a = J[n]["effort"] * J[n]["kp"]; bad = J[n]["出力量过"] and abs(r[3] / a - 1) > .1
            if bad:
                note.append(f"{n}：走路算出来的刚度×出力 {a:.2f}，吊着量的 {r[3]:.2f}，差 {100 * (r[3] / a - 1):+.0f}%。{'先称重再看' if not weight else '用吊着量的'}")
            J[n].update(effort=round(float(np.clip(r[3] / J[n]["kp"], .5, 1.05)), 3), kd=round(float(np.clip(r[4] / max(r[3], .3), .3, 2.6)), 3), dry=round(float(r[5]), 2), 出力量过=True)
    ms = [t[:, 1] + t[:, 2] for t in H]; lag = float(np.median(np.concatenate(ms))) if ms else lag
    S = dict(per_min=0.0, ms=[60, 60]); T, n60 = 0.0, []
    for p in walks:
        o = os.path.splitext(p)[0] + "_pico.npz"
        if os.path.exists(o):
            d = np.diff(np.maximum.accumulate(np.load(o)["recv_mono_ns"].astype(np.int64))) * 1e-6; T += d.sum() / 6e4; n60 += [float(x) for x in d if x >= 60]
    if T > 0:
        S = dict(per_min=round(len(n60) / T, 2), ms=[round(float(x)) for x in np.quantile(n60, np.linspace(0, 1, 9))] if n60 else [60, 60])
    elif stall:
        S = stall
    if lag is None:
        lag = 12.0; note.append("滞后没量过，先按 12 ms")
    if not weight:
        note.append("没称重，按 33.3 公斤算；实际每重 1%，“出力”就应该大约高 1%")
    return dict(格式=1, 说明="由 tools/robot_from_logs.py 生成，含义见 pico2g1/robot_file.py；不要手改", evidence=dict(walks=len(D), hung=len(H), seconds=round(sec), files=[os.path.basename(p) for p in list(walks) + list(hung)]), weight_kg=weight, lag_ms=round(lag, 1), stall=S, 提醒=note, joints=J)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("--models", required=True); ap.add_argument("--walk", nargs="*", default=[]); ap.add_argument("--hung", nargs="*", default=[]); ap.add_argument("--weight", type=float); ap.add_argument("--lag", type=float, help="没有吊着量的结果时，手工给的滞后（毫秒）"); ap.add_argument("--stall", help="没有 _pico.npz 时手工给：每分钟次数:毫秒,毫秒,…（从短到长的分位数）"); ap.add_argument("--out", default=os.path.join(R, "robot", "g1.json")); a = ap.parse_args()
    if not a.walk and not a.hung:
        ap.error("至少给一份记录")
    s = None
    if a.stall:
        k, v = a.stall.split(":"); s = dict(per_min=float(k), ms=[float(x) for x in v.split(",")])
    o = build(json.load(open(os.path.join(a.models, "policy.json"))), a.walk, a.hung, a.weight, s, a.lag); json.dump(o, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1); print(f"\n存在 {a.out}：走路 {o['evidence']['walks']} 份，吊着 {o['evidence']['hung']} 份，滞后 {o['lag_ms']} ms，断流每分钟 {o['stall']['per_min']} 次")
    for x in o["提醒"]:
        print("注意：" + x)


if __name__ == "__main__":
    main()
