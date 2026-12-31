#!/usr/bin/env python3
"""核对 ~/roto_full 的成品是不是符合 roto：用 roto 自己的质检函数（retarget/qa.py 的 trajectory_metrics）给最终的 50 Hz 片段打分。只读。由 tools/check_roto_full.sh 在 roto 的环境里调用。

roto 的硬约束：关节范围、关节速度、身体表面不进地；软约束：自碰撞、踩地时不滑。
每段查：
    陷地      身体表面（网格的凸包顶点，手是橡胶手）最深进地多少毫米
    超限、超速  关节角超出范围多少度；关节速度占模型上限的百分比
    自碰撞    身体不同部位互相穿进去多少毫米；超过 5 mm 的时间占比
    接触滑动  贴着地（5 mm 以内）的表面沿地面的速度，cm/s
    一致      和 roto 结果（any4hdmi 数据集，30 或 50 帧/秒）在同一时刻的差：说明转成 50 Hz 时没走样
抽查：--all-in 的清单（T4）和非 BONES 的全部查，其余 BONES 默认也全查（--sample 可以改成抽查）。跪爬、武术、极限动作另查“没过 roto 的原版”，作对照。
"""
import argparse
import csv
import json
import os
import sys
from multiprocessing import Pool

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(HERE, "..")]
from to_partymimic import G1_JOINTS, ROOT

W = {}
FAIL = dict(pen=5.0, over=0.5, speed=1.02, coll=5.0, diff=0.5)                 # 一段算不符合的界线：mm、度、倍、mm（roto 自己统计自碰撞用的也是 5 mm）、度


def init(robot_dir):
    import mujoco
    import roto
    from roto import kin
    rb = roto.load_robot(robot_dir); m = kin.load_model(rb.model_path); names = [m.joint(j).name for j in range(1, m.njnt)]
    if names != list(G1_JOINTS):
        raise SystemExit("roto 模型的关节顺序和 G1_JOINTS 不同")
    W.update(m=m, slots=rb.slots, vel=np.asarray(kin.velocity_limits(m), float).ravel()[-29:], roll=(G1_JOINTS.index("left_shoulder_roll_joint"), G1_JOINTS.index("right_shoulder_roll_joint")))


def metrics(q, fps):
    from roto.kin import point_positions
    from roto.retarget.qa import trajectory_metrics
    import mujoco
    m = W["m"]; e = np.zeros((len(q), 0, 3)); K = len(W["slots"]["body_names"]); q = q.copy(); q[:, 3:7] /= np.linalg.norm(q[:, 3:7], axis=1, keepdims=True)
    r = trajectory_metrics(m, q, fps, e, e, W["slots"], np.full((len(q), K, 3), 1.0)); v = np.abs(np.diff(q[:, 7:], axis=0)) * fps
    roll = np.degrees(np.maximum(q[:, 7 + W["roll"][0]], -q[:, 7 + W["roll"][1]]))
    return dict(pen=max(0.0, float(r["pen_max_mm"])), coll=float(r["selfcol_max_mm"]), coll_t=float(r["selfcol_frac"]), over=float(r["limit_viol_max_deg"]), slip=float(r["ground_slip_cms_mean"]), slip95=float(r["ground_slip_cms_p95"]), speed=float((v / W["vel"]).max()) if len(v) else 0.0, pin=float((roll > 127.5).mean()), sec=len(q) / fps)


def parts(q):
    """自碰撞超过 5 mm 的，分成和手有关的、和手无关的，各自最深多少 mm。"""
    import mujoco
    from roto.collision import tree_pairs
    m = W["m"]
    if "pairs" not in W:
        W["pairs"] = {tuple(sorted(p)) for p in tree_pairs(m).tolist()}; W["hand"] = {m.body(f"{s}_wrist_yaw_link").id for s in ("left", "right")}
    d = mujoco.MjData(m); o = [0.0, 0.0]
    for x in q:
        d.qpos[:] = x; mujoco.mj_kinematics(m, d); mujoco.mj_collision(m, d)
        for i in range(d.ncon):
            c = d.contact[i]; b = tuple(sorted((int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2]))))
            if c.dist < 0 and b in W["pairs"]:
                k = 0 if W["hand"] & set(b) else 1; o[k] = max(o[k], -1000 * float(c.dist))
    return dict(hand=o[0], other=o[1])


def resample(q, dt, t):
    from scipy.spatial.transform import Rotation, Slerp
    s = np.arange(len(q)) * dt; t = np.clip(t, 0, s[-1]); o = np.zeros((len(t), 36))
    for j in [0, 1, 2] + list(range(7, 36)):
        o[:, j] = np.interp(t, s, q[:, j])
    o[:, 3:7] = Slerp(s, Rotation.from_quat(q[:, [4, 5, 6, 3]]))(t).as_quat()[:, [3, 0, 1, 2]]; return o


def one(job):
    key, f, src, dt, order = job
    try:
        if f is None:                                                          # 对照：没过 roto 的原版
            q = np.load(src)["qpos"].astype(float)[:, order]; return dict(key=key, **metrics(q, 1.0 / dt))
        z = np.load(f); q = np.concatenate((z["body_pos_w"][:, 0], z["body_quat_w"][:, 0], z["joint_pos"]), 1).astype(float); fps = float(np.ravel(z["fps"])[0]); r = dict(key=key, **metrics(q, fps)); r.update(parts(q) if r["coll"] > FAIL["coll"] else dict(hand=0.0, other=0.0))
        if src is None:
            r["err"] = "找不到对应的 roto 结果"; return r
        s = np.load(src)["qpos"].astype(float)[:, order]; w = resample(s, dt, np.arange(len(q)) / fps)
        r["diff"] = float(np.degrees(np.abs(q[:, 7:] - w[:, 7:]).max())); r["diff_mm"] = float(1000 * np.abs(q[:, 2] - w[:, 2]).max()); r["len"] = float(abs((len(q) - 1) / fps - (len(s) - 1) * dt)); return r
    except Exception as e:
        return dict(key=key, err=f"{type(e).__name__}: {e}"[:200])


def index(ds):
    """any4hdmi 数据集 → {成品里的名字: 文件}, 每帧秒数, 列的顺序"""
    m = json.load(open(os.path.join(ds, "manifest.json"), encoding="utf-8")); n = list(m["qpos_names"]); root = os.path.join(ds, m.get("motions_subdir", "motions")); b = os.path.basename(os.path.normpath(ds)); o = {}
    for d, _, fs in os.walk(root, followlinks=True):
        for f in fs:
            if f.endswith(".npz"):
                o[b + "__" + os.path.normpath(os.path.join(os.path.relpath(d, root), f))[:-4].replace("/", "__")] = os.path.join(d, f)
    return o, float(m["timestep"]), [n.index(x) for x in ROOT + G1_JOINTS]


def why(r):
    if "err" in r:
        return r["err"]
    o = []
    if r["pen"] > FAIL["pen"]:
        o.append(f"陷地 {r['pen']:.0f} mm")
    if r["over"] > FAIL["over"]:
        o.append(f"超限 {r['over']:.1f}°")
    if r["speed"] > FAIL["speed"]:
        o.append(f"速度 {100 * r['speed']:.0f}%")
    if r["coll"] > FAIL["coll"]:
        o.append(f"自碰撞 {r['coll']:.0f} mm" + ("（手）" if r.get("hand", 0) >= r.get("other", 0) else "（不是手）"))
    if r.get("diff", 0) > FAIL["diff"] or r.get("len", 0) > 0.021:
        o.append(f"和 roto 结果差 {r.get('diff', 0):.1f}°、时长差 {r.get('len', 0):.2f} 秒")
    return "，".join(o)


def table(R, printer=print):
    G = {}
    for r in R:
        G.setdefault(r["key"].split("__")[0], []).append(r)
    p = lambda x: "{:.1f}/{:.1f}/{:.1f}".format(*np.percentile(x, (50, 99, 100)))
    printer(f"{'来源':<44}{'查了':>6}{'不符合':>6} | 陷地 mm（中位/99%/最大） | 自碰撞 mm | 自碰撞>5mm 时间 % | 超限 ° 最大 | 速度 % 最大 | 接触滑动 cm/s（中位/99%） | 肩顶限位时间 % | 和 roto 结果差 ° 最大")
    for g, x in sorted(G.items(), key=lambda v: -len(v[1])):
        k = [r for r in x if "pen" in r]
        if not k:
            printer(f"{g:<44}{len(x):>8} 全部读不了"); continue
        a = lambda n: np.array([r[n] for r in k]); s = a("sec"); sl = a("slip"); sl = sl[np.isfinite(sl)]
        printer(f"{g:<44}{len(x):>8}{sum(bool(why(r)) for r in x):>8} | {p(a('pen'))} | {p(a('coll'))} | {100 * (a('coll_t') * s).sum() / s.sum():.2f} | {a('over').max():.2f} | {100 * a('speed').max():.0f} | " + ("{:.1f}/{:.1f}".format(*np.percentile(sl, (50, 99))) if len(sl) else "-") + f" | {100 * (a('pin') * s).sum() / s.sum():.2f} | " + (f"{max(r['diff'] for r in k if 'diff' in r):.3f}" if any("diff" in r for r in k) else "-"))
    return G


def main(argv=None, printer=print):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("--full", required=True); ap.add_argument("--src", nargs="+", required=True, help="成品对应的 any4hdmi 数据集目录"); ap.add_argument("--before", nargs="*", default=[], help="没过 roto 的原版（同名数据集），作对照")
    ap.add_argument("--robot", required=True); ap.add_argument("--all-in", default=None); ap.add_argument("--only", default=None, help="只查这个清单里的片段"); ap.add_argument("--sample", type=int, default=10**9); ap.add_argument("--workers", type=int, default=48); ap.add_argument("--out", required=True); a = ap.parse_args(argv)
    ex = os.path.expanduser; clips = os.path.join(ex(a.full), "clips"); names = sorted(f[:-4] for f in os.listdir(clips) if f.endswith(".npz")); lines = lambda f: {x.split("\t")[0].strip() for x in open(ex(f), encoding="utf-8") if x.strip()}; bad0 = lines(os.path.join(a.full, "lists", "excluded.txt")); must = lines(a.all_in) if a.all_in else set()
    only = lines(a.only) if a.only else None; names = [n for n in names if only is None or n in only]; use = [n for n in names if n not in bad0]; big = [n for n in use if n.startswith("roto_bones_seed_sym__") and n not in must]; pick = set(np.random.default_rng(0).permutation(big)[: a.sample].tolist()); chosen = [n for n in use if n not in set(big) or n in pick]; I = {}
    for d in a.src:
        o, dt, order = index(ex(d)); I.update({k: (f, dt, order) for k, f in o.items()})
    miss = len(set(names) - set(I)), len(set(I) - set(names)); jobs = [(n, os.path.join(clips, n + ".npz"), *I.get(n, (None, 1.0, None))) for n in chosen]
    for d in a.before:
        o, dt, order = index(ex(d)); jobs += [("原版（没过 roto）" + k, None, f, dt, order) for k, f in o.items()]
    printer(f"成品 {len(names)} 段（在剔除名单里的 {len(set(names) & bad0)} 段不查）；这次查 {len(chosen)} 段：非 BONES 和 T4 全查，其余 BONES 查 {len(pick)} / {len(big)} 段。成品里多出来的 {miss[0]} 段，roto 结果里有、成品没有的 {miss[1]} 段")
    if a.workers > 1:
        with Pool(a.workers, init, (ex(a.robot),)) as pool:
            R = list(pool.imap_unordered(one, jobs, chunksize=8))
    else:
        init(ex(a.robot)); R = [one(j) for j in jobs]
    table(R, printer); mine = [r for r in R if not r["key"].startswith("原版")]; n = max(len(mine), 1); c = lambda f: (lambda x: f"{x} 段（{100 * x / n:.2f}%）")(sum(bool(f(r)) for r in mine if "pen" in r)); T = sum(r.get("sec", 0) for r in mine) or 1
    printer(f"\n结论（共 {len(mine)} 段）\n  关节超限　　　{c(lambda r: r['over'] > FAIL['over'])}\n  关节超速　　　{c(lambda r: r['speed'] > FAIL['speed'])}\n  身体陷地 >5 mm　{c(lambda r: r['pen'] > FAIL['pen'])}\n  自碰撞 >5 mm，和手有关　{c(lambda r: r['hand'] > FAIL['coll'])}\n  自碰撞 >5 mm，和手无关　{c(lambda r: r['other'] > FAIL['coll'])}\n  自碰撞 >5 mm 占总时间　{100 * sum(r.get('coll_t', 0) * r.get('sec', 0) for r in mine) / T:.2f}%\n  和 roto 结果对不上　{c(lambda r: r.get('diff', 0) > FAIL['diff'] or r.get('len', 0) > 0.021)}\n  读不了或找不到来源　{sum('err' in r for r in mine)} 段"); bad = sorted((r for r in mine if why(r)), key=lambda r: -r.get("pen", 1e9) - r.get("coll", 0))
    printer(f"\n不符合的 {len(bad)} / {len(mine)} 段（界线：陷地 {FAIL['pen']:.0f} mm、自碰撞 {FAIL['coll']:.0f} mm、超限 {FAIL['over']}°、速度 {100 * FAIL['speed']:.0f}%）" + ("，最差的：" if bad else ""))
    for r in bad[:25]:
        printer(f"  {r['key']}  {why(r)}")
    with open(ex(a.out), "w", newline="", encoding="utf-8") as fo:
        c = csv.writer(fo); F = ["key", "sec", "pen", "coll", "coll_t", "hand", "other", "over", "speed", "slip", "slip95", "pin", "diff", "diff_mm", "len"]; c.writerow(F + ["不符合"]); [c.writerow([r.get(k, "") for k in F] + [why(r)]) for r in sorted(R, key=lambda r: r["key"])]
    return R


if __name__ == "__main__":
    main()
