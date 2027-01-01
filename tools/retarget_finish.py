#!/usr/bin/env python3
"""全量重解的收尾，一段一段做：roto 的结果 → 50 Hz（实际时间，三次插值）→ 用 roto 自己的质检打分 → 没过的换个起点再解一次 → 写成训练用的片段。由 tools/retarget_all.sh 在 roto 的环境里调用。

    cd ~/roto_T800pro && PYTHONPATH=<本仓库>:tools .venv/bin/python <本仓库>/tools/retarget_finish.py --robot G1_FINAL --solved DIR --stems LIST --prefix roto_bones_seed_sym \
        --out CLIPS --final FINAL --log LOG.jsonl [--bvh-root DIR --old ~/roto_full_v2/clips --retry DIR] [--real-time] [--workers N]

  --solved     roto 的输出（落地处理过的）：DIR/<日期>/<名字>.npz；机器人动作重解的（--real-time）是 DIR/<名字>.npz，时间就是实际时间
  --old        以前的标签：第一次没过质检，或者肩关节顶在限位上，就从以前的姿势出发再解一次，两个结果里取代价低的（同一个目标函数，低的就是更好的解）
  --out        写 PartyMimic 格式的片段（只写过了质检的）；--final 放选中的 roto 结果（做重定向网络的配对用）
为什么用三次插值：roto 的结果是 26 帧/秒（实际时间），直线补到 50 Hz 会带出折线，腿的参考加速度多出一成左右；隔一帧补回来的误差是三次插值的 2～8 倍。
只坏一下的不整段丢：长动作里常有一两帧手碰到身体（34 秒里 1 帧也会让整段不合格）。坏的帧前后各去掉 0.2 秒，剩下不短于 2 秒的各成一段，名字后面加 __cut1、__cut2……；剩不到六成的说明整段都不好，不要。
中断后重跑：--log 里有的跳过。
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(HERE, "..")]
import check_roto_full as Q

FPS = 50.0; PIN = 0.2                                                          # 肩横滚顶在限位上累计超过 0.2 秒，就换个起点试一次
SPREAD, LEAST, KEEP = 10, 100, 0.6                                          # 剪坏帧：前后各多剪几帧、留下的最短几帧（50 帧/秒）、至少要剩下多少
VER = 2                                                                        # 规则改过就加 1：以前没过的重新看一遍（不重解）
W = {}


def to_50hz(q, dt, lo=None, hi=None):
    """(T, 36)、每帧 dt 秒 → 50 Hz：位置、关节用三次样条，朝向用旋转样条；关节夹在活动范围里（样条在限位附近可能冒出一点点）"""
    from scipy.interpolate import CubicSpline
    from scipy.spatial.transform import Rotation, RotationSpline
    q = np.asarray(q, np.float64); t = np.arange(len(q)) * dt; n = int(np.floor((len(q) - 1) * dt * FPS + 1e-9)) + 1; x = np.minimum(np.arange(n) / FPS, t[-1]); o = np.zeros((n, q.shape[1]))
    c = [0, 1, 2] + list(range(7, q.shape[1])); o[:, c] = CubicSpline(t, q[:, c])(x); o[:, 3:7] = RotationSpline(t, Rotation.from_quat(q[:, [4, 5, 6, 3]]))(x).as_quat()[:, [3, 0, 1, 2]]
    s = np.sign((o[1:, 3:7] * o[:-1, 3:7]).sum(1)); o[1:, 3:7] *= np.cumprod(np.where(s == 0, 1, s))[:, None]
    if lo is not None:
        o[:, 7:] = np.clip(o[:, 7:], lo, hi)
    return o


def init(robot, bvh, old, retry):
    import roto
    Q.init(robot); m = Q.W["m"]; W.update(robot=roto.load_robot(robot), bvh=bvh, old=old, retry=retry, lo=m.jnt_range[1:, 0].copy(), hi=m.jnt_range[1:, 1].copy())
    if retry:
        from pathlib import Path
        import ground_clips as G
        import mujoco
        names = np.asarray(W["robot"].slots["floor_body_names"]).astype(str)
        G.CTX.update(out=Path(retry) / "solved", dest=Path(retry) / "grounded", window=0.3, model=m, data=mujoco.MjData(m), root=int(m.jnt_bodyid[0]), body=np.array([m.body(n).id for n in names]), local=np.asarray(W["robot"].slots["floor_local_pos"], dtype=np.float64)); W["ground"] = G.ground


def look(f, real):
    """一个 roto 结果 → 50 Hz 的动作、质检、代价"""
    z = np.load(f, allow_pickle=False); i = json.loads(str(z["info"])); q = z["qpos"].astype(np.float64); fps = float(z["fps"]); dt = 1 / fps if real else 1 / (fps * np.sqrt(float(i["scale"])))
    x = to_50hz(q, dt, W["lo"], W["hi"]); r = Q.metrics(x, FPS); r.update(Q.parts(x) if r["coll"] > Q.FAIL["coll"] else dict(hand=0.0, other=0.0)); return dict(f=f, q=x, r=r, dt=dt, why=Q.why(r), cost=float(i["final"]["f"]), pin=r["pin"] * r["sec"], n=len(q))


def bad_frames(q):
    """哪几帧让这段不合格（和 Q.why 同样的量法、同样的界线）→ (T,) 真假"""
    import mujoco
    from roto.retarget import qa
    m, S = Q.W["m"], Q.W["slots"]; b = np.array([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, str(n)) for n in S["body_names"]]); t = qa._robot_tracks(m, q, S["foot_body_names"], b, np.asarray(S["local_pos"], dtype=np.float64), qa.FLOOR); j = q[:, 7:]
    bad = (-1000 * t[0] > Q.FAIL["pen"]) | (1000 * t[2] > Q.FAIL["coll"]) | (np.degrees(np.maximum(W["lo"] - j, j - W["hi"])).max(1) > Q.FAIL["over"]); v = (np.abs(np.diff(j, axis=0)) * FPS / Q.W["vel"]).max(1) > Q.FAIL["speed"]; bad[1:] |= v; bad[:-1] |= v; return bad


def pieces(q):
    """剪掉坏的帧和前后各 SPREAD 帧 → [(起, 止), ...]；剩下的太少就是空的"""
    w = np.convolve(bad_frames(q), np.ones(2 * SPREAD + 1), "same") > 0.5; e = np.flatnonzero(np.diff(np.r_[0, ~w, 0])); S = [(int(a), int(b)) for a, b in zip(e[::2], e[1::2]) if b - a >= LEAST and not Q.why(Q.metrics(q[a:b], FPS))]
    return S if sum(b - a for a, b in S) >= KEEP * len(q) else []


def crop_pair(src, dst, t0, t1):
    """转换网络的配对也剪成同样的一截（秒）：两条时间轴各取各的，起点差不到一帧，所以把时刻也存下来"""
    z = dict(np.load(src)); o = {k: v for k, v in z.items() if k not in ("P", "qpos", "dt_h", "dt_r")}
    for x, d, t in (("P", "dt_h", "t_h"), ("qpos", "dt_r", "t_r")):
        k = np.arange(len(z[x])); k = k[(k * float(z[d]) >= t0 - 1e-9) & (k * float(z[d]) <= t1 + 1e-9)]; o[x] = z[x][k]; o[t] = k * float(z[d]) - t0
    np.savez_compressed(dst, **o); return min(o["t_h"][-1], o["t_r"][-1])


def again(stem, a, old):
    """从以前的标签出发再解一次（人体数据、机器人、目标函数都一样，只换起点）"""
    import roto
    from pico2g1.roto_clean import warm_from
    from roto.datasets import soma
    date, key = stem.split("__", 1); d = os.path.join(W["retry"], "solved", date); os.makedirs(d, exist_ok=True); dst = os.path.join(d, key + ".npz"); g = os.path.join(W["retry"], "grounded", date, key + ".npz")
    if os.path.exists(g):                                                      # 上次已经解过
        return look(g, False)
    z = np.load(old); p = np.concatenate((z["body_pos_w"][:, 0], z["body_quat_w"][:, 0], z["joint_pos"]), 1).astype(float); clip = soma.load_clip(os.path.join(W["bvh"], date, key + ".bvh"), W["robot"]); n = len(clip.source.targets)
    q0 = Q.resample(p, 1 / FPS, np.arange(n) * a["dt"])
    with warm_from(q0):
        roto.solve_clip(clip, W["robot"], dst)
    if W["ground"](stem) is None:
        raise RuntimeError("落地处理没有结果")
    return look(g, False)


def made(r):
    """这条记录写出了哪些片段"""
    return [f"{r['name']}__cut{k}" for k in range(1, len(r["cut"]) + 1)] if r.get("cut") else [r["name"]]


def one(job):
    stem, name, src, out, final, real = job; t0 = time.time(); r = dict(name=name, v=VER)
    try:
        a = look(src, real); r["first"] = a["why"] or (f"肩顶限位 {a['pin']:.1f} 秒" if a["pin"] > PIN else ""); old = os.path.join(W["old"], name + ".npz") if W["old"] else None; r["used"] = "first"
        if r["first"] and not real and old and os.path.exists(old):
            try:
                b = again(stem, a, old); r["cost"] = [a["cost"], b["cost"]]
                if (bool(b["why"]), b["cost"]) < (bool(a["why"]), a["cost"]):
                    a, r["used"] = b, "again"
            except Exception as e:
                r["again_error"] = f"{type(e).__name__}: {e}"[:160]
        r.update(why=a["why"], pin_s=round(a["pin"], 2), **{k: round(float(v), 3) for k, v in a["r"].items() if np.isfinite(v)})
        if old and os.path.exists(old):                                        # 和以前的标签差多少（只报数）
            z = np.load(old); n = min(len(z["joint_pos"]), len(a["q"])); d = np.degrees(a["q"][:n, 7:] - z["joint_pos"][:n]); g = lambda s: round(float(np.sqrt(np.mean(d[:, s] ** 2))), 2); r["diff"] = [g(slice(0, 12)), g(slice(15, 22)), g(slice(22, 29))]
        if len(a["q"]) < 25:
            r["why"] = "不到 0.5 秒"
        if r["why"] and len(a["q"]) >= LEAST:
            S = pieces(a["q"])
            if S:
                r.update(bad=r["why"], why="", cut=S)
        if not r["why"]:
            for n, (i, j) in zip(made(r), r.get("cut") or [(0, len(a["q"]))]):
                q = a["q"][i:j].astype(np.float32); p = os.path.join(out, n + ".npz"); np.savez(p + ".part.npz", fps=np.array([FPS]), joint_pos=q[:, 7:], body_pos_w=q[:, None, :3], body_quat_w=q[:, None, 3:7]); os.replace(p + ".part.npz", p)
            if final:
                date, key = stem.split("__", 1); d = os.path.join(final, date); os.makedirs(d, exist_ok=True); p = os.path.join(d, key + ".npz")
                if not os.path.exists(p):
                    os.link(a["f"], p)
    except Exception as e:
        r["why"] = f"出错：{type(e).__name__}: {e}"[:200]
    r["t"] = round(time.time() - t0, 1); return r


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("--robot", required=True); ap.add_argument("--solved", required=True); ap.add_argument("--stems", required=True); ap.add_argument("--prefix", required=True); ap.add_argument("--out", required=True); ap.add_argument("--final", default=None)
    ap.add_argument("--log", required=True); ap.add_argument("--bvh-root", default=None); ap.add_argument("--old", default=None); ap.add_argument("--retry", default=None); ap.add_argument("--real-time", action="store_true"); ap.add_argument("--workers", type=int, default=8); a = ap.parse_args(argv)
    S = [x.strip() for x in open(a.stems, encoding="utf-8") if x.strip()]; done = set(); os.makedirs(a.out, exist_ok=True)
    if os.path.exists(a.log):
        for x in open(a.log, encoding="utf-8"):
            try:
                r = json.loads(x)
            except ValueError:
                continue
            if (r["why"] and r.get("v") == VER) or (not r["why"] and all(os.path.exists(os.path.join(a.out, n + ".npz")) for n in made(r))):
                done.add(r["name"])
    J = []
    for s in S:
        f = os.path.join(a.solved, s + ".npz") if a.real_time else os.path.join(a.solved, *s.split("__", 1)) + ".npz"; n = f"{a.prefix}__{s}"
        if n not in done:
            J.append((s, n, f, a.out, a.final, a.real_time))
    print(f"{a.prefix}：{len(S)} 段，已经做过 {len(S) - len(J)} 段，这次 {len(J)} 段，{a.workers} 个进程", flush=True); I = (a.robot, a.bvh_root, None if a.real_time else a.old, None if a.real_time else a.retry)
    init(*I); t0 = time.time()                                                 # 先在这里试一次：环境不对就直接报错，不让子进程反复重启
    with open(a.log, "a", encoding="utf-8") as log, Pool(a.workers, init, I) as p:
        for k, r in enumerate(p.imap_unordered(one, J, chunksize=1), 1):
            log.write(json.dumps(r, ensure_ascii=False) + "\n"); log.flush()
            if k % 2000 == 0 or k == len(J):
                e = time.time() - t0; print(f"  {k}/{len(J)}，用了 {e / 60:.0f} 分钟，还要约 {e / k * (len(J) - k) / 60:.0f} 分钟", flush=True)
    R = {}
    for x in open(a.log, encoding="utf-8"):
        try:
            r = json.loads(x); R[r["name"]] = r
        except ValueError:
            pass
    R = [R[f"{a.prefix}__{s}"] for s in S if f"{a.prefix}__{s}" in R]; ok = [r for r in R if not r["why"]]; f = [r for r in R if r.get("first")]; med = lambda x: float(np.median(x)) if len(x) else float("nan"); D = np.array([r["diff"] for r in ok if "diff" in r])
    c = [r for r in ok if r.get("cut")]; print(f"{a.prefix}：通过 {len(ok)} / {len(R)} 段；第一次没过或肩顶限位的 {len(f)} 段，换起点后改好 {sum(not r['why'] and not r.get('cut') and r['used'] == 'again' for r in f)} 段，只剪掉坏的那一下的 {len(c)} 段（留下 {100 * sum(j - i for r in c for i, j in r['cut']) / FPS / max(sum(r['sec'] for r in c), 1e-9):.0f}%），不要的 {len(R) - len(ok)} 段")
    if len(D):
        print(f"  和以前的标签差（度，中位）：腿 {med(D[:, 0]):.1f}，左臂 {med(D[:, 1]):.1f}，右臂 {med(D[:, 2]):.1f}（{len(D)} 段）")
    import collections, re
    for w, n in collections.Counter(re.sub(r"[\d.]+", "#", r["why"]) for r in R if r["why"]).most_common(6):
        print(f"  没过：{w} {n} 段")


if __name__ == "__main__":
    main()
