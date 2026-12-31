#!/usr/bin/env python3
"""全量重解的收尾，一段一段做：roto 的结果 → 50 Hz（实际时间，三次插值）→ 用 roto 自己的质检打分 → 没过的换个起点再解一次 → 写成训练用的片段。由 tools/retarget_all.sh 在 roto 的环境里调用。

    cd ~/roto_T800pro && PYTHONPATH=<本仓库>:tools .venv/bin/python <本仓库>/tools/retarget_finish.py --robot G1_FINAL --solved DIR --stems LIST --prefix roto_bones_seed_sym \
        --out CLIPS --final FINAL --log LOG.jsonl [--bvh-root DIR --old ~/roto_full_v2/clips --retry DIR] [--real-time] [--workers N]

  --solved     roto 的输出（落地处理过的）：DIR/<日期>/<名字>.npz；机器人动作重解的（--real-time）是 DIR/<名字>.npz，时间就是实际时间
  --old        以前的标签：第一次没过质检，或者肩关节顶在限位上，就从以前的姿势出发再解一次，两个结果里取代价低的（同一个目标函数，低的就是更好的解）
  --out        写 PartyMimic 格式的片段（只写过了质检的）；--final 放选中的 roto 结果（做重定向网络的配对用）
为什么用三次插值：roto 的结果是 26 帧/秒（实际时间），直线补到 50 Hz 会带出折线，腿的参考加速度多出一成左右；隔一帧补回来的误差是三次插值的 2～8 倍。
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


def again(stem, a, old):
    """从以前的标签出发再解一次（人体数据、机器人、目标函数都一样，只换起点）"""
    import roto
    from pico2g1.roto_clean import warm_from
    from roto.datasets import soma
    date, key = stem.split("__", 1); d = os.path.join(W["retry"], "solved", date); os.makedirs(d, exist_ok=True); dst = os.path.join(d, key + ".npz")
    z = np.load(old); p = np.concatenate((z["body_pos_w"][:, 0], z["body_quat_w"][:, 0], z["joint_pos"]), 1).astype(float); clip = soma.load_clip(os.path.join(W["bvh"], date, key + ".bvh"), W["robot"]); n = len(clip.source.targets)
    q0 = Q.resample(p, 1 / FPS, np.arange(n) * a["dt"])
    with warm_from(q0):
        roto.solve_clip(clip, W["robot"], dst)
    if W["ground"](stem) is None:
        raise RuntimeError("落地处理没有结果")
    return look(os.path.join(W["retry"], "grounded", date, key + ".npz"), False)


def one(job):
    stem, name, src, out, final, real = job; t0 = time.time(); r = dict(name=name)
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
        if not r["why"]:
            q = a["q"].astype(np.float32); p = os.path.join(out, name + ".npz"); np.savez(p + ".part.npz", fps=np.array([FPS]), joint_pos=q[:, 7:], body_pos_w=q[:, None, :3], body_quat_w=q[:, None, 3:7]); os.replace(p + ".part.npz", p)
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
            if r["why"] or os.path.exists(os.path.join(a.out, r["name"] + ".npz")):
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
    print(f"{a.prefix}：通过 {len(ok)} / {len(R)} 段；第一次没过或肩顶限位的 {len(f)} 段，换起点后改好 {sum(not r['why'] and r['used'] == 'again' for r in f)} 段，最后没过、不要的 {len(R) - len(ok)} 段")
    if len(D):
        print(f"  和以前的标签差（度，中位）：腿 {med(D[:, 0]):.1f}，左臂 {med(D[:, 1]):.1f}，右臂 {med(D[:, 2]):.1f}（{len(D)} 段）")
    import collections, re
    for w, n in collections.Counter(re.sub(r"[\d.]+", "#", r["why"]) for r in R if r["why"]).most_common(6):
        print(f"  没过：{w} {n} 段")


if __name__ == "__main__":
    main()
