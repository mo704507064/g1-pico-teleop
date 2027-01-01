#!/usr/bin/env python3
"""在 A 上挑“真走真跑”考试的动作：都是 roto 从真人数据解出来的，踩地的脚不滑、整个人不飘，而且这些策略训练时都没见过。

    python integration/partymimic/run_exam_clips.py --roto ~/roto_full_v2 --out ~/policy_runs/exam_run [--each 3]
每类挑 --each 段（不同的人），文件名前面加类名；list.txt 是原来的名字，以后训练要避开这些（motion_set.py、train_policy.sh 会读）。只建链接。
为什么另出一场：原来考题里的“跑”是没戴脚踝追踪器的 GMR 结果，踩地的脚以身体速度的四成在滑、整个人飘在离地 2 厘米处，机器人不可能跟上，抬脚、走出的路都量不准。
"""
import argparse
import os
import re

import numpy as np

KINDS = (("直跑", r"^(jog|run)_forward_loop|^(jog|run)_ff_loop_(360|000)", 1.2), ("快跑", r"^sprint|^run_(loop|start|stop|like_crazy)|^panic_run", 2.0), ("弯道跑", r"^(jog|run)_arc_c", 1.0), ("跑着急转", r"^turn_(start_)?(jog|run)|^(jog|run)_(turn|avoid)|^(jog|run)_ff_loop_(180|225|270)", 0.8),
         ("起停", r"^(jog|run)_(forward|ff)_(start|stop)", 0.6), ("倒跑侧跑", r"^(jog|run)_(backward|sideway)", 0.8), ("走", r"^walk_(forward|ff)_loop|^walk_arc_c", 0.5), ("走着急转", r"^turn_(start_)?walk|^walk_(turn|avoid)|^walk_ff_loop_(180|225|270)", 0.3))
BONES = "roto_bones_seed_sym__"


def look(f):
    """→ 时长、前后 1 秒平均速度的 90% 分位；太短、有坏值给 None"""
    try:
        z = np.load(f, allow_pickle=False); p = z["body_pos_w"][:, 0].astype(float)
    except Exception:
        return None
    n = len(p)
    if n < 130 or n > 1200 or not np.isfinite(p).all() or not np.isfinite(z["joint_pos"]).all():
        return None
    i = np.arange(n); return n / 50, float(np.percentile(np.linalg.norm(p[np.minimum(i + 25, n - 1), :2] - p[np.maximum(i - 25, 0), :2], axis=1), 90))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("--roto", required=True); ap.add_argument("--out", required=True); ap.add_argument("--each", type=int, default=3); a = ap.parse_args(argv); roto, out = (os.path.abspath(os.path.expanduser(x)) for x in (a.roto, a.out))
    if os.path.isdir(out):
        return print(f"已经挑好：{out}（{len([f for f in os.listdir(out) if f.endswith('.npz')])} 段）")
    L = lambda n: {x.split("\t")[0].strip() for x in open(os.path.join(roto, "lists", n + ".txt"), encoding="utf-8") if x.strip()}; seen = L("t4") | L("holdout"); names = sorted(k for k in L("all") if k.startswith(BONES) and not k.endswith("_M") and k not in seen); got, used = [], set()
    for kind, rule, fast in KINDS:
        c = [k for k in names if re.search(rule, k.split("__")[2]) and k not in used]; pick, who = [], set()
        for k in [c[int(i)] for i in np.unique(np.linspace(0, len(c) - 1, 400).astype(int))] if c else []:                     # 均匀地看最多 400 段
            r = look(os.path.join(roto, "clips", k + ".npz"))
            if r and r[1] >= fast:
                pick.append((k, k.split("__")[-1], *r))
        pick = [pick[int(i)] for i in np.unique(np.linspace(0, len(pick) - 1, 4 * a.each).astype(int))] if pick else []; n = 0
        for k, person, sec, v in pick:
            if n < a.each and person not in who:
                who.add(person); used.add(k); got.append((kind, k, sec, v)); n += 1
        print(f"  {kind}：能用的 {len(c)} 段里挑了 {n} 段" + "".join(f"\n      {x[1][len(BONES):]}（{x[2]:.0f} 秒，{x[3]:.1f} m/s）" for x in got if x[0] == kind))
    if len(got) < 2 * a.each:
        raise SystemExit("!! 挑到的太少：这台机器上的 roto_full_v2 和预期不同，把上面几行发给我")
    os.makedirs(out + ".part"); [os.symlink(os.path.join(roto, "clips", k + ".npz"), os.path.join(out + ".part", f"{kind}__{k}.npz")) for kind, k, _, _ in got]; open(os.path.join(out + ".part", "list.txt"), "w", encoding="utf-8").write("".join(k + "\n" for _, k, _, _ in got)); os.rename(out + ".part", out); print(f"共 {len(got)} 段 → {out}")


if __name__ == "__main__":
    main()
