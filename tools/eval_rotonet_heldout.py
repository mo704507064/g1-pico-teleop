#!/usr/bin/env python3
"""几个网络文件在“同一批留出片段”上的评估：和训练脚本结束时的评估是同一套代码、同样的片段、同样的截取，只是可以给多个网络并排比。

    python3 tools/eval_rotonet_heldout.py --ckpt ~/rotonet_runs/full_v1/rotonet_chain.pt ~/rotonet_runs/mid_v4/rotonet_chain.pt \
        --pairs ~/roto_pairs ~/roto_pairs_v2/roto_lafan1 ~/roto_pairs_v2/roto_100style ~/roto_pairs_v2/small --mjcf <g1_retarget.xml>

--pairs、--max-check-mm、--val-frac、--seed、--eval-clips 要和“划分留出片段的那次训练”相同（默认值就是 full_v1 用的），这样留出的片段才是同一批。
留出是按片段名的哈希定的，所以用同一个种子训练的其他网络（哪怕用的数据少）也没有用这些片段训练过。
要读入全部配对才能确定留出的是哪些，十几万段要几分钟。
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

KEYS = (("open_loop_ankle_rms_mm", "脚踝 开环"), ("current_frame_ankle_rms_mm", "脚踝 闭环"), ("current_frame_ankle_p99_mm", "脚踝 99%"),
        ("current_frame_stance_slide_cm_s", "滑动"), ("label_stance_slide_cm_s", "标签滑动"), ("current_frame_leg_accel_ratio", "加速度比"))


def main(argv=None, printer=print):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True, nargs="+"); ap.add_argument("--pairs", required=True, nargs="+"); ap.add_argument("--mjcf", required=True)
    ap.add_argument("--max-check-mm", type=float, default=35.0); ap.add_argument("--val-frac", type=float, default=0.02)
    ap.add_argument("--eval-clips", type=int, default=200); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--groups", nargs="*", default=None, help="只评估这些数据集（片段的选取不受影响）"); ap.add_argument("--limit", type=int, default=None, help="只为试工具")
    ap.add_argument("--also-no-anchor", action="store_true", help="每个数据集另外评一次“不做支撑脚定根”")
    ap.add_argument("--fix-human", action="store_true", help="先修正人体这边的腿长和地面高度（见 train_rotonet.repair_pairs）；新旧网络在同一批修正后的片段上比")
    ap.add_argument("--low", action="store_true", help="每个数据集另外挑出低姿态（跪、爬、趴、躺）超过两成的留出片段，只统计低姿态的时刻")
    ap.add_argument("--pico-feet", action="store_true", help="有真人数据的数据集另外评三种输入：只过 foot_hold（真机的做法，好数据会被它带偏多少）；踩着的脚像 PICO 那样拖走 35%；拖走 35% 再过 foot_hold")
    ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    import torch
    import pico2g1.rotonet as RN
    import pico2g1.train_rotonet as TR
    torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
    pairs = TR.load_pairs([os.path.expanduser(d) for d in a.pairs], max_check_mm=a.max_check_mm, qpos_dtype=np.float32, printer=printer, limit=a.limit)
    val, train = [], []
    for g in sorted({p["group"] for p in pairs}):
        ps = [p for p in pairs if p["group"] == g]
        tr_, va_ = TR.split_by_motion(ps, max(a.val_frac, min(0.2, 20.0 / max(len(ps), 1))), a.seed)
        train += tr_; val += va_
    if a.fix_human:                                                        # 没站着的片段要借用同一次录制、同一数据集的地面高度，所以连训练片段一起过一遍
        nt = len(train)
        val = [p for p in TR.repair_pairs([dict(p, _val=i >= nt) for i, p in enumerate(train + val)], printer=printer) if p["_val"]]
    del pairs, train
    cks = {}
    for path in a.ckpt:
        ck = torch.load(os.path.expanduser(path), map_location="cpu", weights_only=False)
        cks[os.path.basename(os.path.dirname(os.path.abspath(os.path.expanduser(path))))] = ck
    rng = np.random.default_rng(a.seed); res = {}
    for g in sorted({p["group"] for p in val}):                             # 和训练脚本同样的顺序、同一串随机数：选出的片段和截取的位置完全相同
        ps = [p for p in val if p["group"] == g]
        pick = [TR.crop_pair(ps[i], 20.0, rng) for i in rng.permutation(len(ps))[:a.eval_clips]]
        if a.groups and g not in a.groups:
            continue
        conds = ((("", {}), ("，骨架改成 PICO 的比例", dict(pico_like=True))) if g == "bones_seed" else (("", {}),))
        if a.also_no_anchor:                                               # 支撑脚定根在趴地、爬行时可能把没踩实的脚当成支撑脚：关掉再评一次作对照
            conds = conds + (("，不做支撑脚定根", dict(anchor=False)),)
        if a.low:
            lowf = lambda p: float(np.mean((RN.body_origin(np.asarray(p["P"], np.float64))[:, 2] - p["ground_z"]) / p["leg"] < RN.LOW_HIP))
            lp = [p for p in ps if lowf(p) > 0.2]; r2 = np.random.default_rng(a.seed + 1)
            lp = [TR.crop_pair(lp[i], 20.0, r2) for i in r2.permutation(len(lp))[:60]]
            if lp:
                conds = conds + (("，只看低姿态", dict(low_only=True, _pick=lp)),)
        if a.pico_feet and not pick[0].get("pseudo"):
            from pico2g1.pico_feet import worn
            conds = conds + (("，脚过一遍 foot_hold（真机的做法）", dict(_pick=worn(pick, 0.0))), ("，踩着的脚拖走 35%（PICO 的毛病）", dict(_pick=worn(pick, 0.35, False))), ("，拖走 35% 再过 foot_hold（真机的情况）", dict(_pick=worn(pick, 0.35))))
        for tag, kw in conds:
            kw = dict(kw); pick_ = kw.pop("_pick", pick)
            r = TR.compare_reference_makers(cks, pick_, os.path.expanduser(a.mjcf), **{"anchor": True, **kw})
            printer(f"\n{g}{tag}（{len(pick_)} 段，{next(iter(r.values()))['n_ticks'] * 0.02:.0f} 秒）")
            printer(f"{'':<12}" + "".join(f"{n:>10}" for _, n in KEYS) + f"{'腿 °':>8}{'腰 °':>8}{'肩肘 °':>8}")
            for k, x in r.items():
                jg = x["current_frame_joint_rms_deg_by_group"]
                printer(f"{k:<12}" + "".join(f"{x[kk]:>12.2f}" for kk, _ in KEYS) + f"{jg['legs']:>9.2f}{jg['waist']:>9.2f}{jg['shoulder_elbow']:>10.2f}")
                res[f"{g}{tag}|{k}"] = {kk: float(x[kk]) for kk, _ in KEYS} | {"joints": jg}
    if a.json:
        json.dump(res, open(os.path.expanduser(a.json), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return res


if __name__ == "__main__":
    main()
