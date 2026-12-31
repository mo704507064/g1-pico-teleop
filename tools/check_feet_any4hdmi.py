#!/usr/bin/env python3
"""检查 any4hdmi 动作数据集里机器人的脚和地面的关系，以及单帧突变、关节超速。只读，不改任何文件。

    python3 tools/check_feet_any4hdmi.py DATASET_DIR [DATASET_DIR:views/xxx.txt ...] --mjcf g1.xml [--sample 300] [--nominal-mm 36.7]

DATASET_DIR 是带 manifest.json 的数据集目录；也可以给它们的上一级（里面每个带 manifest.json 的子目录都查）。
每个数据集随机抽 --sample 段（不足就全查），对每段：

  站立脚高   脚的连杆（ankle_roll_link）几乎不动时的高度。给出全部“脚不动的帧”的中位数和 5%–95% 范围。
             G1 脚踩平在 z = 0 的地面上时这个高度约 36–37 mm（--nominal-mm）。
  整段偏移   每段自己的站立脚高中位数 − 标称值。看的是“整段动作的地面是不是标高了或标低了”；给出各段的中位数，
             和偏离标称值超过 15 mm 的段的占比。
  陷地       脚的连杆比标称值低 10 mm 以上的帧占比（脚踝连杆到这个高度，脚底已经在地面以下 1 cm）。
  滑动       脚不动且贴地时的水平速度，cm/s。
  突变       相邻两帧里变化最大的关节超过 --jump-deg（默认 20°，换算到 50 Hz）的帧占比，和最大的一次。
  穿地       任何连杆的原点低于地面 3 cm 以上的帧占比，和最深处（毫米）。膝、手、躯干穿进地面都算，不只是脚。
  软限位     任一关节超出活动范围中间 90% 的帧占比（MimicLite 训练时对超出这部分的关节位置有惩罚，soft_factor 0.9），和最常超出的关节。
  超速       有 velocity_limit 的模型（roto 的 g1_retarget.xml）：任一关节速度超过电机限速的帧占比。

脚不动：水平速度 < 5 cm/s 且竖直速度 < 5 cm/s（按数据集自己的帧间隔算）。
"""
import argparse, glob, json, os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def find_datasets(paths):
    out = []
    for p in paths:
        root, _, view = p.partition(":")
        root = os.path.expanduser(root)
        if os.path.exists(os.path.join(root, "manifest.json")):
            out.append((root, view or None))
        else:
            subs = sorted(os.path.dirname(f) for f in glob.glob(os.path.join(root, "*", "manifest.json")) + glob.glob(os.path.join(root, "datasets", "*", "manifest.json")))
            if not subs:
                raise SystemExit(f"{p}：这里没有 manifest.json，下一级目录里也没有")
            out += [(s, None) for s in subs]
    return out


def roto_out_as_dataset(root):
    """roto run 的输出目录（里面是带 qpos、fps、joint_names 的 npz）当成一个数据集来查。"""
    from pico2g1.inverse import ROOT_NAMES
    rel = sorted(os.path.relpath(f, root) for f in glob.glob(os.path.join(root, "**", "*.npz"), recursive=True))
    if not rel:
        raise SystemExit(f"{root} 下面没有 npz")
    d = np.load(os.path.join(root, rel[0]), allow_pickle=True)
    return dict(timestep=1.0 / float(d["fps"]), qpos_names=list(ROOT_NAMES) + [str(x) for x in d["joint_names"][1:]]), root, rel


def check_dataset(root, view, model, sample=300, seed=0, nominal=0.0367, jump_deg=20.0, roto_out=False):
    import mujoco
    from pico2g1.inverse import list_motions, qpos_order
    from pico2g1.train_rotonet import body_positions
    man, mroot, rel = roto_out_as_dataset(root) if roto_out else list_motions(root, view)
    dt = float(man["timestep"]) if float(man.get("timestep", 0) or 0) > 0 else 1.0 / float(man["fps"])
    jn = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(1, model.njnt)]
    bn = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) for b in range(1, model.nbody)]
    ank = [i for i, n in enumerate(bn) if "ankle_roll" in n]
    order = qpos_order(man["qpos_names"], jn)
    vlim = np.full(len(jn), np.inf)
    for i, n in enumerate(jn):
        k = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_NUMERIC, f"velocity_limit/{n}")
        if k >= 0:
            vlim[i] = model.numeric_data[model.numeric_adr[k]]
    rng = np.random.default_rng(seed)
    pick = rel if len(rel) <= sample else [rel[i] for i in sorted(rng.permutation(len(rel))[:sample])]
    z_still, clip_off, slide, n_frames, n_low, n_jump, n_fast, jump_max, hours = [], [], [], 0, 0, 0, 0, 0.0, 0.0
    n_deep, deep_min = 0, 0.0
    jr = model.jnt_range[1:]; mid, half = jr.mean(1), 0.9 * 0.5 * (jr[:, 1] - jr[:, 0]); n_soft, soft_by = 0, np.zeros(len(jn)); n_hard = 0
    worst = []
    for r in pick:
        q = np.load(os.path.join(mroot, r))["qpos"].astype(np.float64)[:, order]
        if len(q) < 5:
            continue
        allb = body_positions(model, q); b = allb[:, ank]                       # (T, 2, 3)
        lowest = allb[..., 2].min(1); n_deep += int((lowest < -0.03).sum()); deep_min = min(deep_min, float(lowest.min()))
        v = np.diff(b, axis=0) / dt; vh = np.linalg.norm(v[..., :2], axis=-1); z = b[1:, :, 2]
        still = (vh < 0.05) & (np.abs(v[..., 2]) < 0.05)
        n_frames += len(z); n_low += int((z.min(1) < nominal - 0.010).sum()); hours += len(q) * dt / 3600
        if still.any():
            zs = z[still]; z_still.append(zs); off = float(np.median(zs) - nominal); clip_off.append(off); worst.append((abs(off), off, r))
            planted = still & (z < np.median(zs) + 0.02)
            if planted.any():
                slide.append(vh[planted])
        beyond = np.abs(q[1:, 7:] - mid) > half; n_soft += int(beyond.any(1).sum()); soft_by += beyond.sum(0)
        n_hard += int(((q[1:, 7:] < jr[:, 0] - 1e-3) | (q[1:, 7:] > jr[:, 1] + 1e-3)).any(1).sum())
        dq = np.abs(np.diff(q[:, 7:], axis=0))
        j = np.degrees(dq.max(1)) * (0.02 / dt)                                 # 换算成 50 Hz 下一帧的变化量
        n_jump += int((j > jump_deg).sum()); jump_max = max(jump_max, float(j.max()))
        if np.isfinite(vlim).any():
            n_fast += int(((dq / dt) > vlim[None]).any(1).sum())
    zs = np.concatenate(z_still) if z_still else np.array([np.nan]); co = np.array(clip_off) if clip_off else np.array([np.nan])
    worst.sort(reverse=True)
    return dict(name=os.path.basename(os.path.normpath(root)) + (f":{view}" if view else ""), clips=len(rel), checked=len(pick), fps=1.0 / dt, hours_checked=hours,
                still_med_mm=1000 * float(np.median(zs)), still_p5_mm=1000 * float(np.percentile(zs, 5)), still_p95_mm=1000 * float(np.percentile(zs, 95)),
                clip_offset_med_mm=1000 * float(np.median(co)), clip_offset_p5_mm=1000 * float(np.percentile(co, 5)), clip_offset_p95_mm=1000 * float(np.percentile(co, 95)),
                clips_off_15mm_share=float(np.mean(np.abs(co) > 0.015)), low_share=n_low / max(n_frames, 1),
                slide_cm_s=100 * float(np.concatenate(slide).mean()) if slide else float("nan"),
                jump_share=n_jump / max(n_frames, 1), jump_max_deg=jump_max, fast_share=(n_fast / max(n_frames, 1)) if np.isfinite(vlim).any() else None,
                soft_share=n_soft / max(n_frames, 1), soft_joint=jn[int(np.argmax(soft_by))].replace("_joint", ""), soft_joint_share=float(soft_by.max()) / max(n_frames, 1), hard_share=n_hard / max(n_frames, 1),
                deep_share=n_deep / max(n_frames, 1), deep_min_mm=1000 * deep_min,
                retimed="retime" in man, worst=[(w[2], round(1000 * w[1], 1)) for w in worst[:3]])


def main(argv=None, printer=print):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+"); ap.add_argument("--mjcf", required=True)
    ap.add_argument("--sample", type=int, default=300); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--nominal-mm", type=float, default=36.7); ap.add_argument("--jump-deg", type=float, default=20.0)
    ap.add_argument("--json", default=None, help="把结果另存成 JSON")
    ap.add_argument("--roto-out", action="store_true", help="给的路径是 roto run 的输出目录（npz 里带 qpos、fps、joint_names），不是 any4hdmi 数据集")
    a = ap.parse_args(argv)
    import mujoco
    model = mujoco.MjModel.from_xml_path(os.path.expanduser(a.mjcf))
    rows = []
    printer(f"{'数据集':<34}{'段数':>7}{'帧率':>7} | {'站立脚高 mm（5%..95%）':<24} | {'整段偏移 mm（5%..95%）':<24}{'偏>15mm的段':>10} | {'陷地帧':>7} {'滑动':>6} | {'突变帧':>7}{'最大':>7} {'超速帧':>7} | {'超硬限位':>7} {'超软限位':>7}  最常超出的关节 | {'穿地帧':>6} {'最深mm':>6}")
    for root, view in ([(os.path.expanduser(p_), None) for p_ in a.paths] if a.roto_out else find_datasets(a.paths)):
        try:
            r = check_dataset(root, view, model, a.sample, a.seed, a.nominal_mm / 1000.0, a.jump_deg, a.roto_out)
        except Exception as e:                                                  # 一个数据集读不了不影响其他的
            printer(f"{os.path.basename(root):<34} 读取失败：{type(e).__name__}: {e}"); continue
        rows.append(r)
        fast = "   n/a" if r["fast_share"] is None else f"{100 * r['fast_share']:6.2f}%"
        printer(f"{r['name'][:33]:<34}{r['checked']:>4}/{r['clips']:<6}{r['fps']:>6.1f} | {r['still_med_mm']:>6.1f} ({r['still_p5_mm']:>6.1f}..{r['still_p95_mm']:>6.1f})      | "
                f"{r['clip_offset_med_mm']:>+6.1f} ({r['clip_offset_p5_mm']:>+6.1f}..{r['clip_offset_p95_mm']:>+6.1f})    {100 * r['clips_off_15mm_share']:>8.1f}% | "
                f"{100 * r['low_share']:>6.2f}% {r['slide_cm_s']:>6.2f} | {100 * r['jump_share']:>6.3f}%{r['jump_max_deg']:>7.1f} {fast} | {100 * r['hard_share']:>7.2f}% {100 * r['soft_share']:>7.1f}%  {r['soft_joint']} {100 * r['soft_joint_share']:.1f}% | {100 * r['deep_share']:>5.2f}% {r['deep_min_mm']:>6.0f}" + ("  [时间轴已重排]" if r["retimed"] else ""))
    printer("\n每个数据集里整段偏移最大的 3 段（毫米，负数 = 比标称低）：")
    for r in rows:
        printer(f"  {r['name']}: " + "; ".join(f"{n} {o:+.1f}" for n, o in r["worst"]))
    if a.json:
        json.dump(rows, open(a.json, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return rows


if __name__ == "__main__":
    main()
