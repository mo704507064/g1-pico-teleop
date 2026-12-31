#!/usr/bin/env python3
"""修整 any4hdmi 动作数据集，写成一个新的数据集目录（原数据集不动）：按段校平地面，把超出关节范围的角度收回范围内。

    python3 tools/fix_any4hdmi.py SRC DEST --mjcf g1.xml [--no-level] [--no-clamp] [--nominal-mm 36.7] [--max-shift-mm 60] [--max-clamp-deg 3]

SRC、DEST 是数据集目录（带 manifest.json）。DEST 里除了动作文件，其余文件（manifest、views/ 等）原样拷过去，manifest 里记一条 "fix"。

校平地面（每段一个固定的竖直平移，只改根的高度，关节角不变）：
  找“站着踩平”的帧：脚的连杆几乎不动（水平、竖直速度都 < 5 cm/s）、脚底朝下（连杆相对竖直倾斜 < 8°）、
  而且机器人是站在这只脚上的（骨盆比这只脚高 55 cm 以上，水平相距 40 cm 以内）。每帧取符合条件的脚里低的那只。
  脚踩平时连杆高度应是 --nominal-mm（G1 约 36.7 mm）；这些帧的高度中位数和它的差就是这一段的地面偏移，整段平移回去。
  只看站姿，是因为深蹲、跪、躺的时候原数据里脚常常陷进地面，拿那些帧当地面会把整段抬高（第一版就错在这里）。
  以下的段不动，并在报告里列出：这类帧不足 0.5 秒（整段趴着、跪着）；偏移超过 --max-shift-mm；
  往下平移后会有连杆的原点低于地面以上 1 cm（说明这一段里别的时候身体已经贴着地了）。
收回关节范围：每个关节角夹到模型的活动范围里。连续的角度夹过之后仍然连续，不会产生跳变。
  只收超得不多的（--max-clamp-deg，默认 3°）。超得多的段不改：把角度硬夹回去会让那个连杆的朝向变很多（脚不再踩平），
  比原来“关节做不到、但身体姿态自洽”的参考更糟；这样的段列在报告里，由人决定去留。
可疑的段：任何连杆的原点低于地面 3 cm 以上（身体穿进地面），或关节超限太多。名单写到 DEST/suspect_clips.txt。
"""
import argparse, json, os, shutil, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def foot_tracks(model, q, feet):
    """→ 两只脚连杆的位置 (T, 2, 3)、相对竖直的倾斜角 (T, 2)（弧度）、根的位置 (T, 3)、每帧所有连杆原点里最低的高度 (T,)。q 是 MuJoCo 顺序的 qpos。"""
    import mujoco
    d = mujoco.MjData(model); T = len(q); pos = np.zeros((T, len(feet), 3)); tilt = np.zeros((T, len(feet))); lowest = np.zeros(T)
    for t in range(T):
        d.qpos[:] = q[t]; mujoco.mj_kinematics(model, d); lowest[t] = d.xpos[1:, 2].min()
        for k, b in enumerate(feet):
            pos[t, k] = d.xpos[b]; tilt[t, k] = np.arccos(np.clip(d.xmat[b][8], -1.0, 1.0))
    return pos, tilt, q[:, :3].copy(), lowest


def ground_offset(pos, tilt, root, dt, nominal, min_seconds=0.5):
    """这一段的地面偏移（米；正 = 机器人悬着）和站着踩平的帧数；帧数不够返回 (None, 帧数)。"""
    v = np.diff(pos, axis=0, prepend=pos[:1]) / dt
    stance = ((np.linalg.norm(v[..., :2], axis=-1) < 0.05) & (np.abs(v[..., 2]) < 0.05) & (tilt < np.radians(8.0))
              & (root[:, None, 2] - pos[..., 2] > 0.55) & (np.linalg.norm(root[:, None, :2] - pos[..., :2], axis=-1) < 0.40))
    fr = stance.any(1); n = int(fr.sum())
    if n * dt < min_seconds:
        return None, n
    z = np.where(stance, pos[..., 2], np.inf).min(1)[fr]
    return float(np.median(z) - nominal), n


def fix_dataset(src, dest, model, level=True, clamp=True, nominal=0.0367, max_shift=0.06, printer=print, max_clamp_deg=3.0):
    import mujoco
    from pico2g1.inverse import list_motions, qpos_order
    src, dest = os.path.expanduser(src), os.path.expanduser(dest)
    if os.path.abspath(src) == os.path.abspath(dest):
        raise SystemExit("DEST 不能和 SRC 是同一个目录")
    man, mroot, rel = list_motions(src, None)
    dt = float(man["timestep"]) if float(man.get("timestep", 0) or 0) > 0 else 1.0 / float(man["fps"])
    jn = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(1, model.njnt)]
    feet = [b for b in range(model.nbody) if "ankle_roll" in mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b)]
    order = qpos_order(man["qpos_names"], jn); lo, hi = model.jnt_range[1:, 0], model.jnt_range[1:, 1]
    sub = os.path.relpath(mroot, src)
    shutil.copytree(src, dest, ignore=lambda d, names: [n for n in names if os.path.abspath(os.path.join(d, n)) == os.path.abspath(mroot)], dirs_exist_ok=True)
    shifts, skipped, too_far, n_frames, n_clamped, excess, would_sink, clamp_rows, deep = [], [], [], 0, 0, np.zeros(len(jn)), [], [], []
    for r in rel:
        z = np.load(os.path.join(mroot, r), allow_pickle=True); arrs = {k: z[k] for k in z.files}
        raw = arrs["qpos"]; q = raw.astype(np.float64)[:, order]
        if clamp:
            ex = np.maximum(lo - q[:, 7:], 0) + np.maximum(q[:, 7:] - hi, 0)
            bad = (ex > 1e-3).any(1); n_clamped += int(bad.sum()); excess = np.maximum(excess, ex.max(0))
            too_much = bool(np.degrees(ex.max()) > max_clamp_deg)
            if bad.any():
                k = int(np.argmax(ex.max(0))); clamp_rows.append((r, int(bad.sum()), len(q), jn[k], float(np.degrees(ex[:, k].max())), too_much))
            if not too_much:
                q[:, 7:] = np.clip(q[:, 7:], lo, hi)
        if level:
            pos, tilt, root, lowest = foot_tracks(model, q, feet); off, n = ground_offset(pos, tilt, root, dt, nominal)
            if off is None:
                skipped.append(r)
            elif abs(off) > max_shift:
                too_far.append((r, off))
            elif off > 0.002 and lowest.min() - off < 0.01:
                would_sink.append((r, off, float(lowest.min())))
            else:
                q[:, 2] -= off; shifts.append((r, off)); lowest = lowest - off
            if lowest.min() < -0.03:
                deep.append((r, float(lowest.min()), float(np.mean(lowest < -0.03))))
        n_frames += len(q)
        out = raw.astype(np.float64).copy(); out[:, order] = q; arrs["qpos"] = out.astype(raw.dtype)
        os.makedirs(os.path.dirname(os.path.join(dest, sub, r)), exist_ok=True); np.savez(os.path.join(dest, sub, r), **arrs)
    man2 = json.load(open(os.path.join(src, "manifest.json"), encoding="utf-8"))
    man2["fix"] = dict(tool="fix_any4hdmi.py", level_ground=bool(level), clamp_joint_range=bool(clamp), nominal_foot_height_m=nominal,
                       clips_shifted=len(shifts), clips_left=len(skipped) + len(too_far) + len(would_sink), frames_clamped=n_clamped)
    json.dump(man2, open(os.path.join(dest, "manifest.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    name = os.path.basename(os.path.normpath(src)); s = np.array([o for _, o in shifts]) if shifts else np.zeros(0)
    printer(f"{name}: {len(rel)} 段，{n_frames} 帧 → {dest}")
    if level:
        printer(f"  校平地面：平移了 {len(shifts)} 段" + (f"（平移量中位数 {1000 * np.median(s):+.1f} mm，范围 {1000 * s.min():+.1f}..{1000 * s.max():+.1f}；超过 5 mm 的 {int((np.abs(s) > 0.005).sum())} 段）" if len(s) else "")
                + f"；脚踩平的帧不够、没动的 {len(skipped)} 段" + (f"；偏移太大、没动的 {len(too_far)} 段：" + "; ".join(f"{r} {1000 * o:+.0f} mm" for r, o in too_far[:5]) if too_far else ""))
        if skipped:
            printer("    没动的段（例）：" + ", ".join(skipped[:6]))
        if would_sink:
            printer(f"    往下平移会让身体陷地、没动的 {len(would_sink)} 段：" + "; ".join(f"{r}（站姿偏高 {1000 * o:+.0f} mm，但最低的连杆只在 {1000 * z:.0f} mm）" for r, o, z in would_sink[:6]))
        big_s = sorted([x for x in shifts if abs(x[1]) > 0.010], key=lambda x: -abs(x[1]))
        if big_s:
            printer("    平移超过 10 mm 的段：" + "; ".join(f"{r} {1000 * o:+.0f}" for r, o in big_s[:12]) + ("…" if len(big_s) > 12 else ""))
    if clamp:
        k = int(np.argmax(excess))
        printer(f"  关节范围：{n_clamped} 帧（{100 * n_clamped / max(n_frames, 1):.2f}%）有角度被收回" + (f"；超得最多的是 {jn[k]}，{np.degrees(excess[k]):.1f}°" if n_clamped else ""))
        big = [(jn[i], np.degrees(excess[i])) for i in np.argsort(-excess)[:5] if excess[i] > np.radians(0.5)]
        if big:
            printer("    超出最多的关节：" + ", ".join(f"{n} {e:.1f}°" for n, e in big))
        for r, nb, nt, j, e, tm in sorted(clamp_rows, key=lambda x: -x[4])[:12]:
            printer(f"    {r}: {nb}/{nt} 帧超限，最多的是 {j} 超 {e:.1f}°" + ("  → 超得太多，这一段没改" if tm else "  → 已收回"))
    if deep:
        printer(f"  身体穿进地面 3 cm 以上的段 {len(deep)} 个（最深处，占这一段帧数的比例）：" + "; ".join(f"{r} {1000 * z:.0f} mm {100 * f:.0f}%" for r, z, f in sorted(deep, key=lambda x: x[1])))
    suspects = sorted(set([r for r, _, _ in deep] + [x[0] for x in clamp_rows if x[5]]))
    with open(os.path.join(dest, "suspect_clips.txt"), "w", encoding="utf-8") as f:
        f.write("".join(x + "\n" for x in suspects))
    return dict(deep=deep, suspects=suspects, name=name, shifted=shifts, skipped=skipped, too_far=too_far, would_sink=would_sink, frames=n_frames, clamped=n_clamped, excess_deg=np.degrees(excess), clamp_rows=clamp_rows)


def main(argv=None, printer=print):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src"); ap.add_argument("dest"); ap.add_argument("--mjcf", required=True)
    ap.add_argument("--no-level", action="store_true"); ap.add_argument("--no-clamp", action="store_true")
    ap.add_argument("--nominal-mm", type=float, default=36.7); ap.add_argument("--max-shift-mm", type=float, default=60.0); ap.add_argument("--max-clamp-deg", type=float, default=3.0)
    a = ap.parse_args(argv)
    import mujoco
    return fix_dataset(a.src, a.dest, mujoco.MjModel.from_xml_path(os.path.expanduser(a.mjcf)), not a.no_level, not a.no_clamp, a.nominal_mm / 1000.0, a.max_shift_mm / 1000.0, printer, a.max_clamp_deg)


if __name__ == "__main__":
    main()
