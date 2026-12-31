#!/usr/bin/env python3
"""低姿态（跪、爬、趴、躺）专项：数据里有多少、地面高度算得对不对、网络错在哪，并把难的片段打包。只读配对数据。

    python3 -u tools/low_pose_report.py --ckpt v3_wide.pt full_v1.pt --pairs ~/roto_pairs ~/roto_pairs_v2/roto_lafan1 ~/roto_pairs_v2/roto_100style ~/roto_pairs_v2/small \
        --mjcf g1_retarget.xml --pack ~/rotonet_upload/low_pose_samples.tar

低姿态：髋中点离“站立时脚踝高度”不到 0.6 倍腿长（站直约 1.0，蹲到大腿水平约 0.5）。
第 1 张表：各数据集里低姿态的时长；没有站立时刻的片段有多少，它们的 ground_z（按“较低脚踝的第 5 百分位”算的）比同数据集里有站立的片段高多少——高出来的就是错的。
第 2 张表：留出片段里低姿态的时刻，三种喂法的误差：闭环（用自己上一拍的输出）、给真值、不给前帧；根位置、根朝向、腿部关节分开。
"""
import argparse
import glob
import io
import os
import sys
import tarfile
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, ".."))
LOW = 0.6


def scan(f):
    import pico2g1.rotonet as RN
    try:
        d = np.load(f); P = d["P"].astype(np.float64); dt = float(d["dt_h"]) if "dt_h" in d.files else float(d["t_h"][1] - d["t_h"][0])
        g, leg = float(d["ground_z"]), float(d["leg"]); z = RN.body_origin(P)[:, 2]
        ck = float(d["ankle_check_mm"]) if "ankle_check_mm" in d.files else np.nan
        return f, str(d["group"]) if "group" in d.files else "bones_seed", len(P) * dt, g, leg, float(np.percentile(z, 95)), np.percentile(z, [5, 25, 50, 75]).tolist(), ck, z[:: max(1, int(round(0.1 / dt)))].astype(np.float32)
    except Exception as e:                                                        # 坏文件：报出来，不中断
        return f, "读不了：" + str(e)[:60], 0, 0, 1, 0, [0] * 4, np.nan, np.zeros(1, np.float32)


def main(argv=None, printer=print):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", nargs="+", required=True); ap.add_argument("--pairs", nargs="+", required=True); ap.add_argument("--mjcf", required=True)
    ap.add_argument("--workers", type=int, default=32); ap.add_argument("--clips", type=int, default=30, help="每个数据集最多评估几段留出的低姿态片段")
    ap.add_argument("--val-frac", type=float, default=0.02); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--max-check-mm", type=float, default=35.0)
    ap.add_argument("--pack", default=None); ap.add_argument("--pack-mb", type=float, default=24.0); ap.add_argument("--all", action="store_true", help="不按留出筛选（只为试工具）")
    a = ap.parse_args(argv)
    import mujoco, torch
    import pico2g1.rotonet as RN, pico2g1.train_rotonet as TR
    from pico2g1.model import make_net
    torch.set_num_threads(4)
    files = [f for d in a.pairs for f in sorted(glob.glob(os.path.join(os.path.expanduser(d), "*.npz")))]
    with Pool(a.workers) as p:
        rows = p.map(scan, files, chunksize=64)
    G = {}
    for r in rows:
        G.setdefault(r[1], []).append(r)
    printer(f"{'数据集':<30}{'段数':>8}{'小时':>8}{'低姿态 小时':>10}{'占比':>8}{'低姿态片段':>9}{'全程没站立':>9}{'  ground_z mm：有站立的 中位(5%..95%)':>34}{'  没站立的 中位(5%..95%)':>28}")
    lows = {}; std_g = {}
    for g in sorted(G):
        R = G[g]
        if g.startswith("读不了"):
            printer(f"{g}: {len(R)} 个文件，例如 {R[0][0]}"); continue
        stand = [r for r in R if (r[5] - r[3]) / r[4] > 0.85]; g0 = float(np.median([r[3] for r in stand])) if stand else 0.0; std_g[g] = g0      # 有站立的片段的地面高度作为这个数据集的基准
        frac = lambda r: float(np.mean((r[8] - g0) / r[4] < LOW)); fr = [frac(r) for r in R]; h = sum(r[2] for r in R) / 3600; hl = sum(r[2] * x for r, x in zip(R, fr)) / 3600
        lo = [r for r, x in zip(R, fr) if x > 0.2]; nost = [r for r in R if (r[5] - g0) / r[4] <= 0.85]; lows[g] = {r[0] for r in lo}
        q = lambda x: "—" if not x else f"{1000 * np.median([r[3] for r in x]):.0f} ({1000 * np.percentile([r[3] for r in x], 5):.0f}..{1000 * np.percentile([r[3] for r in x], 95):.0f})"
        printer(f"{g:<32}{len(R):>8}{h:>10.2f}{hl:>12.2f}{100 * hl / max(h, 1e-9):>9.1f}%{len(lo):>11}{len(nost):>13}{q(stand):>32}{q(nost):>28}")
    m = TR.load_kinematic_model(os.path.expanduser(a.mjcf)); bn = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) for b in range(1, m.nbody)]; ank = [i for i, n in enumerate(bn) if "ankle_roll" in n]
    nets = {}
    for path in a.ckpt:
        ck = torch.load(os.path.expanduser(path), map_location="cpu", weights_only=False)
        net = make_net(int(ck["K"]) * RN.F_DIMS[ck["feat"]] + int(ck.get("n_prev", RN.N_PREV)) * RN.N_OUT + 1, RN.N_OUT, ck["d"], ck["layers"], ck.get("arch")); net.load_state_dict(ck["state"]); net.eval()
        nm = os.path.basename(os.path.dirname(os.path.abspath(os.path.expanduser(path)))); nets[nm if nm not in nets else os.path.basename(path)] = (ck, net)
    qa = lambda x, y: np.degrees(2 * np.arccos(np.clip(np.abs((x[:, 3:7] * y[:, 3:7]).sum(1)), 0, 1))); rms = lambda x: float(np.sqrt(np.mean(np.square(x)))) if np.size(x) else float("nan")
    worst = []
    printer("\n留出片段里低姿态的时刻（根位置、脚踝：毫米；根朝向、腿：度）")
    printer(f"{'数据集 / 网络':<34}{'段':>4}{'秒':>6} |" + "".join(f"{n + '：根位置':>12}{'根朝向':>7}{'腿':>6}{'脚踝':>7}{'脚踝99%':>8} |" for n in ("闭环", "前帧给真值", "不给前帧")))
    for g in sorted(lows):
        R = [r for r in G[g] if not (np.isfinite(r[7]) and r[7] > a.max_check_mm)]; items = [dict(name=os.path.basename(r[0])[:-4], f=r[0]) for r in R]
        val = items if a.all else TR.split_by_motion(items, max(a.val_frac, min(0.2, 20.0 / max(len(items), 1))), a.seed)[1]
        val = [v for v in val if v["f"] in lows[g]]
        if not val:
            printer(f"{g:<34}   0  （留出片段里没有低姿态的）"); continue
        val = [val[i] for i in np.random.default_rng(a.seed).permutation(len(val))[: a.clips]]
        for nm, (ck, net) in nets.items():
            E = {k: [[], [], [], []] for k in ("c", "t", "n")}; NP = int(ck.get("n_prev", RN.N_PREV)); kl = float(ck["k_len"]); zj = np.asarray(ck.get("zero_joints") or [], int)
            for v in val:
                d = np.load(v["f"]); P = d["P"].astype(np.float64); q = d["qpos"].astype(np.float64)
                t_h = d["t_h"] if "t_h" in d.files else np.arange(len(P)) * float(d["dt_h"]); t_r = d["t_r"] if "t_r" in d.files else np.arange(len(q)) * float(d["dt_r"])
                T = min(t_h[-1], t_r[-1], 30.0)
                if T < 1.5:
                    continue
                c, arr = TR.sim_stream(np.random.default_rng(a.seed), 0.0, T - 0.005); Pc = RN.interp_points(t_h, P, c); gz, leg = float(d["ground_z"]), float(d["leg"])
                tk = np.arange(0.62, T - 0.02, RN.STEP_S); pos = np.searchsorted(arr, tk, side="right") - 1; ok = pos >= 45; tk, pos = tk[ok], pos[ok]; N = len(tk)
                if N < 20:
                    continue
                idx = pos[:, None] - np.arange(44)[None]; age = tk[:, None] - c[idx]; sel = RN.pick_inputs(age, np.ones_like(age, bool)); ii = np.take_along_axis(idx, sel, 1)
                X, fr = RN.window_features(Pc[ii], np.take_along_axis(age, sel, 1), np.full(N, gz), np.full(N, leg), ck["feat"], yaw=RN.tick_yaw(ck, Pc, c, ii[:, -1])); tc = tk - RN.COMMIT_S

                def one(pf):
                    with torch.no_grad():
                        return RN.decode_output(net(torch.as_tensor(np.concatenate([X, pf], 1), dtype=torch.float32)).numpy(), fr, kl)
                ref = RN.interp_qpos(t_r, q, tc); pv = [RN.interp_qpos(t_r, q, tc - (j + 1) * RN.STEP_S) for j in range(NP)]
                for x in (ref, *pv):
                    x[:, 7 + zj] = 0.0
                out = dict(c=TR.rollout_chain(net, ck, X, fr, TR.make_anchor(m, float(ck["z_stand"]))), t=one(RN.prev_features(pv, fr, kl)), n=one(np.zeros((N, NP * RN.N_OUT + 1))))
                mk = (np.interp(tc, t_h, RN.body_origin(P)[:, 2]) - std_g[g]) / leg < LOW; br = TR.body_positions(m, ref)[:, ank]
                if not mk.any():
                    continue
                for k, x in out.items():
                    ea = 1000 * np.linalg.norm(TR.body_positions(m, x)[:, ank] - br, axis=-1).max(1)
                    for lst, val_ in zip(E[k], (1000 * np.linalg.norm(x[:, :3] - ref[:, :3], axis=1), qa(x, ref), np.degrees(np.sqrt(np.mean((x[:, 7:19] - ref[:, 7:19]) ** 2, 1))), ea)):
                        lst.append(val_[mk])
                    if k == "c":
                        worst.append((rms(ea[mk]), nm, g, v["name"], v["f"], rms(1000 * np.linalg.norm((x - ref)[mk][:, :2], axis=1)), rms(1000 * (x - ref)[mk][:, 2]), rms(qa(x, ref)[mk])))
            cells = ""
            for k in ("c", "t", "n"):
                e = [np.concatenate(z) if z else np.zeros(0) for z in E[k]]
                cells += f"{rms(e[0]):>12.0f}{rms(e[1]):>9.1f}{rms(e[2]):>7.1f}{rms(e[3]):>9.0f}{(np.percentile(e[3], 99) if e[3].size else np.nan):>10.0f}  |"
            printer(f"{g + ' / ' + nm:<36}{len(E['c'][0]):>4}{sum(map(len, E['c'][0])) * RN.STEP_S:>7.0f}  |{cells}")
    worst.sort(reverse=True); first = next(iter(nets))
    printer(f"\n{first} 闭环误差最大的 15 段（低姿态时刻；脚踝 / 根水平 / 根高度 毫米，根朝向 度）：")
    for w in [w for w in worst if w[1] == first][:15]:
        printer(f"  {w[2]:<24}{w[3][-60:]:<62}{w[0]:>6.0f} /{w[5]:>6.0f} /{w[6]:>5.0f}  {w[7]:>6.1f}°")
    if a.pack:
        dst = os.path.expanduser(a.pack); os.makedirs(os.path.dirname(dst) or ".", exist_ok=True); seen, size = set(), 0
        per = {g: [w[4] for w in worst if w[1] == first and w[2] == g] for g in lows}; order = [f for i in range(max(map(len, per.values()), default=0)) for g in per for f in per[g][i:i + 1]]   # 各数据集轮流取，误差大的在前
        with tarfile.open(dst, "w") as t:
            for f in order:
                n = os.path.getsize(f)
                if f in seen or size + n > a.pack_mb * 1e6:
                    continue
                t.add(f, arcname=os.path.join(os.path.basename(os.path.dirname(f)), os.path.basename(f))); seen.add(f); size += n
        printer(f"\n打包了 {len(seen)} 段，{size / 1e6:.1f} MB → {dst}")


if __name__ == "__main__":
    main()
