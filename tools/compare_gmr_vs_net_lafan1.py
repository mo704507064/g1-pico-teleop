#!/usr/bin/env python3
"""LAFAN1 的留出片段上：GMR（它自带的 LAFAN1 读法和配置 bvh_lafan1 → unitree_g1）对比重定向网络，roto 的结果作为参照。

    python3 tools/compare_gmr_vs_net_lafan1.py --ckpt ~/rotonet_runs/full_v1/rotonet_chain.pt --pairs ~/roto_pairs_v2/roto_lafan1 \
        --raw ~/human_src/lafan1 --gmr_dir <GMR>/general_motion_retargeting --mjcf <roto>/assets/unitree_g1/g1_retarget.xml [--clips 12] [--seconds 40]

同一段人体动作，三份 50 Hz 的机器人参考：
  GMR    原始 LAFAN1 文件按 30 帧/秒逐帧交给 GMR（每帧从上一帧的解出发，和在线使用时一样），再按时刻线性插值到 50 Hz
  网络   配对文件里的人体 17 点 → 按 PICO 的节奏（约 89 Hz、带抖动和丢包）取样 → 网络逐拍输出（带支撑脚定根），手腕不由网络给
  roto   配对文件里的标签（离线求解的结果），插值到同样的时刻
留出片段的选法和训练脚本完全相同（同一个种子、同样的比例），所以网络没有用这些片段训练过。
要注意：留出是按“片段”留的，同一次录制的其他片段在训练集里，所以这不是“没见过的人、没见过的动作”。

指标（定义和真实 PICO 录制上的对比相同）：
  滑动       人的脚踩实时（人脚水平速度 < 3 cm/s 且贴近地面），机器人对应那只脚的水平速度的平均值；“打滑”= 其中超过 5 cm/s 的占比
  腿加速度   腿部关节角二阶差分的均方根（rad/s²），越小越平滑
  突变       相邻两拍里变化最大的关节的最大值，以及超过 10° 的拍数
  脚踝贴合   机器人脚踝相对根的位置 对 人脚踝相对身体原点的位置，各自去均值、各方法各自取最合适的比例后的残差（不偏向任何一种缩放）
  踩实时脚高 人脚踩实时机器人脚的连杆高度（中位数和 5%..95%）：范围越窄说明脚越稳定地贴着地面
  膝到限位   膝关节小于 -4.5° 的时间占比
  对 roto    腿部关节角、脚踝相对根的位置 和 roto 结果的差（网络是照 roto 学的，这两列天然偏向网络，只作参考）
"""
import argparse
import contextlib
import glob
import importlib
import io
import json
import os
import re
import sys
import time
import types
import warnings

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def load_gmr_lafan1(gmr_dir):
    """只加载 GMR 的求解类和 LAFAN1 读取（不执行它包的 __init__，免得牵出用不到的依赖）。返回 (求解类, 读文件的函数)。"""
    if gmr_dir:
        pkg = types.ModuleType("general_motion_retargeting"); pkg.__path__ = [os.path.expanduser(str(gmr_dir))]
        sys.modules["general_motion_retargeting"] = pkg
    cls = importlib.import_module("general_motion_retargeting.motion_retarget").GeneralMotionRetargeting
    load = importlib.import_module("general_motion_retargeting.utils.lafan1").load_bvh_file
    return cls, load


def raw_of(name, raw_root, per_seconds=60.0):
    """配对文件名 lafan1__walk1_subject1_p03 → (原始文件路径, 这一截是第几段；整段是 None)。"""
    key = name.split("__", 1)[-1]
    files = {os.path.splitext(os.path.basename(f))[0]: f for f in glob.glob(os.path.join(os.path.expanduser(raw_root), "**", "*.bvh"), recursive=True)}
    if key in files:
        return files[key], None
    m_ = re.match(r"(.*)_p(\d+)$", key)
    if m_ and m_.group(1) in files:
        return files[m_.group(1)], int(m_.group(2))
    return None, None


def nlerp_qpos(t_src, q, t):
    """按时刻线性插值 qpos（根四元数归一化线性插值），t_src 可以不等间隔。"""
    t = np.clip(t, t_src[0], t_src[-1]); hi = np.clip(np.searchsorted(t_src, t, side="right"), 1, len(t_src) - 1); lo = hi - 1
    a = ((t - t_src[lo]) / np.maximum(t_src[hi] - t_src[lo], 1e-9))[:, None]
    q0, q1 = q[lo], q[hi].copy(); sgn = np.sign((q0[:, 3:7] * q1[:, 3:7]).sum(1, keepdims=True)); q1[:, 3:7] *= np.where(sgn == 0, 1, sgn)
    out = (1 - a) * q0 + a * q1; out[:, 3:7] /= np.linalg.norm(out[:, 3:7], axis=1, keepdims=True)
    return out


def run_network(ck, net, p, m, rng):
    """和训练脚本评估时同样的回放：模拟 PICO 的样本流，逐拍输出。返回 (各拍对应的时刻, qpos, 每拍耗时毫秒)。"""
    import pico2g1.rotonet as RN, pico2g1.train_rotonet as TR
    t_lo, t_hi = max(p["t_h"][0], p["t_r"][0]), min(p["t_h"][-1], p["t_r"][-1])
    c, arr = TR.sim_stream(rng, t_lo, t_hi - 0.005)
    Pc = RN.interp_points(p["t_h"], p["P"], c)
    g, leg = float(p["ground_z"]), float(np.median(RN.leg_length(Pc)))                       # 地面高度用站着的时刻算好的（相当于遥操作开始时的站立校准），见 TR.repair_pairs
    clock = rng.normal(0, 0.0015)
    ticks = np.arange(t_lo + 0.62, t_hi - 0.02, RN.STEP_S); pos = np.searchsorted(arr, ticks, side="right") - 1
    ok = pos >= 45; ticks, pos = ticks[ok], pos[ok]; N = len(ticks)
    idx = pos[:, None] - np.arange(44)[None]; age = ticks[:, None] - c[idx]
    sel = RN.pick_inputs(age, np.ones_like(age, bool)); ii = np.take_along_axis(idx, sel, 1)
    t1 = time.perf_counter()
    X, fr = RN.window_features(Pc[ii], np.take_along_axis(age, sel, 1) + clock, np.full(N, g), np.full(N, leg), ck["feat"], yaw=RN.tick_yaw(ck, Pc, c, ii[:, -1]))
    q = TR.rollout_chain(net, ck, X, fr, TR.make_anchor(m, float(ck["z_stand"])))
    if ck.get("leg_guard"):                                                                  # 腿的保护修正：只在网络的脚踝明显偏离人的脚踝时介入，只用已经到达的样本
        from pico2g1 import leg_guard
        q, act = leg_guard.run(m, q, leg_guard.points_at(c, Pc, ticks - RN.COMMIT_S, last=pos), float(ck["k_len"]) / leg); ck.setdefault("guard_act", []).append(act)
    Pn = Pc[ii[:, -1]]; lr = Pn[:, RN.A["l_hip"]] - Pn[:, RN.A["r_hip"]]                      # 每拍最新的那个样本
    aux = dict(hip=np.linalg.norm(lr[:, :2], axis=1) / np.maximum(np.linalg.norm(lr, axis=1), 1e-9), yaw=np.degrees(np.unwrap(np.asarray(fr["yaw"]))))
    return ticks - RN.COMMIT_S, q, 1000 * (time.perf_counter() - t1) / max(N, 1), aux


def same_motion(frames, start, P, n=600):
    """原始文件的这一截和配对文件是不是同一段动作、有没有错位：比左脚踝的速度曲线。返回相关系数（同一段应接近 1）。"""
    import pico2g1.rotonet as RN
    n = int(min(n, len(P), len(frames) - start))
    a = np.array([frames[start + i]["LeftFoot"][0] for i in range(n)]); b = np.asarray(P[:n, RN.A["l_ankle"]], np.float64)
    va, vb = np.linalg.norm(np.diff(a, axis=0), axis=1), np.linalg.norm(np.diff(b, axis=0), axis=1)
    return float(np.corrcoef(va, vb)[0, 1]) if va.std() > 1e-9 and vb.std() > 1e-9 else 0.0


def run_gmr(cls, frames, height, frame_time, start, stop):
    """原始文件的 [start, stop) 帧逐帧求解。返回 (各帧的时刻（这一截的开头为 0）, qpos, 每次求解耗时毫秒的数组)。"""
    with contextlib.redirect_stdout(io.StringIO()):
        r = cls(src_human="bvh_lafan1", tgt_robot="unitree_g1", actual_human_height=height, verbose=False)
    for _ in range(10):                                                      # 第一帧多解几次：让它从默认姿态走到第一帧的解，不算进结果
        r.retarget(frames[start])
    Q, dur = [], []
    for i in range(start, stop):
        t1 = time.perf_counter(); q = np.asarray(r.retarget(frames[i]), np.float64).copy(); dur.append(time.perf_counter() - t1); Q.append(q)
    return (np.arange(stop - start)) * frame_time, np.array(Q), 1000 * np.array(dur)


def metrics(m, q, tq, p, legs, ank, knees, step_s):
    import pico2g1.rotonet as RN, pico2g1.train_rotonet as TR
    P, c = p["P"], p["t_h"]; g = float(p["ground_z"])
    it = lambda X: np.stack([np.interp(tq, c, X[:, k]) for k in range(3)], -1)
    Ph = np.stack([it(P[:, RN.A["l_ankle"]]), it(P[:, RN.A["r_ankle"]])], 1); Oh = it(RN.body_origin(P))
    vh = np.linalg.norm(np.diff(Ph[..., :2], axis=0), axis=-1) / step_s
    pm = (vh < 0.03) & (Ph[1:, :, 2] < g + 0.03)                                             # 人的这只脚踩实了
    b = TR.body_positions(m, q)[:, ank]; v = np.linalg.norm(np.diff(b[..., :2], axis=0), axis=-1) / step_s
    dj = np.degrees(np.abs(np.diff(q[:, 7:][:, legs], axis=0)))
    acc = np.diff(q[:, 7:][:, legs], 2, axis=0) / step_s ** 2
    # GMR 读 LAFAN1 时用的水平坐标轴和配对文件不同（差一个绕竖直轴的固定转角）：每段先求出这个转角，把机器人这边转过去再比
    A_ = np.concatenate([q[:, None, :2], b[..., :2]], 1); B_ = np.concatenate([Oh[:, None, :2], Ph[..., :2]], 1)
    A_, B_ = (A_ - A_.mean((0, 1))).reshape(-1, 2), (B_ - B_.mean((0, 1))).reshape(-1, 2)
    yaw = float(np.arctan2((A_[:, 0] * B_[:, 1] - A_[:, 1] * B_[:, 0]).sum(), (A_ * B_).sum())); cz, sz = np.cos(yaw), np.sin(yaw)
    Rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]])
    r = (b - q[:, None, :3]) @ Rz.T; h = Ph - Oh[:, None]; res = []
    for f in range(2):
        hc, rc = h[:, f] - h[:, f].mean(0), r[:, f] - r[:, f].mean(0); s = (hc * rc).sum() / (hc * hc).sum(); res.append(rc - s * hc)
    return dict(v_planted=v[pm], foot_z=b[1:, :, 2][pm], acc=acc.ravel(), dj=dj.max(1), dj_joint=dj.argmax(1), dj_t=tq[1:], ankle_res=np.concatenate(res).ravel(),
                knee=np.degrees(q[:, 7:][:, knees]).ravel(), rel=r, legq=q[:, 7:][:, legs], yaw=np.degrees(yaw))


def summarise(parts):
    cat = lambda k: np.concatenate([x[k] for x in parts])
    v, z, dj, knee = cat("v_planted"), cat("foot_z"), cat("dj"), cat("knee")
    return dict(slide=100 * float(v.mean()) if len(v) else float("nan"), skate=100 * float(np.mean(v > 0.05)) if len(v) else float("nan"),
                acc=float(np.sqrt(np.mean(cat("acc") ** 2))), jump_max=float(dj.max()), jumps10=int((dj > 10).sum()),
                ankle_fit=1000 * float(np.sqrt(np.mean(cat("ankle_res") ** 2)) * np.sqrt(3)),
                foot_z_med=1000 * float(np.median(z)) if len(z) else float("nan"), foot_z_p5=1000 * float(np.percentile(z, 5)) if len(z) else float("nan"),
                foot_z_p95=1000 * float(np.percentile(z, 95)) if len(z) else float("nan"), knee_at_limit=100 * float(np.mean(knee < -4.5)), ticks=int(len(dj) + len(parts)))


def main(argv=None, printer=print):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True, nargs="+", help="网络文件，可以给几个"); ap.add_argument("--pairs", required=True); ap.add_argument("--raw", required=True)
    ap.add_argument("--gmr_dir", default=None, help="GMR 仓库里的 general_motion_retargeting 目录；不给就按已安装的包导入")
    ap.add_argument("--mjcf", required=True); ap.add_argument("--clips", type=int, default=12, help="最多用几段留出片段")
    ap.add_argument("--seconds", type=float, default=40.0, help="每段最多用开头这么多秒"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--val-frac", type=float, default=0.02); ap.add_argument("--max-check-mm", type=float, default=35.0)
    ap.add_argument("--piece-seconds", type=float, default=60.0, help="换骨架时每截的长度（human_to_roto_dataset.sh 用的是 60 秒）")
    ap.add_argument("--all", action="store_true", help="不按留出筛选，目录里的片段都可以用（只为了试工具）"); ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    import mujoco, torch
    import pico2g1.rotonet as RN, pico2g1.train_rotonet as TR
    from pico2g1.model import make_net
    warnings.filterwarnings("ignore"); torch.set_num_threads(1)
    pairs = TR.load_pairs(os.path.expanduser(a.pairs), max_check_mm=a.max_check_mm)
    pairs = TR.repair_pairs(pairs, printer=printer)                         # 躺着、趴着的帧会把地面高度算低，新旧网络都用修正后的
    if a.all:
        val = pairs
    else:                                                                   # 和训练脚本相同的留出规则
        _, val = TR.split_by_motion(pairs, max(a.val_frac, min(0.2, 20.0 / max(len(pairs), 1))), a.seed)
    printer(f"配对 {len(pairs)} 段，其中留出 {len(val)} 段" + ("（--all：没有按留出筛选）" if a.all else ""))
    cls, load = load_gmr_lafan1(a.gmr_dir)
    m = TR.load_kinematic_model(os.path.expanduser(a.mjcf))
    bn = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) for b in range(1, m.nbody)]; jn = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(1, m.njnt)]
    ank = [i for i, n in enumerate(bn) if "ankle_roll" in n]; legs = [i for i, n in enumerate(jn) if any(k in n for k in ("hip", "knee", "ankle"))]
    knees = [i for i, n in enumerate(jn) if "knee" in n]
    nets = {}
    for path in a.ckpt:
        ck = torch.load(os.path.expanduser(path), map_location="cpu", weights_only=False)
        net = make_net(int(ck["K"]) * RN.F_DIMS[ck["feat"]] + int(ck.get("n_prev", RN.N_PREV)) * RN.N_OUT + 1, RN.N_OUT, ck["d"], ck["layers"], ck.get("arch"))
        net.load_state_dict(ck["state"]); net.eval()
        nets["网络 " + os.path.basename(os.path.dirname(os.path.abspath(os.path.expanduser(path))))] = (ck, net)
    k0 = next(iter(nets)); nets = {k0: nets[k0], k0 + "+腿修正": (dict(nets[k0][0], leg_guard=True), nets[k0][1]), **nets}       # 第一个网络另外算一份加了腿部保护修正的（pico2g1/leg_guard.py）
    rng = np.random.default_rng(a.seed)
    order = [val[i] for i in np.random.default_rng(a.seed).permutation(len(val))]
    acc = {k: [] for k in ["GMR", *nets, "roto（参照）"]}; vs = {k: dict(leg=[], ank=[]) for k in ["GMR", *nets]}
    t_gmr, t_net, used, cache = [], {k: [] for k in nets}, 0, {}
    per_cache = {}; clip_names = []; aux = []                                # aux：每段里各拍“髋连线的水平程度”和输入坐标系的朝向（各网络的输入相同）

    def per_of(raw, ft):
        """一截有多少帧：同一个原始文件切出来的各截里最长的那个（整截都是这个长度）；只有一截时按 --piece-seconds。"""
        if raw not in per_cache:
            n_ = [len(x["P"]) for x in pairs if raw_of(x["name"], a.raw) == (raw, raw_of(x["name"], a.raw)[1]) and raw_of(x["name"], a.raw)[1] is not None]
            per_cache[raw] = max(n_) if len(n_) > 1 else max(2, int(round(a.piece_seconds / ft)))
        return per_cache[raw]

    for p in order:
        if used >= a.clips:
            break
        raw, piece = raw_of(p["name"], a.raw)
        if raw is None:
            printer(f"  {p['name']}: 找不到对应的原始文件，跳过"); continue
        if raw not in cache:
            cache.clear(); cache[raw] = load(raw)                            # 一次只留一个原始文件在内存里
        frames, height = cache[raw]
        ft = float(p["t_h"][1] - p["t_h"][0])                                # 配对里的人体点没有降帧，间隔就是原始文件的帧间隔
        start = 0 if piece is None else piece * per_of(raw, ft)
        corr = same_motion(frames, start, p["P"])
        if corr < 0.95:                                                      # 对不上就不比，免得把错位算成 GMR 的误差
            printer(f"  {p['name']}: 和原始文件第 {start} 帧起的一截对不上（脚踝速度的相关系数 {corr:.2f}），跳过"); continue
        n_use = int(min(len(p["P"]), len(frames) - start, round(a.seconds / ft)))
        if n_use < 200:
            printer(f"  {p['name']}: 只有 {n_use} 帧，太短，跳过"); continue
        pc = dict(p, P=p["P"][:n_use], t_h=p["t_h"][:n_use]); keep = p["t_r"] <= pc["t_h"][-1] + 1e-9; pc["t_r"], pc["qpos"] = p["t_r"][keep], p["qpos"][keep]
        tg, qg, dur = run_gmr(cls, frames, height, ft, start, start + n_use); t_gmr.append(dur)
        tq = None; out = {}
        for k, (ck, net) in nets.items():
            tc, qn, ms, ax_ = run_network(ck, net, pc, m, np.random.default_rng(a.seed + used)); t_net[k].append(ms)
            lead = int(max(RN.POLICY_STEPS) - min(RN.POLICY_STEPS)) + 8          # 开头几拍是启动过程，不算
            tq = tc[lead:] if tq is None else tq; out[k] = qn[lead:]; aux_c = {kk: vv[lead:] for kk, vv in ax_.items()}
        ok = (tq >= max(tg[0], pc["t_r"][0])) & (tq <= min(tg[-1], pc["t_r"][-1])); tq = tq[ok]
        out = {k: v[ok] for k, v in out.items()}; aux.append({kk: vv[ok] for kk, vv in aux_c.items()})
        out["GMR"] = nlerp_qpos(tg, qg, tq); out["roto（参照）"] = RN.interp_qpos(pc["t_r"], pc["qpos"], tq)
        ms_ = {k: metrics(m, q, tq, pc, legs, ank, knees, RN.STEP_S) for k, q in out.items()}
        for k in acc:
            acc[k].append(ms_[k])
        ref = ms_["roto（参照）"]
        for k in vs:
            vs[k]["leg"].append(np.degrees(ms_[k]["legq"] - ref["legq"]).ravel())
            d_ = ms_[k]["rel"] - ref["rel"]; vs[k].setdefault("world", []).append((tq, 1000 * np.linalg.norm(d_ - d_.mean(0), axis=-1).reshape(len(d_), -1).max(1)))
            vs[k]["ank"].append(np.linalg.norm(d_ - d_.mean(0), axis=-1).ravel())
        used += 1; clip_names.append(p["name"])
        printer(f"  [{used}] {p['name']}  {len(tq) * RN.STEP_S:.0f} 秒；和原始文件对齐（相关系数 {corr:.3f}）；GMR 的水平坐标轴相对配对文件转了 {ms_['GMR']['yaw']:+.0f}°")
    if not used:
        raise SystemExit("没有可用的片段")
    printer(f"\n共 {used} 段，{sum(len(x['dj']) for x in acc['GMR']) * RN.STEP_S:.0f} 秒")
    g_ = np.concatenate(t_gmr)
    printer(f"GMR 每次求解：中位数 {np.median(g_):.2f} ms，99% {np.percentile(g_, 99):.2f} ms，最大 {g_.max():.1f} ms（30 帧/秒输入）")
    for k in nets:
        printer(f"{k} 每拍（特征 + 网络 + 定根）：{np.mean(t_net[k]):.2f} ms")
    hdr = f"{'':<22}{'滑动 cm/s':>10}{'打滑 %':>8}{'腿加速度':>10}{'突变最大°':>10}{'>10°拍数':>9}{'脚踝贴合 mm':>12}{'踩实时脚高 mm（5%..95%）':>26}{'膝到限位 %':>10} | {'对 roto：腿 °':>12}{'脚踝 mm':>9}"
    printer("\n" + hdr); res = {}
    for k in acc:
        r = summarise(acc[k]); res[k] = r
        tail = "" if k not in vs else f" | {float(np.sqrt(np.mean(np.concatenate(vs[k]['leg']) ** 2))):>12.2f}{1000 * float(np.sqrt(np.mean(np.concatenate(vs[k]['ank']) ** 2))):>9.1f}"
        if k in vs:
            r["leg_vs_roto_deg"] = float(np.sqrt(np.mean(np.concatenate(vs[k]["leg"]) ** 2))); r["ankle_vs_roto_mm"] = 1000 * float(np.sqrt(np.mean(np.concatenate(vs[k]["ank"]) ** 2)))
        printer(f"{k:<22}{r['slide']:>10.2f}{r['skate']:>8.1f}{r['acc']:>10.1f}{r['jump_max']:>10.1f}{r['jumps10']:>9d}{r['ankle_fit']:>12.1f}"
                f"{r['foot_z_med']:>12.0f} ({r['foot_z_p5']:>4.0f}..{r['foot_z_p95']:>4.0f}){r['knee_at_limit']:>12.1f}{tail}")
    # 按动作类别分开看：倒地、地面、被推这类动作和行走跑动差别很大，混在一起的平均数容易误导
    kind = lambda n: "倒地、地面、被推" if any(k in n.lower() for k in ("ground", "fall", "push")) else "行走、跑动及其他"
    for kd in sorted(set(kind(n) for n in clip_names)):
        ids = [i for i, n in enumerate(clip_names) if kind(n) == kd]
        printer(f"\n—— {kd}：{len(ids)} 段，{sum(len(acc['GMR'][i]['dj']) for i in ids) * RN.STEP_S:.0f} 秒"); printer(hdr)
        for k in acc:
            r = summarise([acc[k][i] for i in ids]); res[f"{kd}|{k}"] = r
            tail = "" if k not in vs else (f" | {float(np.sqrt(np.mean(np.concatenate([vs[k]['leg'][i] for i in ids]) ** 2))):>12.2f}"
                                           f"{1000 * float(np.sqrt(np.mean(np.concatenate([vs[k]['ank'][i] for i in ids]) ** 2))):>9.1f}")
            printer(f"{k:<22}{r['slide']:>10.2f}{r['skate']:>8.1f}{r['acc']:>10.1f}{r['jump_max']:>10.1f}{r['jumps10']:>9d}{r['ankle_fit']:>12.1f}"
                    f"{r['foot_z_med']:>12.0f} ({r['foot_z_p5']:>4.0f}..{r['foot_z_p95']:>4.0f}){r['knee_at_limit']:>12.1f}{tail}")
    printer("\n逐段（每种方法三个数：滑动 cm/s / 脚踝贴合 mm / 踩实时脚高的 95% 分位 mm）：")
    printer(f"{'':<44}" + "".join(f"{k:>24}" for k in acc))
    for i, n in enumerate(clip_names):
        row = []
        for k in acc:
            r = summarise([acc[k][i]]); row.append(f"{r['slide']:>8.2f} /{r['ankle_fit']:>6.1f} /{r['foot_z_p95']:>5.0f}")
        printer(f"{n:<44}" + "".join(f"{x:>26}" for x in row))
    printer("\n各方法单拍变化最大的 4 处（腿部关节；片段、时刻、关节、这一拍变了多少度、同一拍 roto 变了多少度；"
            "髋连线的水平程度 1 = 水平、0 = 竖直（侧躺），输入坐标系的朝向这一拍转了多少度）：")
    leg_names = [jn[i] for i in legs]
    for k in acc:
        if k.startswith("roto"):
            continue
        top = sorted(((float(x["dj"][j]), i, j) for i, x in enumerate(acc[k]) for j in np.argsort(x["dj"])[-4:]), reverse=True)[:4]
        for v_, i, j in top:
            x = acc[k][i]; ref = acc["roto（参照）"][i]
            printer(f"  {k:<14}{clip_names[i]:<42}{x['dj_t'][j]:>6.1f} 秒  {leg_names[int(x['dj_joint'][j])]:<26}{v_:>6.1f}°   roto {float(ref['dj'][j]):>5.1f}°"
                    f"   髋连线 {float(aux[i]['hip'][j + 1]):.2f}  坐标系转了 {abs(float(aux[i]['yaw'][j + 1] - aux[i]['yaw'][j])):>5.1f}°")
    printer("\n网络的脚踝（相对根）和 roto 差得最多的片段（99% 分位、最大值毫米，最大值出现的时刻）：")
    for k in nets:
        w = sorted(((float(np.percentile(e, 99)), float(e.max()), float(t[min(int(e.argmax()), len(t) - 1)]), clip_names[i]) for i, (t, e) in enumerate(vs[k]["world"])), reverse=True)[:5]
        for x in w:
            printer(f"  {k:<16}{x[3]:<44}{x[0]:>7.0f}{x[1]:>7.0f}   {x[2]:>6.1f} 秒")
    # 网络比 roto 多变 10° 以上的拍：有多少出在“髋连线接近竖直”（侧躺）的时候
    for k in nets:
        tot = side = turn = n_side = n_all = 0
        for i, x in enumerate(acc[k]):
            exc = (x["dj"] - acc["roto（参照）"][i]["dj"]) > 10; low = aux[i]["hip"][1:] < 0.6; dy = np.abs(np.diff(aux[i]["yaw"])) > 10
            tot += int(exc.sum()); side += int((exc & low).sum()); turn += int((exc & dy).sum()); n_side += int(low.sum()); n_all += len(low)
        printer(f"{k}：比 roto 多变 10° 以上的共 {tot} 拍，其中髋连线接近竖直时 {side} 拍、输入坐标系同一拍转了 10° 以上的 {turn} 拍；"
                f"髋连线接近竖直的拍占全部的 {100 * n_side / max(n_all, 1):.1f}%")
    for k, (ck, _) in nets.items():
        if ck.get("guard_act"):
            act = np.concatenate(ck["guard_act"]); printer(f"{k}：修正介入的拍占 {100 * np.mean(act > 0):.1f}%")
    if a.json:
        json.dump(res, open(os.path.expanduser(a.json), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return res


if __name__ == "__main__":
    main()
