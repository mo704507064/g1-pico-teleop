#!/usr/bin/env python3
"""各数据集上检查：重定向网络 + 手腕解算 + 手部保护（pico2g1/hand_guard.py），手还穿不穿身体、代价多大。只读。

    python3 tools/check_hand_guard.py --ckpt v7.pt --pairs ~/roto_pairs_v7/{bones,roto_lafan1,roto_100style,small} --mjcf G1.xml --mesh ~/roto_rubber/g1_rubber/g1_retarget.xml
每个数据集取留出片段（和训练时留出的完全一样；--all 则全用），按 50 Hz 闭环回放。手腕：让手的朝向等于标签里手的朝向，和真机上按 PICO 手的朝向算是同一回事。
手穿身体按 roto 橡胶手网格量（--mesh），不是保护自己用的那套胶囊，所以算独立检验。超过 5 mm 算穿。
"""
import argparse
import os
import sys
from multiprocessing import get_context

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..")); W = {}


def init(ckpt, mjcf, mesh):
    import mujoco
    import torch
    import pico2g1.train_rotonet as TR
    from pico2g1.hand_guard import BODY, MOVE
    torch.set_num_threads(1); ck = torch.load(ckpt, map_location="cpu", weights_only=True); RN = TR.RN; n_in = int(ck["K"]) * RN.F_DIMS[ck["feat"]] + int(ck.get("n_prev", RN.N_PREV)) * RN.N_OUT + 1
    net = TR.make_net(n_in, RN.N_OUT, ck["d"], ck["layers"], ck.get("arch")); net.load_state_dict(ck["state"]); net.eval(); mm = mujoco.MjModel.from_xml_path(mesh); B = lambda n: mujoco.mj_name2id(mm, mujoco.mjtObj.mjOBJ_BODY, n)
    hand = [B(f"{s}_{n}") for s in ("left", "right") for n in MOVE]; body = [B(n) for n in BODY]; elb = {B("left_elbow_link"), B("right_elbow_link")}; tor = {B("torso_link"), B("waist_yaw_link"), B("waist_roll_link")}
    P = {(min(a, b), max(a, b)) for a in hand for b in body if b >= 0 and not (a in elb and b in tor)} | {(min(a, b), max(a, b)) for a in hand[:3] for b in hand[3:]}
    W.update(ck=ck, net=net, m=TR.load_kinematic_model(mjcf), cap=mujoco.MjModel.from_xml_path(os.path.join(HERE, "..", "assets", "g1_hand_guard.xml")), mesh=mm, md=mujoco.MjData(mm), P=P, wr=[B("left_wrist_yaw_link"), B("right_wrist_yaw_link")])


def depth(Q):
    import mujoco
    m, d = W["mesh"], W["md"]; D = np.zeros(len(Q)); X = np.zeros((len(Q), 2, 3))
    for i, q in enumerate(Q):
        d.qpos[:] = q; mujoco.mj_kinematics(m, d); mujoco.mj_collision(m, d); X[i] = d.xpos[W["wr"]]
        if d.ncon:
            g = np.asarray(d.contact.geom); b = np.sort(m.geom_bodyid[g], 1)
            for (u, v), r in zip(b.tolist(), np.asarray(d.contact.dist)):
                if (u, v) in W["P"]:
                    D[i] = max(D[i], -1000 * r)
    return D, X


def one(p):
    import mujoco
    import pico2g1.train_rotonet as TR
    from pico2g1.hand_guard import HandGuard
    from pico2g1.wrist import euler_from_matrix
    RN, ck, m = TR.RN, W["ck"], W["m"]; rng = np.random.default_rng(0); t0, t1 = max(p["t_h"][0], p["t_r"][0]), min(p["t_h"][-1], p["t_r"][-1]); c, arr = TR.sim_stream(rng, t0, t1 - 0.005); Pc = RN.interp_points(p["t_h"], p["P"], c); g = float(p["ground_z"]); leg = float(p["leg"]) if p.get("pseudo") else float(np.median(RN.leg_length(Pc)))
    T = np.arange(t0 + 0.62, t1 - 0.02, RN.STEP_S); pos = np.searchsorted(arr, T, side="right") - 1; T, pos = T[pos >= 45], pos[pos >= 45]
    if len(T) < 25:
        return None
    J = pos[:, None] - np.arange(44)[None]; age = T[:, None] - c[J]; sel = RN.pick_inputs(age, np.ones_like(age, bool)); ii = np.take_along_axis(J, sel, 1); N = len(T)
    X, fr = RN.window_features(Pc[ii], np.take_along_axis(age, sel, 1), np.full(N, g), np.full(N, leg), ck["feat"], yaw=RN.tick_yaw(ck, Pc, c, ii[:, -1]))
    if p.get("scale") is not None:
        fr["c"] = np.full(N, float(p["scale"]))
    q = TR.rollout_chain(W["net"], ck, X, fr, TR.make_anchor(m, float(ck["z_stand"]))); L = RN.interp_qpos(p["t_r"], p["qpos"], T - RN.COMMIT_S)
    cm = W["cap"]; d = mujoco.MjData(cm); nm = lambda k, n: mujoco.mj_name2id(cm, k, n); O = mujoco.mjtObj
    for s in ("left", "right"):                                                  # 手的朝向 = 标签里手的朝向
        el, ha = nm(O.mjOBJ_BODY, s + "_elbow_link"), nm(O.mjOBJ_BODY, s + "_wrist_yaw_link"); js = [nm(O.mjOBJ_JOINT, f"{s}_wrist_{a}_joint") for a in ("roll", "pitch", "yaw")]; ad = cm.jnt_qposadr[js]; prev = None
        for i in range(N):
            d.qpos[:] = L[i]; mujoco.mj_kinematics(cm, d); R = d.xmat[ha].reshape(3, 3).copy(); d.qpos[:] = q[i]; mujoco.mj_kinematics(cm, d); a = np.radians(euler_from_matrix(d.xmat[el].reshape(3, 3).T @ R, "XYZ")); a = a if prev is None else prev + (a - prev + np.pi) % (2 * np.pi) - np.pi; q[i, ad] = np.clip(a, cm.jnt_range[js, 0], cm.jnt_range[js, 1]); prev = a
    G = HandGuard(cm); h = np.array([G.step(x) for x in q]); a = [i for i in range(7, 36) if any(k in cm.joint(i - 6).name for k in ("shoulder", "elbow", "wrist"))]; (D0, X0), (D1, X1), (DL, XL) = depth(q), depth(h), depth(L); acc = lambda x: (np.diff(x[:, a], 2, axis=0) ** 2).mean() * 2500 ** 2; jp = lambda x: np.degrees(np.abs(np.diff(x[:, a], axis=0))).max()
    e = lambda X, Q: 1000 * np.linalg.norm((X - Q[:, None, :3]) - (XL - L[:, None, :3]), axis=2)
    assert np.array_equal(np.delete(h, a, 1), np.delete(q, a, 1))
    return dict(g=p["group"], name=str(p.get("name", "")), n=N, d0=D0, d1=D1, dl=DL, mv=1000 * np.linalg.norm(X1 - X0, axis=2).max(1), e0=e(X0, q).mean(1), e1=e(X1, h).mean(1), a0=acc(q), a1=acc(h), j0=jp(q), j1=jp(h))


def main(argv=None, printer=print):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("--ckpt", required=True); ap.add_argument("--pairs", nargs="+", required=True); ap.add_argument("--mjcf", required=True); ap.add_argument("--mesh", required=True); ap.add_argument("--all", action="store_true"); ap.add_argument("--clips", type=int, default=200); ap.add_argument("--workers", type=int, default=16); a = ap.parse_args(argv)
    import pico2g1.train_rotonet as TR
    ex = os.path.expanduser; pairs = TR.load_pairs([ex(d) for d in a.pairs], max_check_mm=35.0, qpos_dtype=np.float32, printer=printer); tr, va = [], []
    for g in sorted({p["group"] for p in pairs}):
        ps = [p for p in pairs if p["group"] == g]; t, v = TR.split_by_motion(ps, max(0.02, min(0.2, 20.0 / max(len(ps), 1))), 0); tr += [] if a.all else t; va += ps if a.all else v
    nt = len(tr); va = [p for p in TR.repair_pairs([dict(p, _val=i >= nt) for i, p in enumerate(tr + va)], printer=printer) if p["_val"]]; rng = np.random.default_rng(0); J = []
    for g in sorted({p["group"] for p in va}):
        ps = [p for p in va if p["group"] == g]; J += [TR.crop_pair(ps[i], 20.0, rng) for i in rng.permutation(len(ps))[: a.clips]]
    with get_context("spawn").Pool(a.workers, init, (ex(a.ckpt), ex(a.mjcf), ex(a.mesh))) as pool:
        R = [r for r in pool.imap_unordered(one, J, chunksize=2) if r]
    printer(f"\n{'数据集':<30}{'段':>4}{'秒':>6} | 手穿身体 >5mm 时间：标签  网络  加保护 | >20mm：网络 加保护 | 最深 mm：网络 加保护 | 手离标签 mm（平均）：网络 加保护 | 手臂加速度：网络 加保护 | 一拍最大跳 °：网络 加保护")
    for g in sorted({r["g"] for r in R}) + ["合计"]:
        x = [r for r in R if g in (r["g"], "合计")]; c = lambda k: np.concatenate([r[k] for r in x]); n = sum(r["n"] for r in x); ac = lambda k: np.sqrt(sum(r[k] * r["n"] for r in x) / n); f = lambda k, t: 100 * (c(k) > t).mean()
        printer(f"{g:<30}{len(x):>4}{n * 0.02:>6.0f} | {f('dl', 5):5.1f}% {f('d0', 5):5.1f}% {f('d1', 5):5.1f}% | {f('d0', 20):5.1f}% {f('d1', 20):5.1f}% | {c('d0').max():4.0f} {c('d1').max():4.0f} | {c('e0').mean():5.1f} {c('e1').mean():5.1f} | {ac('a0'):5.1f} {ac('a1'):5.1f} | {max(r['j0'] for r in x):5.1f} {max(r['j1'] for r in x):5.1f}")
    printer("\n加了保护还穿得最多的片段：")
    for r in sorted(R, key=lambda r: -(r["d1"] > 5).sum())[:10]:
        printer(f"  {r['g']}  {r['name']}  {0.02 * (r['d1'] > 5).sum():.1f} 秒，最深 {r['d1'].max():.0f} mm（不加保护 {0.02 * (r['d0'] > 5).sum():.1f} 秒，{r['d0'].max():.0f} mm）")
    return R


if __name__ == "__main__":
    main()
