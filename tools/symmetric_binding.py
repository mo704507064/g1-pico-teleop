#!/usr/bin/env python3
"""把 roto 的 G1 机器人目录做成左右对称的绑定：右半边 = 左半边的镜像。只复制、不改原目录；OUT 必须不存在。

    cd <roto 仓库> && .venv/bin/python <本仓库>/tools/symmetric_binding.py IN OUT [--rig soma_rig.npz]

为什么：绑定（机器人表面的点 ↔ 人体表面的点）是从随机初值配出来的，左右不对称：左前臂的点一半在前臂连杆上，右前臂一个也没有。
同一个姿势，左右手臂解出来差：肘约 6°、腕横滚约 7°、腕偏航约 29°（docs/bones_seed_workflow.zh.md）。以前只给 BONES-SEED 打了“右臂抄左臂”的补丁，别的来源没有。
做法：机器人左侧和中线左半边的点留下，翻到右边；人体一侧把同一个点按左右翻过去，落到人体网格最近的面上（人体网格左右差约 2 毫米）。权重、分段跟着翻。
"""
import argparse
import re
import shutil
from pathlib import Path

import numpy as np

S = np.array([1.0, -1.0, 1.0]); X = np.array([-1.0, 1.0, 1.0])                                  # 机器人：y 是左右；SOMA：x 是左右


def other(n):
    return re.sub(r"^(left|right)", lambda m: "right" if m[1] == "left" else "left", str(n))


def world(m, d, bodies, p, v=False):
    o = np.empty_like(p)
    for i, (b, x) in enumerate(zip(bodies, p)):
        k = m.body(str(b)).id; o[i] = d.xmat[k].reshape(3, 3) @ x + (0 if v else d.xpos[k])
    return o


def closest(p, t):
    """p (3,) 到每个三角形 t (F, 3, 3) 的最近点（Ericson 的分区法，按重心坐标）→ (F, 3) 点、(F, 3) 重心坐标"""
    a, b, c = t[:, 0], t[:, 1], t[:, 2]; ab, ac, ap = b - a, c - a, p - a; dot = lambda x, y: np.einsum("ij,ij->i", x, y); clip = lambda x: np.clip(x, 0, 1); n = len(t)
    d1, d2 = dot(ab, ap), dot(ac, ap); bp = p - b; d3, d4 = dot(ab, bp), dot(ac, bp); cp = p - c; d5, d6 = dot(ab, cp), dot(ac, cp); va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
    den = np.where(np.abs(va + vb + vc) < 1e-18, 1.0, va + vb + vc); w = np.stack((va, vb, vc), 1) / den[:, None]; bad = (w < 0).any(1) | (np.abs(va + vb + vc) < 1e-18)
    if bad.any():                                                          # 落在外面：取三条边上最近的
        best = np.full(n, np.inf)
        for i, j in ((0, 1), (1, 2), (2, 0)):
            e = t[:, j] - t[:, i]; u = clip(dot(p - t[:, i], e) / np.maximum(dot(e, e), 1e-18)); q = np.linalg.norm(t[:, i] + u[:, None] * e - p, axis=1); m = bad & (q < best); best[m] = q[m]; w[m] = 0; w[m, i] = 1 - u[m]; w[m, j] = u[m]
    return np.einsum("fcx,fc->fx", t, w), w


def snap(p, n, T, F, tri, nor):
    """人体网格上离 p 最近、朝向和 n 大致相同的面（嘴里、眼球这些里层的面朝向不同，不会选到）→ 面号、重心坐标、点"""
    ok = np.flatnonzero((nor @ n > 0.3) & (np.abs(tri.mean(1) - p).max(1) < 0.08)); q, w = closest(p, tri[ok]); k = int(np.argmin(np.linalg.norm(q - p, axis=1))); return ok[k], w[k], q[k]


def face_sets(F, fid, bary):
    """每个点所在的面，加上点落在边、顶点上时共用它的其他面（roto tools/bind_robot.py 的 soma_fields 同一规则，TIE_BARY = 1e-6）"""
    ns, nf = [], []
    for k, (f, b) in enumerate(zip(fid, bary)):
        keep = F[f][b >= 1e-6]; ties = [g for g in np.flatnonzero(np.isin(F, keep).sum(1) == len(keep)) if g != f]; ns += [k] * (1 + len(ties)); nf += [f] + ties
    return np.array(ns, np.int32), np.array(nf, np.int32)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("src", type=Path); ap.add_argument("dst", type=Path); ap.add_argument("--rig", default=None); a = ap.parse_args()
    if a.dst.exists():
        raise SystemExit(f"{a.dst} 已经存在：换一个名字")
    import mujoco
    from roto.datasets.soma import RIG, load_rig
    z, s = dict(np.load(a.src / "retarget_slots.npz")), dict(np.load(a.src / "soma_targets.npz")); r = load_rig(a.rig or RIG); F, T = r["faces"], r["template_vertices"].astype(np.float64)
    m = mujoco.MjModel.from_xml_path(str(a.src / str(z["model_file"]))); d = mujoco.MjData(m); d.qpos[:3], d.qpos[3:7] = z["bind_root_pos"], z["bind_root_quat"]
    for n, q in zip(z["bind_joint_names"], z["bind_joint_qpos"]):
        d.qpos[m.joint(str(n)).qposadr[0]] = q
    q0 = {str(n): float(q) for n, q in zip(z["bind_joint_names"], z["bind_joint_qpos"])}
    for n, q in q0.items():                                                                    # 绑定姿势本身要左右对称
        k = -1 if re.search("roll|yaw", n) else 1; assert abs(q0[other(n)] - (q if n.startswith("waist") and k > 0 else k * q)) < 1e-6, (n, q)
    mujoco.mj_kinematics(m, d); B = z["body_names"]; W, N = world(m, d, B, z["local_pos"]), world(m, d, B, z["local_normals"], True); assert np.abs(W - z["bind_world_pos"]).max() < 1e-4
    mid = np.array([not str(b).startswith(("left", "right")) for b in B]); left = np.array([str(b).startswith("left") for b in B]); cen = mid & (np.abs(W[:, 1]) < 0.004); take = left | (mid & (W[:, 1] >= 0.004)); i = np.flatnonzero(take); c = np.flatnonzero(cen)
    print(f"原来 {len(B)} 个对应点：左 {left.sum()}，右 {(~left & ~mid).sum()}，中间 {mid.sum()}；留下左半边 {len(i)}、正中 {len(c)}，新的共 {2 * len(i) + len(c)}")
    idx = np.r_[i, i, c]; flip = np.r_[np.zeros(len(i), bool), np.ones(len(i), bool), np.zeros(len(c), bool)]; body = np.array([other(B[k]) if f else str(B[k]) for k, f in zip(idx, flip)]); sg = np.where(flip[:, None], S, 1.0)
    lp, ln = z["local_pos"][idx] * sg, z["local_normals"][idx] * sg; on = np.arange(2 * len(i), len(idx)); lp[on, 1] = np.where(np.abs(lp[on, 1]) < 0.02, 0.0, lp[on, 1]); ln[on, 1] = 0.0; ln /= np.linalg.norm(ln, axis=1, keepdims=True)      # 正中的点放到正中
    Wn, Nn = world(m, d, body, lp), world(m, d, body, ln, True); e = np.abs(Wn[len(i): 2 * len(i)] - Wn[: len(i)] * S).max(); assert e < 1e-3, f"机器人左右连杆不是镜像（差 {1000 * e:.1f} mm）"
    # 人体一侧：原来的点在 T 姿势网格上的位置，翻到另一边，落到最近的外表面
    f0, b0 = s["slot_face_ids"], s["slot_bary"].astype(np.float64); P = np.einsum("kcx,kc->kx", T[F[f0]], b0); fid, bary = f0[idx].copy(), s["slot_bary"][idx].astype(np.float64).copy(); k = np.r_[np.arange(len(i), 2 * len(i)), on]; Q = P[idx[k]] * X; Q[len(i):, 0] = 0.0
    tri = T[F]; nor = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]); nor /= np.maximum(np.linalg.norm(nor, axis=1, keepdims=True), 1e-18); want = nor[f0[idx[k]]] * X; R = [snap(p, n, T, F, tri, nor) for p, n in zip(Q, want)]
    fid[k] = [x[0] for x in R]; bary[k] = [x[1] for x in R]; cp = np.array([x[2] for x in R]); far = np.linalg.norm(cp - Q, axis=1); print(f"人体上翻过去的点离网格：中位 {1000 * np.median(far):.1f} mm，最大 {1000 * far.max():.1f} mm"); assert far.max() < 0.02
    C = d.xmat[m.body(str(z["center_body"])).id].reshape(3, 3); ns, nf = face_sets(F, fid, bary); part = [str(x) for x in z["part_names"]]
    swap = {n: j for j, n in enumerate(part)}; pid = np.array([swap[other(part[z["part_ids"][q]])] if f and part[z["part_ids"][q]].lower().startswith(("left", "right")) else z["part_ids"][q] for q, f in zip(idx, flip)], dtype=z["part_ids"].dtype)
    ids = np.array([z["slot_ids"][q] + (4096 if f else 0) for q, f in zip(idx, flip)], dtype=z["slot_ids"].dtype); assert len(set(ids.tolist())) == len(ids)
    z.update(slot_ids=ids, body_names=body.astype(z["body_names"].dtype), local_pos=lp, local_normals=ln, point_costs=z["point_costs"][idx], normal_costs=z["normal_costs"][idx], part_ids=pid, bind_world_pos=Wn, bind_world_normals=Nn)
    s.update(slot_face_ids=fid.astype(np.int32), slot_bary=bary.astype(np.float32), normal_slot=ns, normal_face_ids=nf, robot_tpose_normals=(Nn @ C)[:, [1, 2, 0]], slot_ids=ids); shutil.copytree(a.src, a.dst)
    for p in (a.dst / "parc_targets.npz", a.dst / ".done"):                                    # PARC 的绑定没有翻，用不到
        p.unlink(missing_ok=True)
    np.savez(a.dst / "retarget_slots.npz", **z); np.savez(a.dst / "soma_targets.npz", **s); (a.dst / "SYMMETRIC").write_text("tools/symmetric_binding.py: right = mirror of left\n"); (a.dst / ".done").touch(); print(f"对称的绑定：{a.dst}")


if __name__ == "__main__":
    main()
