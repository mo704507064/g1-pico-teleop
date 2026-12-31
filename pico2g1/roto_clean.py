"""让 roto 把一段现成的机器人动作“重算一遍”：没有人体数据的数据集也能过 roto。

roto 平时的输入是人身上一组点（slot）的轨迹，它让机器人身上对应的点去贴这些轨迹，同时满足它的硬约束：
任何部位不穿地、关节范围、关节限速、不自碰撞、动作平滑。这里把“人”换成机器人自己：
用原来的机器人动作做正运动学，算出机器人身上那组点的轨迹，当作目标交给 roto。
  - 原动作本来就满足约束的地方，结果和原动作一样（目标可以被完全贴上）；
  - 原动作穿地、超限位、超速、跳变的地方，roto 在约束之内找最接近的动作；
  - 地面默认就用数据集自己的 z = 0（先用 tools/fix_any4hdmi.py 按站姿校平过的数据集）。roto 自带的地面估计取的是
    “脚最低的那一层”，对人体数据是对的，但机器人数据里深蹲、跪的时候脚常陷进地面，它会把那一层当成地面、把整段抬高
    （本地试验里一段下蹲被抬了 5 cm）。确实需要时用 --floor estimate。
姿态习惯（比如站立时膝盖多直）保持原样，这一步不会把动作变成 roto 从人体解出来的那种风格。
时间不压缩：输出是 30 帧/秒的实际时间（从人体解算时 roto 会按身材比例压缩时间，这里比例是 1）。

只调用 roto 公开的接口（load_robot、solve_clip、Source、Clip、estimate_floor），不改 roto 的代码。要在 roto 的环境里运行：

    cd ~/roto_T800pro && PYTHONPATH=<本仓库> uv run python -m pico2g1.roto_clean DATASET OUT --robot assets/g1_lower [--workers N] [--only 名字片段 ...] [--floor keep|estimate]

DATASET 是 any4hdmi 数据集目录；结果写成 roto run 那样的 OUT/<数据集名>/<片段>.npz，清单 OUT/<数据集名>_stems.txt，
之后的落地处理（ground_clips.py）、导出（to_any4hdmi.py）和从人体解算出来的片段完全一样。
"""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):     # 每个进程只用一个线程，和 roto run 的做法一样。
    os.environ.setdefault(_k, "1")                                            # 不设的话，多核机器上每个进程各开一大堆线程互相抢，反而慢很多倍
import argparse, contextlib, json, sys, time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import numpy as np

OUT_FPS = 30.0


def resample_qpos(q, fps_in, fps_out=OUT_FPS):
    """qpos (T, 7+n)，根四元数 w x y z → 等间隔重采样到 fps_out（位置和关节线性插值，四元数归一化线性插值）。"""
    T = len(q); t = np.arange(0.0, (T - 1) / fps_in + 1e-9, 1.0 / fps_out) * fps_in
    i0 = np.minimum(np.floor(t).astype(int), T - 2); a = (t - i0)[:, None]
    q0, q1 = q[i0], q[i0 + 1].copy()
    sgn = np.sign(np.sum(q0[:, 3:7] * q1[:, 3:7], axis=1, keepdims=True)); q1[:, 3:7] *= np.where(sgn == 0, 1.0, sgn)
    out = (1 - a) * q0 + a * q1
    out[:, 3:7] /= np.linalg.norm(out[:, 3:7], axis=1, keepdims=True)
    return out


def slot_tracks(model, q, slots):
    """机器人身上那组点和法向在每一帧的世界坐标：(T, K, 3)、(T, K, 3)。q 是这个模型顺序的 qpos。"""
    import mujoco
    bid = np.array([mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, str(n)) for n in slots["body_names"]])
    if (bid < 0).any():
        raise ValueError("模型里找不到 roto 的 slot 所在的连杆：" + str(sorted({str(n) for n, b in zip(slots['body_names'], bid) if b < 0})[:5]))
    lp, ln = np.asarray(slots["local_pos"], float), np.asarray(slots["local_normals"], float)
    d = mujoco.MjData(model); T = len(q); P = np.zeros((T, len(bid), 3)); N = np.zeros((T, len(bid), 3))
    for t in range(T):
        d.qpos[:] = q[t]; mujoco.mj_kinematics(model, d)
        R = d.xmat[bid].reshape(-1, 3, 3)
        P[t] = d.xpos[bid] + np.einsum("kij,kj->ki", R, lp); N[t] = np.einsum("kij,kj->ki", R, ln)
    return P, N


def clip_from_qpos(q, fps_in, robot, name, extra_info=None, floor_mode="keep"):
    """一段机器人动作 → roto 的 Clip：目标就是这段动作里机器人自己身上那组点的轨迹，地面按双脚的落地高度放到 z = 0。"""
    import mujoco
    from roto.datasets import soma
    from roto.retarget.clip import Clip
    from roto.retarget.problem import Source
    model = mujoco.MjModel.from_xml_path(str(robot.model_path))
    qr = resample_qpos(np.asarray(q, float), fps_in)
    P, N = slot_tracks(model, qr, robot.slots)
    if floor_mode == "estimate":
        floor = soma.estimate_floor(P, robot.slots["body_names"], robot.slots["foot_body_names"])
    else:
        floor = dict(z0=0.0, z_left=0.0, z_right=0.0, n_stance_frames=0, note="ok")
    P = P - np.array([0.0, 0.0, floor["z0"]])
    empty = np.zeros((len(P), 0, 3))
    src = Source(fps=OUT_FPS, targets=P, normal_targets=N, toe=empty, heel=empty)
    info = dict(source="robot_qpos", scale=1.0, source_floor=floor, source_fps=float(fps_in)); info.update(extra_info or {})
    return Clip(source=src, name=name, info=info), qr


_ROBOT = {}


class warm_from:
    """在这段代码里，roto 的求解从给定的姿势出发，不再自己逐帧找起点（逐帧找时，肩关节可能选到另一组解上去）。"""

    def __init__(self, q):
        self.q = q

    def __enter__(self):
        from roto.retarget import warm
        self.mod, self.old = warm, warm.sequential_warm_start

        def start(solver):
            if self.q.shape != (solver.T, solver.model.nq):
                raise ValueError(f"起点的大小 {self.q.shape} 和问题 {(solver.T, solver.model.nq)} 不一致")
            q = self.q.copy(); q[:, solver.hinge_qpos] = np.stack([solver.clip_hinges(x) for x in q[:, solver.hinge_qpos]])
            return q, dict(time_s=0.0, given=True)
        warm.sequential_warm_start = start

    def __exit__(self, *_):
        self.mod.sequential_warm_start = self.old


def _job(job):
    src_path, out_path, robot_ref, order, fps_in, name, floor_mode, warm_in = job
    try:
        import roto
        if robot_ref not in _ROBOT:
            _ROBOT[robot_ref] = roto.load_robot(robot_ref)
        robot = _ROBOT[robot_ref]
        q = np.load(src_path)["qpos"].astype(np.float64)[:, order]
        if len(q) < 8:
            return dict(name=name, status="short")
        clip, qr = clip_from_qpos(q, fps_in, robot, os.path.basename(out_path)[:-4], dict(source_file=src_path), floor_mode)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        t0 = time.time()
        with (warm_from(qr) if warm_in else contextlib.nullcontext()):
            rec = roto.solve_clip(clip, robot, out_path)
        d = np.load(out_path, allow_pickle=True); qs = d["qpos"].astype(float); n = min(len(qs), len(qr))
        dj = np.degrees(np.sqrt(np.mean((qs[:n, 7:] - qr[:n, 7:]) ** 2))); dz = float(np.median(qs[:n, 2] - qr[:n, 2]))
        return dict(name=name, status="ok", frames=int(len(qs)), seconds=round(time.time() - t0, 1), reason=str(rec.get("reason", "")), joint_rms_deg=float(dj),
                    joint_max_deg=float(np.degrees(np.abs(qs[:n, 7:] - qr[:n, 7:]).max())), root_dz_mm=1000 * dz, floor_mm=1000 * float(clip.info["source_floor"]["z0"]), note=clip.info["source_floor"]["note"])
    except Exception as e:
        return dict(name=name, status="error", error=f"{type(e).__name__}: {e}")


def clean_dataset(dataset, out, robot_ref, workers=8, only=None, printer=print, floor_mode="keep", only_list=None, warm_in=False):
    import glob, mujoco, roto
    dataset, out = os.path.expanduser(dataset), os.path.expanduser(out)
    man = json.load(open(os.path.join(dataset, "manifest.json"), encoding="utf-8"))            # 这里不用 inverse.py 里的读法：那个文件要装 torch
    mroot = os.path.join(dataset, man.get("motions_subdir", "motions"))
    rel = sorted(os.path.relpath(f, mroot) for f in glob.glob(os.path.join(mroot, "**", "*.npz"), recursive=True))
    fps_in = 1.0 / float(man["timestep"]) if float(man.get("timestep", 0) or 0) > 0 else float(man["fps"])
    robot = roto.load_robot(robot_ref); model = mujoco.MjModel.from_xml_path(str(robot.model_path))
    jn = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(1, model.njnt)]
    names = list(man["qpos_names"]); root = ["root_tx", "root_ty", "root_tz", "root_qw", "root_qx", "root_qy", "root_qz"]
    miss = [n for n in root + jn if n not in names]
    if miss:
        raise SystemExit(f"数据集的 qpos_names 里缺：{miss[:6]}")
    order = np.array([names.index(n) for n in root + jn])
    name = os.path.basename(os.path.normpath(dataset)).replace("__", "_")
    if only:
        rel = [r for r in rel if any(k in r for k in only)]
    if only_list:
        want = {ln.strip() for ln in open(os.path.expanduser(only_list), encoding="utf-8") if ln.strip()}
        rel = [r for r in rel if r[:-4] in want]
    jobs = []
    os.makedirs(out, exist_ok=True)
    for r in rel:
        key = r[:-4].replace("/", "__"); dst = os.path.join(out, name, key + ".npz")
        if not os.path.exists(dst):
            jobs.append((os.path.join(mroot, r), dst, robot_ref, order, fps_in, f"{name}__{key}", floor_mode, warm_in))
    printer(f"{name}: {len(rel)} 段，已有 {len(rel) - len(jobs)} 段，这次解 {len(jobs)} 段，{workers} 个进程")
    rows = []
    it = map(_job, jobs) if workers <= 1 else ProcessPoolExecutor(workers).map(_job, jobs)
    with open(os.path.join(out, f"{name}_clean.jsonl"), "a", encoding="utf-8") as log:
        for k, r in enumerate(it, 1):
            rows.append(r); log.write(json.dumps(r, ensure_ascii=False) + "\n"); log.flush()
            if r["status"] == "ok":
                printer(f"[{k}/{len(jobs)}] ok  {r['name']}  {r['frames']} 帧 {r['seconds']} 秒  关节改动均方根 {r['joint_rms_deg']:.2f}°（最大 {r['joint_max_deg']:.1f}°）  根高度改动 {r['root_dz_mm']:+.1f} mm" + ("" if r["note"] == "ok" else f"  [{r['note']}]"))
            else:
                printer(f"[{k}/{len(jobs)}] {r['status']}  {r['name']}  {r.get('error', '')}")
    done = sorted(os.path.join(name, f) for f in os.listdir(os.path.join(out, name)) if f.endswith(".npz")) if os.path.isdir(os.path.join(out, name)) else []
    with open(os.path.join(out, f"{name}_stems.txt"), "w", encoding="utf-8") as f:
        f.write("".join(f"{name}__{os.path.basename(p)[:-4]}\n" for p in done))
    ok = [r for r in rows if r["status"] == "ok"]
    if ok:
        printer(f"完成 {len(ok)}/{len(rows)}；关节改动均方根的中位数 {np.median([r['joint_rms_deg'] for r in ok]):.2f}°；清单 {name}_stems.txt（{len(done)} 段）")
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset"); ap.add_argument("out"); ap.add_argument("--robot", default="assets/g1_lower")
    ap.add_argument("--workers", type=int, default=8); ap.add_argument("--only", nargs="*", default=None, help="只解名字里含这些片段的")
    ap.add_argument("--only-list", default=None, help="只解这个文件里列出的片段：每行一个 motions 下的相对路径，不带 .npz")
    ap.add_argument("--floor", choices=("keep", "estimate"), default="keep", help="keep：用数据集自己的地面；estimate：用 roto 的地面估计")
    ap.add_argument("--warm-input", action="store_true", help="从输入的姿势出发求解（输入已经修好、只差碰撞和地面约束时用；也快得多）")
    a = ap.parse_args(argv)
    clean_dataset(a.dataset, a.out, a.robot, a.workers, a.only, floor_mode=a.floor, only_list=a.only_list, warm_in=a.warm_input)


if __name__ == "__main__":
    main()
