"""评估：按时间顺序逐个样本推理（和部署一样），输入加噪声，与 GMR 的结果比较。
python -m pico2g1.evaluate --ckpt runs/p2g/best.pt --data pairs/val --mjcf g1_29dof.xml"""
import argparse
import time

import numpy as np
from scipy.spatial.transform import Rotation

from .dataset import AugConfig, PairData
from .robot_fk import load_kinematic_model
from .runtime import Pico2G1Runner


def body_pos(model, qpos):
    import mujoco
    d = mujoco.MjData(model)
    out = np.zeros((len(qpos), model.nbody - 1, 3))
    for i, q in enumerate(qpos):
        d.qpos[:] = q
        mujoco.mj_kinematics(model, d)
        out[i] = d.xpos[1:]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True); ap.add_argument("--data", required=True)
    ap.add_argument("--mjcf", default=None); ap.add_argument("--noise_mm", type=float, default=2.0)
    ap.add_argument("--noise_deg", type=float, default=0.5); ap.add_argument("--max_frames", type=int, default=4000)
    ap.add_argument("--stride", type=int, default=1, help="隔几个样本取一帧，模拟较低的调用频率")
    a = ap.parse_args()
    run = Pico2G1Runner.load(a.ckpt)
    D = PairData(a.data, run.K, AugConfig(), s=run.s)
    rng = np.random.default_rng(0)
    model = load_kinematic_model(a.mjcf) if a.mjcf else None
    P, G, ms = [], [], []
    seg_id = []
    for k, (s0, s1) in enumerate(zip(D.starts, D.ends)):
        run.reset()
        for i in range(s0, min(s1, s0 + a.max_frames), a.stride):
            pos = D.pos[i] + rng.normal(0, a.noise_mm / 1000, D.pos[i].shape)
            dq = Rotation.from_rotvec(rng.normal(0, np.radians(a.noise_deg), (24, 3)))
            quat = (dq * Rotation.from_quat(D.quat[i][:, [1, 2, 3, 0]])).as_quat()[:, [3, 0, 1, 2]]
            run.push(D.t[i], pos, quat)
            t0 = time.perf_counter(); q = run.infer(); ms.append(1000 * (time.perf_counter() - t0))
            if q is not None:
                P.append(q); G.append(D.qpos[i]); seg_id.append(k)
    P, G, seg_id = np.array(P), np.array(G), np.array(seg_id)
    je = np.degrees(np.abs(P[:, 7:] - G[:, 7:]))
    same = seg_id[2:] == seg_id[:-2]
    d2 = lambda x: np.abs(x[2:] - 2 * x[1:-1] + x[:-2])[same].mean()
    dR = Rotation.from_quat(P[:, [4, 5, 6, 3]]).inv() * Rotation.from_quat(G[:, [4, 5, 6, 3]])
    print(f"frames {len(P)}  (input noise {a.noise_mm} mm / {a.noise_deg} deg)")
    print(f"joint error: mean {je.mean():.2f} deg, p95 {np.percentile(je, 95):.2f} deg, worst joint mean {je.mean(0).max():.2f} deg")
    print(f"root: position {1000 * np.linalg.norm(P[:, :3] - G[:, :3], axis=1).mean():.1f} mm, orientation {np.degrees(dR.magnitude()).mean():.2f} deg")
    print(f"joint jitter ratio (pred / GMR second difference): {d2(P[:, 7:]) / d2(G[:, 7:]):.2f}")
    if model is not None:
        bp, bg = body_pos(model, P), body_pos(model, G)
        e = 1000 * np.linalg.norm(bp - bg, axis=-1)
        import mujoco
        names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) for b in range(1, model.nbody)]
        ext = [i for i, n in enumerate(names) if any(k in n for k in ("wrist_yaw", "ankle_roll"))]
        print(f"link position error: mean {e.mean():.1f} mm, p95 {np.percentile(e, 95):.1f} mm; wrists/ankles {e[:, ext].mean():.1f} mm")
    print(f"inference: mean {np.mean(ms):.2f} ms, p99 {np.percentile(ms, 99):.2f} ms (CPU, incl. feature building)")


if __name__ == "__main__":
    main()
