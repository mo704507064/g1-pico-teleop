"""给只录了输入的数据离线求标签：逐帧送进 GMR，把 (输入, qpos) 存成训练用的配对数据。

python -m pico2g1.label --inputs rec/session01 --out pairs/session01 --tgt_robot unitree_g1 --human_height 1.6

离线求解不受实时限制，每帧都从上一帧（11 ms 前）的解出发，比在线 30 Hz 时收敛得更好。
数据中断超过 gap_s 的地方视为新的一段，段首帧重复求解 repeat_first 次，让解先收敛。
"""
import argparse
import glob
import os

import numpy as np


def label_inputs(gmr, t_ns, pos, quat, names, gap_s=0.25, repeat_first=10, retarget_kwargs=None):
    """t_ns (N,)，pos (N, 24, 3)，quat (N, 24, 4) → qpos (N, nq)。gmr 需要有 retarget() 和 configuration.data.qpos。"""
    kw = dict(offset_to_ground=False) if retarget_kwargs is None else retarget_kwargs
    out, prev = [], None
    for i in range(len(t_ns)):
        new_seg = prev is None or not (0 < (t_ns[i] - prev) * 1e-9 < gap_s)
        for _ in range(repeat_first if new_seg else 1):
            human = {n: [pos[i, k].astype(np.float64).copy(), quat[i, k].astype(np.float64).copy()] for k, n in enumerate(names)}
            gmr.retarget(human, **kw)
        out.append(np.asarray(gmr.configuration.data.qpos, np.float64).copy())
        prev = t_ns[i]
    return np.stack(out)


def label_dir(gmr, inputs, out, **kw):
    os.makedirs(out, exist_ok=True)
    files = sorted(glob.glob(os.path.join(inputs, "inputs_*.npz")))
    assert files, f"no inputs_*.npz under {inputs}"
    total = 0
    for f in files:
        d = np.load(f, allow_pickle=True)
        names = [str(n) for n in d["names"]]
        order = np.argsort(d["t_ns"], kind="stable")
        t, p, q = d["t_ns"][order], d["human_pos"][order], d["human_quat"][order]
        qpos = label_inputs(gmr, t, p, q, names, **kw)
        np.savez_compressed(os.path.join(out, os.path.basename(f).replace("inputs_", "pairs_")),
                            t_ns=t, human_pos=p, human_quat=q, qpos=qpos, names=np.array(names))
        total += len(t)
        dt = np.diff(t) * 1e-6
        print(f"{os.path.basename(f)}: {len(t)} frames, median gap {np.median(dt):.1f} ms, p99 {np.percentile(dt, 99):.1f} ms")
    return total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--tgt_robot", default="unitree_g1"); ap.add_argument("--human_height", type=float, default=1.6)
    ap.add_argument("--gap_s", type=float, default=0.25); ap.add_argument("--repeat_first", type=int, default=10)
    a = ap.parse_args()
    from general_motion_retargeting import GeneralMotionRetargeting as GMR          # 只在这里需要 GMR
    gmr = GMR(src_human="xrobot", tgt_robot=a.tgt_robot, actual_human_height=a.human_height, verbose=False)
    n = label_dir(gmr, a.inputs, a.out, gap_s=a.gap_s, repeat_first=a.repeat_first)
    print(f"wrote {n} labeled frames to {a.out}")


if __name__ == "__main__":
    main()
