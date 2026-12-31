"""生成“预测版”动作库：第 n 帧的内容 = 只看 (t_n − lead) 及以前的数据，对 t_n 时刻的预测。
帧数、帧率、文件相对路径都和原数据集相同，可以和原数据集逐帧配对：学生策略的参考读预测版，奖励读原数据集。

python -m qlead.make_library --ckpt runs/qlead/best.pt --data <原数据集> --out <新数据集> --lead 0.02
"""
import argparse

import numpy as np

from .dataset import AugConfig, add_noise
from .features import DT, HIST
from .motionlib import MotionLib, save_any4hdmi
from .runtime import LeadPredictor


def lead_motion(pred: LeadPredictor, lib: MotionLib, i, lead, rng=None, noise=None, chunk=4096):
    """返回第 i 条动作的预测版 (T, D)。noise：AugConfig（观测噪声），None 表示不加。"""
    T = lib.len[i]
    obs_lib = lib
    if noise is not None:
        m = add_noise(lib.motion(i)[None], rng, noise)[0]                    # 在原始帧上加一次噪声，各窗口共用
        obs_lib = MotionLib([m], lib.dt)
        mid = np.zeros(1, int)
    else:
        mid = np.array([i])
    out = np.zeros((T, lib.D))
    t = np.arange(T) * lib.dt
    for s in range(0, T, chunk):
        e = t[s:s + chunk] - lead                                             # 历史的终点时刻
        grid = e[:, None] - DT * np.arange(HIST - 1, -1, -1)[None]            # (n, HIST)，早于 0 的时刻取首帧
        hist = obs_lib.at(np.repeat(mid, len(e)), grid)
        out[s:s + chunk] = pred.predict_batch(hist, lead) if lead > 0 else hist[:, -1]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True); ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--lead", type=float, default=0.02, help="提前量（秒）")
    ap.add_argument("--noise_joint", type=float, default=0.005, help="观测噪声：关节角标准差（rad）；0 = 不加噪声")
    ap.add_argument("--noise_pos", type=float, default=0.0015); ap.add_argument("--noise_rot_deg", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--device", default="cpu")
    ap.add_argument("--max_motions", type=int, default=None)
    a = ap.parse_args()
    pred = LeadPredictor.load(a.ckpt, a.device)
    lib = MotionLib.from_any4hdmi(a.data, a.max_motions)
    rng = np.random.default_rng(a.seed)
    noise = None
    if a.noise_joint > 0:
        noise = AugConfig(joint_white=(a.noise_joint,) * 2, root_pos_white=(a.noise_pos,) * 2,
                          root_rot_white_deg=(a.noise_rot_deg,) * 2)
    motions = [lead_motion(pred, lib, i, a.lead, rng, noise) for i in range(len(lib.len))]
    name = f"{(lib.manifest or {}).get('dataset_name', 'dataset')}-lead{int(round(a.lead * 1000))}ms"
    save_any4hdmi(a.out, lib, motions, name, dict(kind="qlead", lead_s=a.lead, ckpt=a.ckpt, from_dataset=str(a.data),
                                                  noise_joint=a.noise_joint, seed=a.seed))
    err = np.mean([np.abs(m[:, 7:] - lib.motion(i)[:, 7:]).mean() for i, m in enumerate(motions)])
    print(f"wrote {len(motions)} motions to {a.out} ({name}); mean |joint diff| vs original {np.degrees(err):.2f} deg")


if __name__ == "__main__":
    main()
