"""PICO 映射出来的腿好不好：脚抬不抬得起来、落地稳不稳、腿抖不抖。把录制按真机程序走一遍，逐步量。只算，不接机器人。

    python -m g1_live.check_legs --rec 录制1.npz 录制2.npz --models v7=目录 v8=目录          录制开头要站直不动几秒

抬脚    人的脚离地超过 2 厘米算一步（按腿长比换算成机器人的尺寸）：机器人抬到人的几成，中位数和最差的一成
落地    脚又低又慢的第一刻算踩下：0.3 秒里弹起多少、踩下时脚多斜、踩着还滑多快；摆动中途离地不到 5 毫米还快速划过，算蹭地
腿抖    12 个腿关节里快过 6 赫兹的部分（均方根）。走、跑本身也有一点：训练用的动作同样的量法是 0.05–0.13°
"""
import argparse
import os

import mujoco
import numpy as np
from scipy.signal import butter, find_peaks, sosfiltfilt

from pico2g1 import rotonet as RN

from .check_feet import ASSETS, SOLE, replay

A = RN.A; ANK, TOE = [A["l_ankle"], A["r_ankle"]], [A["l_toe"], A["r_toe"]]; LEG = 0.60                                                # G1 的腿长（髋到踝，米）
PARTS = {0: "站着", 3: "下蹲", 4: "高抬腿、踢腿", 5: "原地跳", 6: "走动", 7: "快走、小跑", 8: "站着"}                              # tools/record_pico.py 的分段


def soles(Q):
    """→ 两只脚底最低点的高度 (T, 2)（相对整段的地面）、脚底中心 (T, 2, 3)、脚底多斜 (T, 2) 度"""
    m = mujoco.MjModel.from_xml_path(os.path.join(ASSETS, "g1_train_collision.xml")); d = mujoco.MjData(m); B = [m.body(s + "_ankle_roll_link").id for s in ("left", "right")]; n = len(Q); H, X, T = np.zeros((n, 2)), np.zeros((n, 2, 3)), np.zeros((n, 2))
    for i, q in enumerate(Q):
        d.qpos[:] = q; mujoco.mj_kinematics(m, d)
        for s, b in enumerate(B):
            R = d.xmat[b].reshape(3, 3); p = SOLE @ R.T + d.xpos[b]; H[i, s] = p[:, 2].min(); X[i, s] = p.mean(0); T[i, s] = np.degrees(np.arccos(np.clip(R[2, 2], -1, 1)))
    return H - np.percentile(H.min(1), 5), X, T


def quick(x, hz=6.0):
    """快过 hz 的部分"""
    return x - sosfiltfilt(butter(4, hz, "low", fs=50, output="sos"), x, axis=0)


def swings(h, up=0.02, top=0.03):
    """离地超过 up、最高超过 top 的每一次：(离地, 最高, 落回) 的帧号"""
    e = np.flatnonzero(np.diff(np.r_[0, h > up, 0])); return [(a, a + int(h[a:b].argmax()), b) for a, b in zip(e[::2], e[1::2]) if h[a:b].max() > top and a > 0 and b < len(h) - 8]


def lifts(h, H):
    """人每抬一次脚 (最高，按机器人的尺寸) 对机器人同一时刻抬的最高"""
    r = [(h[p, s], H[max(a - 5, 0):b + 6, s].max()) for s in (0, 1) for a, p, b in swings(h[:, s])]; return np.array(r).reshape(-1, 2)


def landings(H, X, T, Q):
    """每次踩下：(弹起 mm, 踩下时多斜 度, 踩着滑多快 cm/s)；以及蹭地的步子占几成"""
    r, rub = [], []; body = np.convolve(np.linalg.norm(np.gradient(Q[:, :2], axis=0), axis=1) * 50, np.ones(15) / 15, "same")
    for s in (0, 1):
        v = np.linalg.norm(np.gradient(X[:, s, :2], axis=0), axis=1) * 50; W = swings(H[:, s])
        for n, (a, p, _) in enumerate(W):
            nxt = W[n + 1][0] if n + 1 < len(W) else len(H) - 2; j = np.flatnonzero((H[p:nxt, s] < 0.01) & (v[p:nxt] < 0.3 + 0.3 * body[p:nxt]))
            if len(j):
                i = p + j[0]; e = min(i + 15, nxt - 1); rub.append(((H[a:i, s] < 0.005) & (v[a:i] > 0.8)).sum() >= 2)
                if e - i >= 5:
                    r.append((1000 * max(find_peaks(H[i:e, s], prominence=0.0005)[1]["prominences"], default=0.0), T[i, s], 100 * np.median(v[i + 3:e])))
    return np.array(r).reshape(-1, 3), float(np.mean(rub)) if rub else float("nan")


def marks(Q, P=None, low=None, toe=None, ratio=None):
    """一段参考动作（和对应的人体点）→ 各项数"""
    H, X, T = soles(Q); L, rub = landings(H, X, T, Q); o = dict(shake=float(np.degrees(np.sqrt((quick(Q[:, 7:19]) ** 2).mean()))), steps=0, lands=len(L)); nan = float("nan")
    if P is not None:
        r = lifts(ratio * np.minimum(P[:, ANK, 2] - low, P[:, TOE, 2] - toe), H); k = r[:, 1] / r[:, 0] if len(r) else np.array([nan]); o.update(steps=len(r), human=float(np.median(r[:, 0])) if len(r) else nan, robot=float(np.median(r[:, 1])) if len(r) else nan, share=float(np.median(k)), worst=float(np.percentile(k, 10)))
    o.update(bounce=float(L[:, 0].mean()) if len(L) else nan, tilt=float(np.median(L[:, 1])) if len(L) else nan, slip=float(np.median(L[:, 2])) if len(L) else nan, rub=rub); return o


def line(n, o):
    x = f"  {n:<8}腿抖 {o['shake']:.2f}°"
    if o["steps"] >= 3:
        x += f"｜抬脚 人 {100 * o['human']:.1f} → 机器人 {100 * o['robot']:.1f} 厘米，{100 * o['share']:.0f}%（最差一成 {100 * o['worst']:.0f}%，{o['steps']} 步）"
    if o["lands"] >= 3:
        x += f"｜落地 弹起 {o['bounce']:.1f} 毫米，斜 {o['tilt']:.0f}°，滑 {o['slip']:.0f} 厘米/秒，蹭地 {100 * o['rub']:.0f}%（{o['lands']} 次）"
    return x


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("--rec", nargs="+", required=True); ap.add_argument("--models", nargs="+", required=True, help="名字=目录（里面有 retarget.onnx 等）"); ap.add_argument("--start", type=float, default=6.0); ap.add_argument("--no-hold", action="store_true"); a = ap.parse_args()
    for f in a.rec:
        d = np.load(f, allow_pickle=False)
        for m in a.models:
            n, _, p = m.rpartition("="); Q, _, _, P, G = replay(d, p, not a.no_hold, a.start, points=True); i = slice(0, 100); low, toe = np.median(P[i][:, ANK, 2]), np.median(P[i][:, TOE, 2]); r = LEG / np.median(RN.leg_length(P[i])); print(f"{os.path.basename(f)}  {n or p}")
            for g in (PARTS if "phase" in d else [0]):
                k = np.flatnonzero(G == g)
                if len(k) > 60:
                    print(line(PARTS[g] if "phase" in d else "整段", marks(Q[k], P[k], low, toe, r)), flush=True)
