"""PICO 脚部的毛病：踩着地的脚被身体拖着走。把动捕的人体点按同样的方式弄坏，正确答案是知道的，用来量 foot_hold.py 还原得对不对、网络在这种输入下差多少。

真实录制里量到的（2026-12-18 两次，走动和小跑，2027-01-01）：动捕的人踩地中段脚只滑身体速度的 0–2%，PICO 大半个踩地过程都往前滑 20–40%。
身体的位移来自头显，是准的；腿前后摆的幅度报小了。纯延时只影响刚落地那一下（100 ms 的延时：第一成 64%，往后 0–3%），不是这个样子。

做法：脚踩着的时候，把“这次踩地以来身体走了多远”乘一个比例加到踝和脚尖上；抬起来以后在摆动里还回去。膝盖按原来的骨长和弯的方向重新算。
试过直接让网络学着还原（训练时随机弄坏）：不如在网络前面按“踩着的脚不动”还原，见 docs/policy_training_plan.md。
"""
import numpy as np

from .rotonet import A, body_origin

LEAK_S = 2.0                                                                    # 一直站着不抬脚时，拖走的量按这个时间常数慢慢忘掉
FPS_MIN = 20


def contacts(t, P, ground_z=None):
    """(T, 2) 左右脚踩着地没有：踝、脚尖都低，而且几乎不动（只用在没弄坏的动捕上）"""
    dt = float(t[1] - t[0]); k = max(int(round(0.05 / dt)), 1); o = []
    for s in "lr":
        a, b = P[:, A[s + "_ankle"]].astype(float), P[:, A[s + "_toe"]].astype(float); v = lambda x: np.linalg.norm(x[np.minimum(np.arange(len(x)) + k, len(x) - 1), :2] - x[np.maximum(np.arange(len(x)) - k, 0), :2], axis=1) / (2 * k * dt)
        o.append((a[:, 2] < np.percentile(a[:, 2], 5) + 0.05) & (b[:, 2] < np.percentile(b[:, 2], 5) + 0.03) & (np.minimum(v(a), v(b)) < 0.25))
    c = np.stack(o, 1); n = max(int(round(0.06 / dt)), 1)                         # 短于 60 毫秒的断开、接触抹掉
    for s in (0, 1):
        for val in (False, True):
            e = np.flatnonzero(np.diff(np.r_[0, (c[:, s] == val).astype(int), 0]))
            for i, j in zip(e[::2], e[1::2]):
                if j - i < n and i > 0 and j < len(c):
                    c[i:j, s] = not val
    return c


def drag_tracks(t, P):
    """→ (T, 2 只脚, 2 种, xy) float16：脚被身体拖走的量（比例 = 1 时）。种 0：刚踩下时是准的，越拖越远；种 1：离地时是准的，刚踩下时落在后面。两种按比例混合就是中间的情况"""
    t = np.asarray(t, float); dt = float(t[1] - t[0]); C = contacts(t, P); v = np.gradient(body_origin(P)[:, :2].astype(float), dt, axis=0); T = len(t); E = np.zeros((T, 2, 2, 2)); keep = float(np.exp(-dt / LEAK_S)); ease = lambda u: u * u * (3 - 2 * u)
    for s in (0, 1):
        e = np.flatnonzero(np.diff(np.r_[0, C[:, s].astype(int), 0])); S = list(zip(e[::2], e[1::2])); end = []
        for a, b in S:
            d = np.zeros((b - a, 2))
            for i in range(1, b - a):
                d[i] = d[i - 1] * keep + v[a + i] * dt
            E[a:b, s, 0] = d; E[a:b, s, 1] = d - d[-1]; end.append(d[-1])
        for k, (a, b) in enumerate(S):
            c = S[k + 1][0] if k + 1 < len(S) else min(b + int(0.4 / dt), T)
            if c > b:
                u = ease(np.arange(1, c - b + 1) / (c - b + 1))[:, None]; E[b:c, s, 0] = end[k] * (1 - u)
                if k + 1 < len(S):
                    E[b:c, s, 1] = -end[k + 1] * u
    return np.clip(E, -3, 3).astype(np.float16)


def bend(hip, knee, ankle, new):
    """踝挪到 new，膝盖按原来的大腿、小腿长重新算，弯的方向跟原来一样。伸不到就把踝拉回够得着的地方。→ (膝, 踝)"""
    l1, l2 = np.linalg.norm(knee - hip, axis=-1, keepdims=True), np.linalg.norm(ankle - knee, axis=-1, keepdims=True); d = new - hip; n = np.maximum(np.linalg.norm(d, axis=-1, keepdims=True), 1e-6); m = np.clip(n, np.abs(l1 - l2) + 1e-3, (l1 + l2) * 0.9995); u = d / n; new = hip + u * m
    x = (l1**2 - l2**2 + m**2) / (2 * m); h = np.sqrt(np.maximum(l1**2 - x**2, 0)); d0 = ankle - hip; u0 = d0 / np.maximum(np.linalg.norm(d0, axis=-1, keepdims=True), 1e-6); w = (knee - hip) - ((knee - hip) * u0).sum(-1, keepdims=True) * u0; w = w - (w * u).sum(-1, keepdims=True) * u; r = np.linalg.norm(w, axis=-1, keepdims=True)
    return hip + u * x + np.where(r > 1e-6, w / np.maximum(r, 1e-9), 0) * h, new


def spoil(P, E, ratio, late):
    """P (B, K, 17, 3) 人体点，E (B, K, 2, 2, 2) 同时刻的 drag_tracks，ratio (B, 2) 每只脚拖走几成，late (B,) 0 = 种 0，1 = 种 1 → 弄坏的 P"""
    P = np.array(P, np.float64); w = np.asarray(late, float)[:, None, None]
    for s, n in enumerate("lr"):
        e = np.zeros(P.shape[:2] + (3,)); e[..., :2] = ((1 - w) * E[:, :, s, 0] + w * E[:, :, s, 1]) * np.asarray(ratio, float)[:, s, None, None]; a = P[:, :, A[n + "_ankle"]].copy(); k, new = bend(P[:, :, A[n + "_hip"]], P[:, :, A[n + "_knee"]], a, a + e); P[:, :, A[n + "_knee"]] = k; P[:, :, A[n + "_ankle"]] = new; P[:, :, A[n + "_toe"]] += new - a
    return P


def worn(pairs, ratio, hold=True, late=0.5):
    """评估用：配对的人体点换成“踩着的脚被拖走 ratio 成”（ratio=0 不拖），hold 再过 foot_hold（真机就是这样）；标签不动。反推的人体点原样"""
    from .foot_hold import hold_all
    o = []
    for p in pairs:
        if not p.get("pseudo"):
            P = np.asarray(p["P"], np.float64); E = drag_tracks(p["t_h"], P).astype(np.float64); X = spoil(P[None], E[None], np.array([[ratio, ratio]]), np.array([late]))[0] if ratio else P; p = dict(p, P=(hold_all(p["t_h"], X, p["ground_z"]) if hold else X).astype(np.asarray(p["P"]).dtype))
        o.append(p)
    return o
