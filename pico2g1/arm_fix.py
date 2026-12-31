"""修 roto 标签里“手臂停在错误的解上”的时刻（肩外展顶在 129° 附近，上臂和真人差几十度）。

G1 的肩关节对同一个上臂方向有两组解：(俯仰, 外展, 自转) 和 (俯仰±180°, 180°−外展, 自转±180°)。手举高、绕身时 roto 有时停在外展 >90° 的那组，再往上就顶住限位。
做法：1 用没坏的帧学出“人的手臂方向 → roto 会给的手臂方向”（ArmMap，都在机器人躯干坐标系里），保持 roto 的习惯；2 外展 >90° 而且和它差得多的时刻算坏；
3 坏的时刻目标换成学出来的方向，好的时刻目标就是标签自己；整段一起在几组解里选一条最连贯的，再平滑；4 手腕重新解，手掌的朝向保持标签的。
没有坏时刻的手臂原样不动。根、腿、腰不动。
"""
import numpy as np

import pico2g1.rotonet as RN

SIDE = ("l", "r"); MIR = np.array([1.0, -1.0, 1.0]); SGN = np.array([1.0, -1.0, -1.0, 1.0])     # 右臂镜像成左臂来算
unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)
angle = lambda a, b: np.degrees(np.arccos(np.clip((unit(a) * unit(b)).sum(-1), -1, 1)))


def rot(axis, a):
    c, s, o, i = np.cos(a), np.sin(a), np.zeros_like(a), np.ones_like(a)
    M = {"x": (i, o, o, o, c, -s, o, s, c), "y": (c, o, s, o, i, o, -s, o, c), "z": (c, -s, o, s, c, o, o, o, i)}[axis]
    return np.stack(M, -1).reshape(a.shape + (3, 3))


def quat_mat(q):
    w, x, y, z = np.moveaxis(np.asarray(q, float), -1, 0)
    return np.stack((1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y), 2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x), 2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)), -1).reshape(np.shape(w) + (3, 3))


class ArmModel:
    """G1 左臂四个关节的正运动学（躯干坐标系），批量；尺寸从模型文件读，右臂按镜像。"""

    def __init__(self, m):
        import mujoco
        bid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n); jid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)
        self.m = m; k = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow"); w = ("wrist_roll", "wrist_pitch", "wrist_yaw")
        for n, a in zip(k, "yxzy"):
            if abs(m.jnt_axis[jid(f"left_{n}_joint")]["xyz".index(a)] - 1) > 1e-6:
                raise ValueError(f"left_{n}_joint 的转轴和预期不同")
        self.T1, self.T2 = quat_mat(m.body_quat[bid("left_shoulder_pitch_link")]), quat_mat(m.body_quat[bid("left_shoulder_roll_link")])
        self.a, self.b = m.body_pos[bid("left_shoulder_yaw_link")].copy(), m.body_pos[bid("left_elbow_link")].copy(); self.c = sum(m.body_pos[bid(f"left_{n}_link")] for n in w)
        self.lim = np.array([m.jnt_range[jid(f"left_{n}_joint")] for n in k]); self.js = [np.array([m.jnt_qposadr[jid(f"{s}_{n}_joint")] for n in k]) for s in ("left", "right")]
        self.wr = [np.array([m.jnt_qposadr[jid(f"{s}_{n}_joint")] for n in w]) for s in ("left", "right")]; self.wlim = [np.array([m.jnt_range[jid(f"{s}_{n}_joint")] for n in w]) for s in ("left", "right")]
        self.waist = [m.jnt_qposadr[jid(f"waist_{n}_joint")] for n in ("yaw", "roll", "pitch")]

    def frames(self, q):
        """q (..., 4) 左臂 → 上臂单位向量、前臂单位向量、前臂连杆的朝向"""
        R = self.T1 @ rot("y", q[..., 0]) @ self.T2 @ rot("x", q[..., 1]); Z = R @ rot("z", q[..., 2]); E = Z @ rot("y", q[..., 3])
        return unit(R @ self.a + Z @ self.b), unit(E @ self.c), E

    def torso(self, qpos):
        """躯干的世界朝向 (T, 3, 3)"""
        import mujoco
        d = mujoco.MjData(self.m); b = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "torso_link"); R = np.zeros((len(qpos), 3, 3))
        for i, x in enumerate(qpos):
            d.qpos[:] = x; mujoco.mj_kinematics(self.m, d); R[i] = d.xmat[b].reshape(3, 3)
        return R

    def human(self, H, R, s):
        """人的手臂在机器人躯干系里的样子 (T, 12)：上臂、前臂方向，肩线、躯干线方向；右臂镜像"""
        k, o = SIDE[s], SIDE[1 - s]; A = RN.A; f = lambda v: np.einsum("tji,tj->ti", R, unit(v)) * (MIR if s else 1.0)
        return np.concatenate((f(H[:, A[k + "_elb"]] - H[:, A[k + "_sho"]]), f(H[:, A[k + "_wri"]] - H[:, A[k + "_elb"]]), f(H[:, A[k + "_sho"]] - H[:, A[o + "_sho"]]), f(H[:, A["neck"]] - H[:, A["pelvis"]])), 1)


class ArmMap:
    """人的手臂 → roto 习惯的手臂方向：真人方向 + 二次多项式岭回归出来的偏差（没见过的姿势就接近真人方向），只用好的帧。"""
    I, J = np.triu_indices(12)

    def __init__(self, W=None):
        self.n = 1 + 12 + len(self.I); self.W = W; self.XX = np.zeros((self.n, self.n)); self.XY = np.zeros((self.n, 6)); self.count = 0

    def feat(self, X):
        return np.concatenate((np.ones((len(X), 1)), X, X[:, self.I] * X[:, self.J]), 1)

    def add(self, X, U, F):
        Z = self.feat(X); self.XX += Z.T @ Z; self.XY += Z.T @ (np.concatenate((U, F), 1) - X[:, :6]); self.count += len(X)

    def solve(self, ridge=2e-4):
        self.W = np.linalg.solve(self.XX + ridge * max(self.count, 1) * np.eye(self.n), self.XY); return self

    def __call__(self, X):
        o = X[:, :6] + self.feat(X) @ self.W; return unit(o[:, :3]), unit(o[:, 3:])


def _lm(am, q, U, F, it=25):
    """每帧各自求解：让上臂、前臂方向等于 U、F；q (N, 4) 起点 → 解，残差角（度）"""
    lo, hi = am.lim[:, 0], am.lim[:, 1]; q = np.clip(q, lo, hi).copy(); lam = np.full(len(q), 1e-2); h = 1e-5
    f = lambda x, u, v: np.concatenate([a - b for a, b in zip(am.frames(x)[:2], (u, v))], -1)
    r = f(q, U, F); c = (r ** 2).sum(-1)
    for _ in range(it):
        J = np.stack([(f(q + h * np.eye(4)[k], U, F) - r) / h for k in range(4)], -1); g = np.einsum("nij,ni->nj", J, r); H = np.einsum("nij,nik->njk", J, J) + lam[:, None, None] * np.eye(4)
        n = np.clip(q - np.clip(np.linalg.solve(H, g[..., None])[..., 0], -.6, .6), lo, hi); rn = f(n, U, F); cn = (rn ** 2).sum(-1); ok = cn < c
        q[ok], r[ok], c[ok] = n[ok], rn[ok], cn[ok]; lam = np.where(ok, np.maximum(lam * .3, 1e-7), np.minimum(lam * 4, 1e3))
        if (c < 1e-10).all():
            break
    a = am.frames(q); return q, np.maximum(angle(a[0], U), angle(a[1], F))


def _smooth(am, q, U, F, prior, wp, dt, it=30, wv=0.004, wa=0.0012, wd=1.0):
    """整段一起求：方向误差 + 对原标签的牵引（wp，每帧）+ 速度、加速度小，关节在限位内 3° 以上。高斯牛顿，带状矩阵。"""
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import spsolve
    T = len(q); m = np.radians(3.0); lo, hi = am.lim[:, 0] + m, am.lim[:, 1] - m; h = 1e-5; I = np.arange(T * 4).reshape(T, 4); v, a = wv / dt, wa / dt ** 2
    def res(x):
        u, f, _ = am.frames(x); return np.concatenate((wd * (u - U), wd * (f - F)), -1)
    def lin(x):
        return v * np.diff(x, axis=0), a * np.diff(x, 2, axis=0), wp[:, None] * (x - prior), 3.0 * np.minimum(x - lo, 0) + 3.0 * np.maximum(x - hi, 0)
    cost = lambda x: (res(x) ** 2).sum() + sum((k ** 2).sum() for k in lin(x)); c = cost(q); lam = 1e-3
    for _ in range(it):
        r = res(q); J = np.stack([(res(q + h * np.eye(4)[k]) - r) / h for k in range(4)], -1); g = np.einsum("tij,ti->tj", J, r); B = np.einsum("tij,tik->tjk", J, J); d1, d2, pr, lm_ = lin(q)
        g = g + wp[:, None] * pr + 3.0 * lm_; g[1:] += v * d1; g[:-1] -= v * d1; g[2:] += a * d2; g[1:-1] -= 2 * a * d2; g[:-2] += a * d2
        dg = np.repeat((wp ** 2)[:, None], 4, 1) + 9.0 * (lm_ != 0); o1, o2 = np.zeros(T - 1), np.zeros(T - 2)
        e = np.zeros(T); e[1:] += v * v; e[:-1] += v * v; o1 -= v * v; e[2:] += a * a; e[1:-1] += 4 * a * a; e[:-2] += a * a; o1[1:] -= 2 * a * a; o1[:-1] -= 2 * a * a; o2 += a * a; dg = dg + e[:, None]
        rows = [np.repeat(I, 4, 1).ravel(), I.ravel()]; cols = [np.tile(I, (1, 4)).ravel(), I.ravel()]; vals = [B.ravel(), dg.ravel()]
        for k, o in ((1, o1), (2, o2)):
            w = np.repeat(o, 4); x, y = I[k:].ravel(), I[:-k].ravel(); rows += [x, y]; cols += [y, x]; vals += [w, w]
        rows, cols, vals = map(np.concatenate, (rows, cols, vals)); done = False
        for _ in range(8):
            H = coo_matrix((np.concatenate((vals, np.full(T * 4, lam))), (np.concatenate((rows, I.ravel())), np.concatenate((cols, I.ravel())))), shape=(T * 4, T * 4)).tocsc()
            s = spsolve(H, g.ravel()).reshape(T, 4); s *= min(1.0, .5 / max(np.abs(s).max(), 1e-9)); n = np.clip(q - s, am.lim[:, 0] + 1e-3, am.lim[:, 1] - 1e-3); cn = cost(n)
            if cn < c:
                done = c - cn < 1e-7 * c; q, c, lam = n, cn, max(lam * .3, 1e-8); break
            lam *= 6
        else:
            break
        if done:
            break
    return q


def bad_frames(am, amap, q4, X, dt, roll_deg=90.0, dev_deg=20.0, pin_dev=6.0, min_s=0.06):
    """快顶到限位的（外展 >120°）差一点就算坏：方向虽然接近，但停在错的那组解上，和镜像、同类动作的标签不一致。
    q4 (T, 4) 标签的（左）臂、X 人的手臂 → 坏的时刻 (T,) bool，和习惯方向差的角度"""
    u, f, _ = am.frames(q4); U, F = amap(X); dev = np.maximum(angle(u, U), angle(f, F)); r = np.degrees(q4[:, 1]); core = ((r > roll_deg) & (dev > dev_deg)) | ((r > 120) & (dev > pin_dev))
    if core.sum() * dt < min_s:
        return np.zeros(len(q4), bool), dev
    grow = (np.degrees(q4[:, 1]) > roll_deg - 15) & (dev > 0.5 * dev_deg); o = core.copy()                  # 坏的一段向两边长到差别不大为止
    for r in (range(1, len(o)), range(len(o) - 2, -1, -1)):
        for i in r:
            j = i - 1 if r.step > 0 else i + 1; o[i] |= o[j] and grow[i]
    return o, dev


def fix_arm(am, amap, q4, X, dt, bad):
    """→ 新的 (T, 4)。"""
    from scipy.ndimage import uniform_filter1d
    T = len(q4); u0, f0, E0 = am.frames(q4); Um, Fm = amap(X); n = max(3, int(round(0.16 / dt)) | 1); w = uniform_filter1d(np.minimum(1.0, uniform_filter1d(bad.astype(float), n, mode="nearest") * 2), n, mode="nearest"); w = np.maximum(w, bad)[:, None]
    U, F = unit((1 - w) * u0 + w * Um), unit((1 - w) * f0 + w * Fm); flip = q4.copy(); flip[:, 0] -= np.pi * np.where(flip[:, 0] > 0, 1, -1); flip[:, 1] = np.pi - flip[:, 1]; flip[:, 2] -= np.pi * np.where(flip[:, 2] > 0, 1, -1)
    st = [q4, flip] + [np.tile(x, (T, 1)) for x in ([0, .4, 0, .8], [-1.5, .4, 0, .8], [-2.6, .4, 0, .8], [1., .4, 0, .8], [-1.5, 1.2, 1.5, .8], [-1.5, 1.2, -1.5, .8])]
    Q, E = zip(*[_lm(am, np.array(s, float), U, F) for s in st]); Q, E = np.stack(Q, 1), np.stack(E, 1); near = np.minimum(Q - am.lim[:, 0], am.lim[:, 1] - Q).min(-1); keep = (~bad) & (w[:, 0] < 1e-6)
    node = (E / 8.0) ** 2 + 2.0 * np.clip(1 - near / np.radians(10), 0, 1) + 0.3 * np.clip(np.degrees(Q[..., 1]) - 90, 0, None) / 20; node[keep, 0] = 0.0; Q[keep, 0] = q4[keep]
    C = node[0].copy(); back = np.zeros((T, Q.shape[1]), int)                                              # 动态规划：每帧在几组解里选一个，前后变化的总角度尽量小
    for t in range(1, T):
        d = np.degrees(np.abs(Q[t][:, None] - Q[t - 1][None]).sum(-1)) * 0.03 + C[None]; back[t] = d.argmin(1); C = d.min(1) + node[t]
    k = np.zeros(T, int); k[-1] = C.argmin()
    for t in range(T - 1, 0, -1):
        k[t - 1] = back[t][k[t]]
    q = Q[np.arange(T), k]; same = keep & (np.abs(q - q4).max(1) < np.radians(2)); wp = uniform_filter1d(same.astype(float), n, mode="nearest"); wp = np.where(same & (wp > .999), 1.0, 0.0)
    out = _smooth(am, q, U, F, q4, wp, dt); s = uniform_filter1d(wp, n, mode="nearest")[:, None]; out = np.where((wp[:, None] > 0) & (s > .999), q4, out)
    return out


def accept(am, amap, q4, n4, X, dt, bad):
    """修完要贴上目标、手臂没有变得更猛才用。（不能要求“更接近真人”：手举高时人会耸肩，roto 正常的标签本来就和真人差约 20°。）返回 "" 或不用的原因。"""
    a, b = am.frames(q4), am.frames(n4); U, F = amap(X); top = lambda q: float(np.degrees(np.abs(np.diff(q, axis=0))).max() / dt)
    if np.percentile(angle(b[0], U)[bad], 90) > 12 or np.median(angle(b[0], U)[bad]) > 5:
        return "没贴上目标"
    return "太快" if top(n4) > max(1.5 * top(q4), 700.0) else ""


def fix_clip(am, amap, qpos, H, dt, rejected=None, **kw):
    """qpos (T, 36) 标签、H (T, 17, 3) 同一时刻的人体点 → (新的 qpos，{左右: 坏的时刻})。没有坏时刻、或修完不更好时那条手臂保持原样（原因记进 rejected）。"""
    qpos = np.asarray(qpos, float); R = None; out = qpos; rep = {}
    if not any((np.degrees(qpos[:, am.js[s][1]] * (-1 if s else 1)) > 90).any() for s in (0, 1)):
        return qpos, rep
    R = am.torso(qpos)
    for s in (0, 1):
        q4 = qpos[:, am.js[s]] * (SGN if s else 1.0); X = am.human(H, R, s); bad, _ = bad_frames(am, amap, q4, X, dt, **kw)
        if not bad.any():
            continue
        n4 = fix_arm(am, amap, q4, X, dt, bad); why = accept(am, amap, q4, n4, X, dt, bad)
        if why:
            if rejected is not None:
                rejected[SIDE[s]] = why
            continue
        out = out.copy() if out is qpos else out; ch = np.abs(n4 - q4).max(1) > 1e-9; rep[SIDE[s]] = bad
        w0 = qpos[:, am.wr[s]] * (np.array([-1.0, 1.0, -1.0]) if s else 1.0); hand = am.frames(q4)[2] @ rot("x", w0[:, 0]) @ rot("y", w0[:, 1]) @ rot("z", w0[:, 2])
        out[:, am.js[s]] = np.where(ch[:, None], n4 * (SGN if s else 1.0), qpos[:, am.js[s]]); out[:, am.wr[s]] = np.where(ch[:, None], _wrist(am, am.frames(n4)[2], hand, w0, s, dt) * (np.array([-1.0, 1.0, -1.0]) if s else 1.0), qpos[:, am.wr[s]])
    return out, rep


def _wrist(am, E, hand, w0, s, dt):
    """手掌朝向保持标签的：绕 x、y、z 三个手腕关节解出来，超出范围就贴着范围走，再轻微平滑。"""
    from scipy.ndimage import gaussian_filter1d
    lim = am.wlim[0]; M = np.einsum("tji,tjk->tik", E, hand); p = np.arcsin(np.clip(M[:, 0, 2], -1, 1)); a = np.stack((np.arctan2(-M[:, 1, 2], M[:, 2, 2]), p, np.arctan2(-M[:, 0, 1], M[:, 0, 0])), 1)
    b = np.stack((a[:, 0] + np.pi, np.pi - a[:, 1], a[:, 2] + np.pi), 1); wrap = lambda x: (x + np.pi) % (2 * np.pi) - np.pi; a, b = wrap(a), wrap(b); over = lambda x: (np.maximum(lim[:, 0] - x, 0) + np.maximum(x - lim[:, 1], 0)).sum(1)
    w = np.where((over(b) < over(a) - 0.02)[:, None], b, a); w = np.clip(w, lim[:, 0], lim[:, 1])
    return np.clip(gaussian_filter1d(w, 0.03 / dt, axis=0, mode="nearest"), lim[:, 0], lim[:, 1])
