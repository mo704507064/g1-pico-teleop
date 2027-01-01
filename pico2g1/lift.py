"""把摆动脚丢掉的高度补回标签里：机器人脚底离地的高度 = 真人的脚离地的高度 × 腿长比。只改训练用的标签，真机程序不变，不加延时。

原因（2027-01-02 量的）：roto 的结果里，走路时脚底比按腿长比换算的真人低 0.5–1.3 厘米，差不多是固定量，步子越矮丢得越多（只剩七八成）；抬到 20 厘米以上就几乎不差。
机器人的脚是硬的一整块，脚尖伸在真人脚掌关节的前面，摆动时脚尖朝下，最低点就比人低。网络照着标签学，走动和小跑自然抬不够。

做法：站立、走、跑时，脚在空中的每一刻算出差多少，抹匀以后把脚竖直抬这么多；脚的水平位置、朝向、骨盆、上身都不动，只重算这条腿的六个关节。踩着地的脚不动，高抬腿、躺着、爬着也不动。
"""
import numpy as np

from .rotonet import A, FLAT_FOOT_DOWN, interp_points

LEG = 0.60                                                                      # G1 髋到踝（米），和 g1_live/check_legs.py 一样
SOLE = np.array([[x, y, -0.035] for x in (-0.05, 0.12) for y in (-0.03, 0.03)])  # 脚底四角（踝横滚连杆坐标）
SMOOTH = 0.06                                                                  # 补的量抹匀的宽度（秒）
AIR, HIGH, MOST = (0.004, 0.015), (0.14, 0.22), 0.03                            # 人的脚（换算后）离地多少开始补、补满；高到多少开始不补、完全不补；最多补多少
ANK, TOE = [A["l_ankle"], A["r_ankle"]], [A["l_toe"], A["r_toe"]]
_M = {}


def _model(path):
    import mujoco
    if path not in _M:
        m = mujoco.MjModel.from_xml_path(path); F = [m.body(s + "_ankle_roll_link").id for s in ("left", "right")]; J = []
        for b in F:
            d = []
            while len(d) < 6:
                d.append(int(m.body_jntadr[b])); b = int(m.body_parentid[b])
            J.append(d[::-1])
        _M[path] = (m, mujoco.MjData(m), F, J)
    return _M[path]


def clearance(P, low, toe):
    """真人两只脚离地的高度 (T, 2)：踝、脚掌里离平放时更近的那个"""
    return np.minimum(P[:, ANK, 2] - low, P[:, TOE, 2] - toe)


def lift(t_r, qpos, t_h, P, ground_z, leg, path, share=1.0):
    """一段配对的标签 → 补过脚高的标签 (T, 36)；share：补到真人的几成"""
    import mujoco
    m, d, F, J = _model(path); q = np.array(qpos, np.float64); H = np.zeros((len(q), 2)); up = np.zeros(len(q)); ramp = lambda x, lim: np.clip((x - lim[0]) / (lim[1] - lim[0]), 0, 1); P = np.asarray(P); foot = float(np.median(np.linalg.norm(P[:, TOE] - P[:, ANK], axis=-1)))
    for i, x in enumerate(q):
        d.qpos[:] = x; mujoco.mj_kinematics(m, d); H[i] = [(SOLE @ d.xmat[b].reshape(3, 3).T + d.xpos[b])[:, 2].min() for b in F]; up[i] = d.xmat[m.body("torso_link").id][8]
    h = LEG / leg * clearance(interp_points(t_h, P, t_r).astype(np.float64), ground_z, ground_z - foot * np.sin(FLAT_FOOT_DOWN)); stand = ramp(q[:, 2], (0.55, 0.65)) * ramp(up, (0.75, 0.9)); k = stand > 0.5
    if k.sum() < 20:
        return q
    H -= np.clip(np.percentile(H[k].min(1), 5), -0.01, 0.015)                      # 这段的地面：站着时脚底最低点
    D = np.clip(share * h - H, 0, MOST) * ramp(h, AIR) * (1 - ramp(h, HIGH)) * stand[:, None]; dt = float(t_r[1] - t_r[0]); k = int(np.ceil(3.3 * SMOOTH / dt)); g = np.exp(-0.5 * (np.arange(-k, k + 1) * dt / SMOOTH) ** 2); g /= g.sum(); D = np.stack([np.convolve(D[:, s], g, "same") for s in (0, 1)], 1) * np.minimum(1, ramp(h, (0.0, AIR[0])) + ramp(H, (0.0, 0.004)))
    I = np.eye(6); miss = 0; jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    for i, s in zip(*np.nonzero(D > 3e-4)):
        b = F[s]; adr = np.array([m.jnt_qposadr[j] for j in J[s]]); dof = np.array([m.jnt_dofadr[j] for j in J[s]]); lo, hi = m.jnt_range[J[s]].T; d.qpos[:] = q[i]; mujoco.mj_kinematics(m, d); goal = d.xpos[b] + [0, 0, D[i, s]]; R0 = d.xmat[b].reshape(3, 3).copy()
        d.qpos[adr[3]] = max(d.qpos[adr[3]], 0.06); mujoco.mj_kinematics(m, d)      # 腿伸直时竖直抬不动（奇异）：先弯一点点膝盖
        for _ in range(12):
            R = d.xmat[b].reshape(3, 3); e = np.r_[goal - d.xpos[b], 0.15 * 0.5 * sum(np.cross(R[:, c], R0[:, c]) for c in range(3))]
            if np.abs(e).max() < 2e-4:
                break
            mujoco.mj_comPos(m, d); mujoco.mj_jacBody(m, d, jp, jr, b); K = np.vstack((jp[:, dof], 0.15 * jr[:, dof])); x = K.T @ np.linalg.solve(K @ K.T + 1e-5 * I, e); d.qpos[adr] = np.clip(d.qpos[adr] + x * min(1, 0.12 / max(np.abs(x).max(), 1e-9)), lo, hi); mujoco.mj_kinematics(m, d)
        x = d.qpos[adr]; ok = np.abs(goal - d.xpos[b]).max() < 3e-3 and np.abs(x - q[i, adr]).max() < 0.6; miss += not ok
        if ok:
            q[i, adr] = x
    return q
