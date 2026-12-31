"""策略端：要取的时刻比缓冲区里最新一帧还新时，按最近两帧的变化短暂外推，而不是停在最新一帧。

sim2real 原来的做法：取不到就重复最新一帧，参考速度置零。所以容错必须留得很足（默认 40 ms），否则参考会一顿一顿。
这里的做法：迟到几毫秒，就沿最近的变化方向往前推几毫秒，速度保持不变。这样容错可以缩短（15 ms 左右），迟到不再造成停顿。
外推的时间有上限 max_extrap_ns：超过上限的部分不再往前推，位置停在推到上限的地方，速度置零，避免断流时越推越远。

为了不放大噪声：
  - 用来估计变化的两帧至少相隔 min_base_ns（两帧挨得太近时，除以很小的间隔会把噪声放大很多倍）；
  - 这两帧相隔超过 max_base_ns 说明数据流刚断过，变化方向已经过时，不外推，保持原来的做法。

接到 sim2real（sim2real/rl_policy/utils/motion_buffer.py，RealtimeMotionBuffer._fill_sample_frames_locked 的末尾）：
    if self._late_extrap_ns > 0:
        late_extrapolate(timestamps_ns, target_times_ns, self._joint_pos_frames, self._body_pos_w_frames, self._body_quat_w_frames,
                         joint_pos_out, joint_vel_out, body_pos_w_out, body_lin_vel_w_out, body_quat_w_out, body_ang_vel_w_out,
                         self._late_extrap_ns)
四元数是 wxyz，角速度在世界系下，和 sim2real 的 _quat_pair_ang_vel_w 约定相同。
"""
import numpy as np


def _qmul(a, b):
    aw, ax, ay, az = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bw, bx, by, bz = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], axis=-1)


def _rotvec_between(q0, q1):
    """把 q0 转到 q1 的旋转（世界系），写成旋转向量 (..., 3)。"""
    d = _qmul(q1, q0 * np.array([1.0, -1.0, -1.0, -1.0]))
    d = d / np.maximum(np.linalg.norm(d, axis=-1, keepdims=True), 1e-12)
    d = np.where(d[..., :1] < 0.0, -d, d)
    s = np.linalg.norm(d[..., 1:], axis=-1, keepdims=True)
    ang = 2.0 * np.arctan2(s, d[..., :1])
    return np.divide(d[..., 1:], s, out=np.zeros_like(d[..., 1:]), where=s > 1e-9) * ang


def _quat_from_rotvec(rv):
    ang = np.linalg.norm(rv, axis=-1, keepdims=True)
    axis = np.divide(rv, ang, out=np.zeros_like(rv), where=ang > 1e-12)
    return np.concatenate([np.cos(ang / 2.0), axis * np.sin(ang / 2.0)], axis=-1)


def late_extrapolate(timestamps_ns, target_times_ns, joint_pos_frames, body_pos_frames, body_quat_frames,
                     joint_pos_out, joint_vel_out, body_pos_out, body_lin_vel_out, body_quat_out, body_ang_vel_out,
                     max_extrap_ns, min_base_ns=8_000_000, max_base_ns=50_000_000):
    """就地改写“比最新一帧还新”的那些取样。返回 (外推了几个取样, 其中几个超过了上限)。没有外推时返回 (0, 0)，输出不动。"""
    ts = np.asarray(timestamps_ns, np.int64)
    tgt = np.asarray(target_times_ns, np.int64)
    if max_extrap_ns <= 0 or ts.shape[0] < 2:
        return 0, 0
    late = tgt >= ts[-1]
    if not late.any():
        return 0, 0
    b = int(np.searchsorted(ts, ts[-1] - int(min_base_ns), side="right")) - 1
    if b < 0:
        return 0, 0
    base_ns = int(ts[-1] - ts[b])
    if base_ns <= 0 or base_ns > int(max_base_ns):
        return 0, 0
    over = tgt[late] - ts[-1]
    capped = over > int(max_extrap_ns)
    r = (np.minimum(over, int(max_extrap_ns)) / base_ns).astype(np.float64)       # 往前推的时间 / 两帧间隔
    moving = (~capped).astype(np.float64)                                          # 超过上限的取样：速度置零
    dt_s = base_ns * 1e-9

    jp1 = np.asarray(joint_pos_frames[-1], np.float64); dj = jp1 - np.asarray(joint_pos_frames[b], np.float64)
    joint_pos_out[late] = jp1[None] + r[:, None] * dj[None]
    joint_vel_out[late] = moving[:, None] * (dj / dt_s)[None]

    bp1 = np.asarray(body_pos_frames[-1], np.float64); db = bp1 - np.asarray(body_pos_frames[b], np.float64)
    body_pos_out[late] = bp1[None] + r[:, None, None] * db[None]
    body_lin_vel_out[late] = moving[:, None, None] * (db / dt_s)[None]

    q1 = np.asarray(body_quat_frames[-1], np.float64)
    rv = _rotvec_between(np.asarray(body_quat_frames[b], np.float64), q1)          # (B, 3)
    q = _qmul(_quat_from_rotvec(r[:, None, None] * rv[None]), q1[None])
    body_quat_out[late] = q / np.linalg.norm(q, axis=-1, keepdims=True)
    body_ang_vel_out[late] = moving[:, None, None] * (rv / dt_s)[None]
    return int(late.sum()), int(capped.sum())
