"""训练时模拟部署端的“数据迟到 + 短外推”，让学生看到的最远一帧和上真机时一样。只依赖 torch，不依赖 MimicLite。

部署端（integration/sim2real/late_extrap.py）：策略要取的时刻比缓冲区最新一帧还新时，
    取到的值 = 最新一帧 + (最新一帧 − 前一帧) × 迟到的时间 / 两帧间隔
这里按同一条公式在 50 帧/秒的动作库上重现它：
  1. 每个环境随机决定这一拍是否迟到、迟到多久（over）、最新两帧相隔多久（base，约一个 PICO 采样间隔）；
  2. “最新一帧”在目标时刻之前 over 处，“前一帧”再往前 base 处，都不在 20 ms 的格点上，用相邻格点线性插值得到；
  3. 两帧各自加观测噪声（部署时两帧的噪声会被外推放大，这里一并重现），再外推到目标时刻。
没有迟到的环境不受影响（调用方用 mask 选择）。四元数是 wxyz，旋转的外推在世界系下做，和部署端一致。
"""
import torch


def qmul(a, b):
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                        aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], dim=-1)


def qconj(q):
    return q * q.new_tensor([1.0, -1.0, -1.0, -1.0])


def quat_from_rotvec(rv):
    ang = rv.norm(dim=-1, keepdim=True)
    axis = rv / ang.clamp_min(1e-12)
    return torch.cat([torch.cos(ang / 2), axis * torch.sin(ang / 2)], dim=-1)


def rotvec_between(q0, q1):
    """把 q0 转到 q1 的旋转（世界系）写成旋转向量。"""
    d = qmul(q1, qconj(q0))
    d = d / d.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    d = torch.where(d[..., :1] < 0, -d, d)
    s = d[..., 1:].norm(dim=-1, keepdim=True)
    ang = 2.0 * torch.atan2(s, d[..., :1])
    return d[..., 1:] / s.clamp_min(1e-12) * ang


def sample_lateness(n, prob, max_extrap_s, base_range_s, device=None, generator=None):
    """返回 (mask, over_s, base_s)：这一拍是否迟到、迟到多久（0 到 max_extrap_s）、最新两帧的间隔。"""
    r = torch.rand(3, n, device=device, generator=generator)
    mask = r[0] < prob
    over = r[1] * max_extrap_s
    base = base_range_s[0] + r[2] * (base_range_s[1] - base_range_s[0])
    return mask, over, base


def _at(frames, u):
    """frames: (N, K, ...) 是相邻的 K 个格点帧，最后一个是目标帧；u: (N,) 是相对目标帧的时间（单位：步，取值在 [-(K-1), 0]）。线性插值。"""
    k = frames.shape[1]
    x = (u + (k - 1)).clamp(0.0, k - 1.0)
    i = x.floor().clamp(max=k - 2).long()
    a = (x - i).reshape(-1, *([1] * (frames.dim() - 2)))
    idx = i.reshape(-1, 1, *([1] * (frames.dim() - 2))).expand(-1, 1, *frames.shape[2:])
    lo = frames.gather(1, idx).squeeze(1)
    hi = frames.gather(1, idx + 1).squeeze(1)
    return lo, hi, a


def lerp_at(frames, u):
    lo, hi, a = _at(frames, u)
    return lo + a * (hi - lo)


def quat_at(frames, u):
    lo, hi, a = _at(frames, u)
    hi = torch.where((lo * hi).sum(-1, keepdim=True) < 0, -hi, hi)
    return qmul(quat_from_rotvec(a * rotvec_between(lo, hi)), lo)


def _uniform_noise(x, half_range, generator):
    return x + (torch.rand(x.shape, device=x.device, generator=generator) * 2.0 - 1.0) * half_range


def _spherical_noise(x, scale, generator):
    d = torch.randn(x.shape, device=x.device, generator=generator)
    d = d / d.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    return x + d * torch.rand(x[..., :1].shape, device=x.device, generator=generator) * scale


def _perturb_quat(q, scale, generator):
    axis = torch.randn(q[..., 1:].shape, device=q.device, generator=generator)
    axis = axis / axis.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    ang = (torch.rand(q[..., :1].shape, device=q.device, generator=generator) * 2.0 - 1.0) * scale
    return qmul(quat_from_rotvec(axis * ang), q)


def late_frame(pos, quat, joint, over_s, base_s, dt, noise=(0.0, 0.0, 0.0), generator=None):
    """按部署端的公式算出“迟到时策略会拿到的那一帧”。

    pos (N, K, 3)、quat (N, K, 4)、joint (N, K, J)：目标帧和它之前相邻的 K−1 个格点帧（最后一个是目标帧），K ≥ 3。
    over_s、base_s：(N,)，秒。要求 over_s + base_s ≤ (K−1)·dt。
    noise = (关节 rad, 位置 m, 朝向 rad)：加在两帧上的观测噪声，约定和 MimicLite 的三个学生观测项相同
            （关节：均匀分布的半宽；位置：半径均匀的各向同性偏移；朝向：左乘一个角度均匀的小旋转）。
    返回目标时刻的 (位置, 四元数, 关节角)。
    """
    u_last = -over_s / dt
    u_base = -(over_s + base_s) / dt
    r = (over_s / base_s)
    nj, npos, nrot = noise

    def two(frames, sampler, add):
        a, b = sampler(frames, u_last), sampler(frames, u_base)
        return (add(a), add(b))

    j1, j0 = two(joint, lerp_at, (lambda x: _uniform_noise(x, nj, generator)) if nj > 0 else (lambda x: x))
    p1, p0 = two(pos, lerp_at, (lambda x: _spherical_noise(x, npos, generator)) if npos > 0 else (lambda x: x))
    q1, q0 = two(quat, quat_at, (lambda x: _perturb_quat(x, nrot, generator)) if nrot > 0 else (lambda x: x))

    joint_out = j1 + r[:, None] * (j1 - j0)
    pos_out = p1 + r[:, None] * (p1 - p0)
    q = qmul(quat_from_rotvec(r[:, None] * rotvec_between(q0, q1)), q1)
    return pos_out, q / q.norm(dim=-1, keepdim=True), joint_out
