"""从脚底高度和脚掌倾角数出：每步抬多高、落地晃不晃、高抬腿够到多少。仿真考试（stress.py）和真机记录（g1_live/score.py）用同一份。"""
import numpy as np


def steps_of(h, lo=0.01, hi=0.08, w=8):
    """参考里每一次迈步的最高点（鞋底离地 lo–hi 米，前后 0.4 秒内都回落过 8 mm 以上）"""
    o = []
    for i in range(20, len(h) - 20):
        if lo < h[i] < hi and h[i] == h[i - w: i + w + 1].max() and h[i] > h[i - w: i].max() and h[i] - h[i - 20: i].min() > 0.008 and h[i] - h[i + 1: i + 21].min() > 0.008:
            o.append(i)
    return o


def foot_marks(hr, h, tip, walk, f):
    """hr (参考帧, 2) 参考鞋底高度；h (拍, 2) 实际；tip (拍, 2, 2) 脚掌的两个倾角（度）；walk (参考帧,) 在走；f (拍,) 每拍用的参考帧
    → [(参考抬多高, 实际抬多高)]（厘米），[(落地后 0.26 秒内脚掌来回晃多少度, 又弹起来没有)]"""
    lift, land = [], []; K = np.ones(7) / 7
    for s in (0, 1):
        for i in steps_of(hr[:, s]):
            t = np.flatnonzero(f == i)
            if walk[i] and len(t) and 25 < t[0] < len(h) - 14:
                lift.append((100 * hr[i, s], 100 * h[max(t[0] - 4, 0): t[0] + 11, s].max()))
        q = tip[:, s]; fast = q - np.stack([np.convolve(np.pad(q[:, j], 3, "edge"), K, "valid") for j in (0, 1)], 1); up = False
        for t in range(25, len(h) - 14):
            up = up or h[t, s] > 0.012
            if up and h[t, s] < 0.004:
                up = False
                if walk[min(f[t], len(walk) - 1)]:
                    land.append((np.sqrt((fast[t: t + 13] ** 2).mean()), h[t + 1: t + 13, s].max() > 0.008))
    return lift, land


def kicks(hr, h, f, lo=0.10):
    """参考里脚抬过 lo 米的每一次：实际最高 / 参考最高，百分之几"""
    o = []
    for s in (0, 1):
        up = np.flatnonzero(np.diff(np.r_[0, hr[:, s] > 0.05, 0])); 
        for a, b in zip(up[::2], up[1::2]):
            t = np.flatnonzero((f >= a) & (f < b))
            if hr[a:b, s].max() > lo and b - a < 100 and len(t) == b - a and t[0] > 25 and t[-1] < len(h) - 14:
                o.append(100 * h[t[0]: t[-1] + 11, s].max() / hr[a:b, s].max())
    return o


def extra_steps(hr, h, walk, f, on=0.012, off=0.004):
    """多踩的步子：脚离地又落下，而参考里这只脚前后（−0.16 到 +0.3 秒）没有抬。→ (次数, 在走的拍数)"""
    near = np.convolve(walk, np.ones(51), "same") > 0.5; f = np.minimum(f, len(walk) - 1); n = 0
    for s in (0, 1):
        up = np.convolve(hr[:, s] > 0.006, np.ones(24), "full")[8: 8 + len(hr)] > 0.5; a = None      # 参考抬脚的前 8 拍到后 15 拍都算“有抬”
        for t in range(25, len(h) - 14):
            if a is None and h[t, s] > on:
                a = t
            elif a is not None and h[t, s] < off:
                n += near[f[a]] and not up[f[a: t + 1]].any(); a = None
    return int(n), int(near[f[25: len(h) - 14]].sum())


def touches(hr, h, tip, walk, f, on=0.012, off=0.004, flat=5.0):
    """每次落地：[(落地那一刻脚掌平不平（两个倾角都在 flat 度以内）, 参考没有让它抬、自己又弹起来没有)]。
    foot_marks 的“又弹起来”把参考本来就又抬脚的快步也算进去了（T16 9-12：45% 里只有 6% 是自己弹的），所以另算一份"""
    o = []; f = np.minimum(f, len(walk) - 1)
    for s in (0, 1):
        ask = np.convolve(hr[:, s] > on, np.ones(17), "full")[17: 17 + len(hr)] > 0.5; up = False                              # 参考在之后 17 拍里（又）抬着这只脚
        for t in range(25, len(h) - 14):
            up = up or h[t, s] > on
            if up and h[t, s] < off:
                up = False
                if walk[f[t]]:
                    o.append((np.abs(tip[t, s]).max() <= flat, h[t + 1: t + 13, s].max() > 0.008 and not ask[f[t]]))
    return o


def wobbles(h, w, walk, f, on=0.012, off=0.004):
    """每次落地后 0.4 秒里身体晃得最快多少（w：骨盆的横滚、俯仰角速度和参考差多少，度/秒）"""
    o = []
    for s in (0, 1):
        up = False
        for t in range(25, len(h) - 20):
            up = up or h[t, s] > on
            if up and h[t, s] < off:
                up = False; o += [float(w[t: t + 20].max())] if walk[min(f[t], len(walk) - 1)] else []
    return o


def lateness(q, y, f, w):
    """机器人的动作比人晚多少毫秒：两边角速度对得最齐时差几拍。q (拍, 关节) 实际；y (帧, 关节) 人的动作；f (拍,) 每拍用的参考帧；此刻的人是第 f+w 帧，差 5 毫秒"""
    vel = lambda x: x[2:] - x[:-2]                                                    # noqa: E731
    a, best = vel(q)[25:], []
    if len(a) < 100:
        return float("nan")
    for s in range(-2, 16):
        b = vel(y[np.clip(f + w - s, 0, len(y) - 1)])[25:]; best.append((a * b).sum() / np.sqrt(((a ** 2).sum() * (b ** 2).sum()) or 1.0))
    i = int(np.argmax(best))
    if not 0 < i < len(best) - 1:
        return float("nan")
    l, m, r = best[i - 1: i + 2]; return 20 * (i - 2 + 0.5 * (l - r) / min(l - 2 * m + r, -1e-9)) - 5


def fullness(q, y, f, w, fast=2.0):
    """动作做足了几成（%）：对齐时间以后，人的关节快过 fast rad/s 的那些时刻，机器人的角速度是人的百分之几（回归的斜率）"""
    ms = lateness(q, y, f, w)
    if not np.isfinite(ms):
        return float("nan")
    vel = lambda x: (x[2:] - x[:-2]) * 25; s = (ms + 5) / 20; i = np.clip(f + w - s, 0, len(y) - 2); k = np.floor(i).astype(int); r = y[k] + (i - k)[:, None] * (y[k + 1] - y[k])          # noqa: E731
    a, b = vel(q)[25:], vel(r)[25:]; on = np.abs(b) > fast
    return 100 * float((a * b)[on].sum() / (b[on] ** 2).sum()) if on.sum() > 50 else float("nan")


def flights(hr, h, w, f, off=0.02, top=0.03):
    """参考里每一次双脚腾空（两只鞋底都离地 off 米以上，60–600 毫秒，最高过 top 米）→ [(参考最高, 实际最高 厘米, 落地后 0.4 秒里身体最快多转多少度每秒)]。
    最高 = 较低的那只脚离地多高；更长的“腾空”多半是动捕的高度不准，不算"""
    o = []; lo, a = hr.min(1), h.min(1); e = np.flatnonzero(np.diff(np.r_[0, lo > off, 0]))
    for x, z in zip(e[::2], e[1::2]):
        t = np.flatnonzero((f >= x) & (f < z))
        if 3 <= z - x <= 30 and lo[x:z].max() > top and len(t) == z - x and t[0] > 25 and t[-1] < len(h) - 35:
            u = slice(t[0] - 3, t[-1] + 13); down = u.start + int(a[u].argmax()); down += int(np.argmax(a[down:] < 0.008)) if (a[down:] < 0.008).any() else 0; o.append((100 * lo[x:z].max(), 100 * a[u].max(), float(w[down: down + 20].max()) if down < len(w) else float("nan")))
    return o


def running(hr, root, fast=1.8, off=0.015):
    """参考里在跑的帧：一秒平均速度过 fast 米/秒，或者速度过 0.8 而且前后半秒里有双脚离地。hr (帧, 2) 鞋底高度；root (帧, 3) 骨盆位置"""
    i = np.arange(len(root)); v = np.linalg.norm(root[np.minimum(i + 25, len(i) - 1), :2] - root[np.maximum(i - 25, 0), :2], axis=1); lo = hr.min(1) > off
    fly = lo & np.r_[False, lo[:-1]]; return (v > fast) | ((v > 0.8) & (np.convolve(fly, np.ones(51), "same") > 0.5))


def level(h, w=25):
    """鞋底离“当时的地面”多高：减去前后半秒里低的那只脚的最低点。参考有时整个人飘着（12-27 那几段低的那只脚中位离地 2 厘米），不减的话飘的高度会算成抬脚"""
    lo = np.pad(h.min(1), w, "edge"); return h - np.lib.stride_tricks.sliding_window_view(lo, 2 * w + 1).min(1)[:, None]


def swings(hr, h, on, f, lo=0.015):
    """参考里每一次摆腿（鞋底离地 lo 米以上、80 毫秒到 1 秒，多高都算；steps_of 只数 1–8 厘米的，跑步的摆腿不在里面）→ [(参考最高, 实际最高 厘米)]。on (参考帧,) 只数这些帧里的。参考从当时的地面算（level）；机器人飘不起来，直接用离地高度"""
    o = []; hr = level(hr)
    for s in (0, 1):
        e = np.flatnonzero(np.diff(np.r_[0, hr[:, s] > lo, 0]))
        for a, b in zip(e[::2], e[1::2]):
            t = np.flatnonzero((f >= a) & (f < b))
            if 4 <= b - a <= 50 and hr[a:b, s].max() > 0.02 and on[(a + b) // 2] and len(t) == b - a and t[0] > 25 and t[-1] < len(h) - 14:
                o.append((100 * hr[a:b, s].max(), 100 * h[max(t[0] - 4, 0): t[-1] + 11, s].max()))
    return o


def wrap(x):
    return (np.asarray(x) + 180) % 360 - 180


def bearings(ref, own, f, on, late=4):
    """朝向和位移。ref (参考帧, 5)、own (拍, 5)：骨盆 x、y（米）、骨盆朝向、左右脚掌朝向（度）；on (参考帧,) 只看这些帧。
    → 骨盆朝向差（度，每拍）、其中参考转得快（每秒 60 度以上）的那些拍、两脚相对骨盆的朝向差（度，每拍两个）、(机器人, 参考) 沿参考前进方向走了多少米。机器人比参考晚 late 拍（电机和身体的滞后），先对齐再比，慢半拍不算朝向错"""
    f = np.minimum(f, len(ref) - 1); t = np.arange(30, len(f)); r = ref[np.maximum(f[t] - late, 0)]; g = own[t]; ok = on[np.maximum(f[t] - late, 0)]
    if ok.sum() < 10:
        return np.zeros(0), np.zeros(0), np.zeros(0), (0.0, 0.0)
    w = np.abs(np.gradient(np.unwrap(np.radians(ref[:, 2])))) * 50 * 180 / np.pi; w = np.convolve(np.pad(w, 5, "edge"), np.ones(11) / 11, "valid")[np.maximum(f[t] - late, 0)]; yaw = np.abs(wrap(g[:, 2] - r[:, 2])); toe = np.abs(wrap(wrap(g[:, 3:] - g[:, 2:3]) - wrap(r[:, 3:] - r[:, 2:3]))); a, b = np.maximum(f[t] - late - 5, 0), np.minimum(f[t] - late + 5, len(ref) - 1); d = ref[b, :2] - ref[a, :2]; n = np.linalg.norm(d, axis=1); go = ok & (n > 0.02) & (t >= 35) & (t + 5 < len(f))
    u = d / np.maximum(n, 1e-6)[:, None]; e = own[np.minimum(t + 5, len(f) - 1), :2] - own[np.maximum(t - 5, 0), :2]; return yaw[ok], yaw[ok & (w > 60)], toe[ok].ravel(), (float((e * u).sum(1)[go].sum()), float(n[go].sum()))
