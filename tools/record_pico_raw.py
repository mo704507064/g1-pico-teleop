#!/usr/bin/env python3
"""录 PICO 的原始全身数据（24 个点的位置和朝向 + 头显时间戳 + 电脑收到的时刻）。

单文件，只依赖 numpy 和 PICO 的 xrobotoolkit_sdk，不需要 GMR、sim2real、机器人。拷到接 PICO 的那台电脑上直接运行：

    python record_pico_raw.py --out rec/                 # 按提示做动作，约 2 分 15 秒后自动结束并保存
    python record_pico_raw.py --out rec/ --no-guide --duration 60     # 不要提示，自己录 60 秒
    python record_pico_raw.py --check rec/pico_raw_xxx.npz            # 重新看一遍某个文件的检查结果

随时可以按 Ctrl-C 提前结束，已经录到的数据照样保存。录完会打印一份检查结果（频率、丢帧、时间戳、抖动），
带 [!!] 的行说明这一项有问题。

做法和要点：
  - SDK 只保留最新一帧，新帧来了就覆盖旧帧，所以只能不停地去问“有没有新的”。默认不休眠地轮询（占满一个 CPU 核），
    每个原始样本只录一次，不重复也不插值。PICO 的原始频率约 90 Hz。
    不要把轮询放慢：无线传输会让数据包成串到达（前一个被耽搁，和后一个几乎同时到），两次轮询之间到了两个包，
    前一个就被覆盖、永远丢了。实测 500 Hz 轮询（每 2 ms 一次）丢了约 10% 的样本。--poll-hz 可以指定一个频率，0（默认）是不休眠。
  - 头显发来的数据包里有两种时间戳：整个数据包的全局时间戳 timeStampNs（一定有），和全身数据自己的 Body.timeStampNs
    （有些版本的 PICO 应用不发）。脚本自动选择：
      有全身时间戳：它变了就是新样本；
      没有全身时间戳：全局时间戳变了说明来了新数据包，再比较 24 个点的内容，内容变了才算新的全身样本
      （数据包更新时全身数据不一定跟着更新），这个样本的时间戳取它第一次出现时那个数据包的全局时间戳。
  - 位姿和时间戳是两次独立的读取。读位姿前后各读一次时间戳，两次相同才认为它们属于同一帧，否则重读。
  - 位置和朝向按 SDK 给的原样保存（Unity 坐标系，y 朝上；每个点是 x, y, z, qx, qy, qz, qw），不做任何变换和滤波。

保存的内容（一个 .npz）：
  device_ts_ns   (N,)        这个样本的头显时间戳（头显的时钟）：有全身时间戳用全身时间戳，否则用全局时间戳；meta 里的 ts_source 写明是哪一种
  body_ts_ns     (N,)        全身时间戳原值（SDK 不提供时是 0）
  global_ts_ns   (N,)        录到这个样本时数据包的全局时间戳
  packet_ts_ns / packet_recv_mono_ns  (M,)  每个数据包的全局时间戳和电脑发现它的时刻（用来看数据包和全身数据各自的更新频率）
  recv_mono_ns   (N,)        电脑发现这一帧的时刻（time.monotonic_ns）
  recv_wall_ns   (N,)        同一时刻的 time.time_ns
  body_pose      (N, 24, 7)  x, y, z, qx, qy, qz, qw
  body_vel / body_acc / joint_ts / headset_pose / left_ctrl_pose / right_ctrl_pose   SDK 提供时才有；和位姿不保证是同一帧
  consistent     (N,)        这一帧的位姿和时间戳是否确认属于同一帧
  phase          (N,)        录的时候处在第几段提示动作（--no-guide 时全是 −1）
  names、phases、meta        点的名字、各段提示的文字、录制参数和轮询统计
"""
import argparse
import json
import os
import platform
import sys
import time

import numpy as np

BODY_NAMES = ["Pelvis", "Left_Hip", "Right_Hip", "Spine1", "Left_Knee", "Right_Knee", "Spine2", "Left_Ankle", "Right_Ankle", "Spine3",
              "Left_Foot", "Right_Foot", "Neck", "Left_Collar", "Right_Collar", "Head", "Left_Shoulder", "Right_Shoulder",
              "Left_Elbow", "Right_Elbow", "Left_Wrist", "Right_Wrist", "Left_Hand", "Right_Hand"]

# (这一段的时长 秒, 提示)。第一段和最后一段的静止用来量抖动，不要省。
PHASES = [
    (10, "站直不动，双臂自然下垂（用来量抖动，请尽量不动）"),
    (15, "原地慢动作：左右转腰、弯腰、慢慢挥手"),
    (20, "手臂大幅度动作：双臂画大圈、举过头、前后甩；手腕内外翻、上下屈伸到极限"),
    (20, "下蹲起立 5 次：前 2 次慢，后 3 次尽量快"),
    (15, "原地高抬腿、前踢腿、侧踢腿，左右交替，尽量快"),
    (15, "原地跳、开合跳"),
    (20, "走动：前进、后退、左右侧移、原地转身（看场地大小）"),
    (10, "快走或小跑（场地不够就原地跑）"),
    (10, "站直不动"),
]
EXTRAS = (("body_vel", "get_body_joints_velocity"), ("body_acc", "get_body_joints_acceleration"), ("joint_ts", "get_body_joints_timestamp"),
          ("headset_pose", "get_headset_pose"), ("left_ctrl_pose", "get_left_controller_pose"), ("right_ctrl_pose", "get_right_controller_pose"))


def _stamp(xrt, fn):
    """读一个时间戳；SDK 没有这个函数或读不到时返回 0。"""
    try:
        return int(getattr(xrt, fn)())
    except Exception:
        return 0


def read_consistent(xrt, fn="get_body_timestamp_ns", max_tries=4):
    """返回 (位姿, 时间戳, 两者是否确认属于同一帧)。fn 是用来核对的时间戳函数。"""
    ts = _stamp(xrt, fn)
    pose = None
    for _ in range(max_tries):
        pose = xrt.get_body_joints_pose()
        ts2 = _stamp(xrt, fn)
        if ts2 == ts:
            return pose, ts, True
        ts = ts2
    return pose, ts, False


def phase_at(elapsed):
    t = 0.0
    for i, (dur, _) in enumerate(PHASES):
        t += dur
        if elapsed < t:
            return i
    return len(PHASES) - 1


def record(xrt, duration, poll_hz=0.0, guide=True, extras=True, printer=print, sleep=time.sleep):
    period = 1.0 / float(poll_hz) if poll_hz and poll_hz > 0 else 0.0   # 0：不休眠（sleep(0) 只是让出一下 CPU）
    rows = dict(device_ts_ns=[], body_ts_ns=[], global_ts_ns=[], recv_mono_ns=[], recv_wall_ns=[], body_pose=[], consistent=[], phase=[])
    packets = dict(packet_ts_ns=[], packet_recv_mono_ns=[])
    extra_rows = {k: [] for k, _ in EXTRAS} if extras else {}
    extra_ok = {k: True for k in extra_rows}
    stat = dict(n_poll=0, n_dup=0, n_nodata=0, n_bad_shape=0, n_packets=0, n_packets_same_body=0, n_body_ts=0, n_global_ts=0, n_no_ts=0)
    last_body_ts = last_global = last_checked_global = pending_global = last_bytes = cur_phase = None
    pending_since = 0
    t0 = time.monotonic()
    last_print = t0
    try:
        while True:
            now = time.monotonic()
            elapsed = now - t0
            if elapsed >= duration:
                break
            if guide:
                ph = phase_at(elapsed)
                if ph != cur_phase:
                    cur_phase = ph
                    printer(f"\a\n>>> [{elapsed:5.0f} s] 第 {ph + 1}/{len(PHASES)} 段（{PHASES[ph][0]} 秒）：{PHASES[ph][1]}")
            stat["n_poll"] += 1
            if not xrt.is_body_data_available():
                stat["n_nodata"] += 1
                sleep(period)
                continue
            mono, wall = time.monotonic_ns(), time.time_ns()   # 这一次轮询的时刻；如果发现新样本，它就是“电脑发现这一帧的时刻”
            g = _stamp(xrt, "get_time_stamp_ns")               # 整个数据包的全局时间戳
            if g > 0 and g != last_global:                     # 来了新的数据包
                last_global = g
                stat["n_packets"] += 1
                packets["packet_ts_ns"].append(g); packets["packet_recv_mono_ns"].append(mono)
            b = _stamp(xrt, "get_body_timestamp_ns")           # 全身数据自己的时间戳（可能没有）
            if b > 0:
                if b == last_body_ts:                          # 还是上一帧
                    stat["n_dup"] += 1
                    sleep(period)
                    continue
                pose, b, ok = read_consistent(xrt, "get_body_timestamp_ns")
                if b == last_body_ts:
                    stat["n_dup"] += 1
                    sleep(period)
                    continue
                g = _stamp(xrt, "get_time_stamp_ns")
            else:
                if g > 0 and g == last_checked_global:         # 没有新数据包，全身数据不可能更新
                    stat["n_dup"] += 1
                    sleep(period)
                    continue
                if g > 0:
                    pose, g, ok = read_consistent(xrt, "get_time_stamp_ns")
                else:
                    pose, ok = xrt.get_body_joints_pose(), False
            arr = np.asarray(pose, np.float64)
            if arr.shape != (len(BODY_NAMES), 7):
                stat["n_bad_shape"] += 1
                sleep(period)
                continue
            if b <= 0:                                         # 没有全身时间戳：内容变了才算新的全身样本
                by = arr.tobytes()
                if by == last_bytes:
                    if g <= 0:
                        stat["n_dup"] += 1
                    elif pending_global != g:                  # SDK 先更新全局时间戳、后更新全身数据，可能正好读在两者之间：过一会儿再看
                        pending_global, pending_since = g, mono
                    elif mono - pending_since >= 1_000_000:    # 过了 1 ms 内容还是没变：这个包确实没有更新全身数据
                        last_checked_global = g
                        stat["n_packets_same_body"] += 1
                    sleep(period)
                    continue
                last_bytes = by
                last_checked_global = g if g > 0 else None
            last_body_ts = b if b > 0 else None
            stat["n_body_ts" if b > 0 else ("n_global_ts" if g > 0 else "n_no_ts")] += 1
            rows["device_ts_ns"].append(b if b > 0 else max(g, 0)); rows["body_ts_ns"].append(max(b, 0)); rows["global_ts_ns"].append(max(g, 0))
            rows["recv_mono_ns"].append(mono); rows["recv_wall_ns"].append(wall)
            rows["body_pose"].append(arr); rows["consistent"].append(ok); rows["phase"].append(cur_phase if guide else -1)
            for key, fn in EXTRAS:
                if extra_ok.get(key):
                    try:
                        extra_rows[key].append(np.asarray(getattr(xrt, fn)(), np.float64).reshape(-1))
                    except Exception as e:                     # 这一项 SDK 不提供或格式不对：之后不再读
                        extra_ok[key] = False
                        printer(f"（{key} 读不到，之后不再录这一项：{type(e).__name__}）")
            if now - last_print >= 1.0 and len(rows["device_ts_ns"]) > 1:
                n = len(rows["device_ts_ns"])
                k = max(1, n - 200)
                rate = (n - k) / max(1e-9, (rows["recv_mono_ns"][-1] - rows["recv_mono_ns"][k - 1]) * 1e-9)
                print(f"\r  已录 {n} 个样本，最近的频率 {rate:5.1f} Hz，已用 {elapsed:5.1f} / {duration:.0f} s   ", end="", flush=True)
                last_print = now
            sleep(period)
    except KeyboardInterrupt:
        printer("\n（Ctrl-C：提前结束，保存已录到的数据）")
    out = {k: np.asarray(v) for k, v in rows.items()}
    for k in ("device_ts_ns", "body_ts_ns", "global_ts_ns", "recv_mono_ns", "recv_wall_ns"):
        out[k] = out[k].astype(np.int64)
    out["phase"] = out["phase"].astype(np.int16)
    out.update({k: np.asarray(v, np.int64) for k, v in packets.items()})
    n = len(out["device_ts_ns"])
    for key, v in extra_rows.items():                          # 只保留每一帧都读到、长度一致的项
        if extra_ok[key] and len(v) == n and n > 0 and len({len(x) for x in v}) == 1:
            out[key] = np.stack(v)
    out["names"] = np.array(BODY_NAMES)
    out["phases"] = np.array([f"{d}|{s}" for d, s in PHASES])
    stat["ts_source"] = "body" if n and stat["n_body_ts"] == n else ("global" if n and stat["n_global_ts"] + stat["n_body_ts"] == n else "none")
    return out, stat


def align_to_pc_clock(dev, recv, window_ns=5_000_000_000, warmup_ns=1_000_000_000, slew_down_ns=200_000, slew_up_ns=5_000):
    """把头显时间戳换到电脑时钟上：偏移量 = 最近 5 秒内（接收时刻 − 头显时间戳）的最小值，每个样本最多变化一小步。
    这和策略端对齐时钟的做法相同，能跟上两个时钟之间的缓慢漂移；所以“到达延迟”里不会混进漂移。"""
    from collections import deque
    q, off, out = deque(), None, np.zeros(len(dev), np.int64)
    for i, (sv, rv) in enumerate(zip(dev.tolist(), recv.tolist())):
        raw = rv - sv
        while q and q[-1][1] >= raw:
            q.pop()
        q.append((rv, raw))
        while q[0][0] < rv - window_ns:
            q.popleft()
        target = q[0][1]
        if off is None or rv - recv[0] < warmup_ns:
            off = target
        else:
            off += max(-slew_down_ns, min(slew_up_ns, target - off))
        out[i] = sv + off
    return out


def summarize(d, printer=print):
    """打印检查结果，返回 dict。带 [!!] 的行说明这一项有问题。"""
    dev, mono, pose = d["device_ts_ns"].astype(np.int64), d["recv_mono_ns"].astype(np.int64), d["body_pose"].astype(np.float64)
    n = len(dev)
    r = dict(samples=n)
    if n < 20:
        printer(f"[!!] 只有 {n} 个样本。检查：PICO 里的全身追踪有没有打开、电脑上的 XRoboToolkit 服务有没有在运行、两者是否连上。")
        return r
    mark = lambda ok: "[ok]" if ok else "[!!]"                 # noqa: E731
    gaps = np.diff(mono) * 1e-6
    r["duration_s"] = float((mono[-1] - mono[0]) * 1e-9)
    r["rate_hz"] = float((n - 1) / r["duration_s"])
    r["gap_median_ms"], r["gap_p99_ms"], r["gap_max_ms"] = float(np.median(gaps)), float(np.percentile(gaps, 99)), float(gaps.max())
    r["gap_over_17_pct"], r["gap_over_60"] = float(100 * (gaps > 17).mean()), int((gaps > 60).sum())
    printer(f"{mark(n > 500)} 样本 {n} 个，时长 {r['duration_s']:.1f} s")
    printer(f"{mark(70 <= r['rate_hz'] <= 130)} 平均频率 {r['rate_hz']:.1f} Hz（PICO 原始频率约 90 Hz；明显低于 70 说明轮询太慢或链路丢帧）")
    printer(f"{mark(r['gap_over_17_pct'] < 3 and r['gap_over_60'] == 0)} 相邻样本间隔：中位数 {r['gap_median_ms']:.2f} ms，99% 分位 {r['gap_p99_ms']:.1f} ms，"
            f"最大 {r['gap_max_ms']:.0f} ms；超过 17 ms 的占 {r['gap_over_17_pct']:.2f}%，超过 60 ms 的有 {r['gap_over_60']} 次")
    has_ts = bool((dev > 0).all())
    r["has_device_ts"] = has_ts
    body_ts = d["body_ts_ns"] if "body_ts_ns" in d else None
    r["ts_source"] = "none" if not has_ts else ("body" if body_ts is None or bool((np.asarray(body_ts) > 0).all()) else "global")
    if r["ts_source"] == "body":
        printer("[ok] 时间戳来源：全身时间戳 Body.timeStampNs")
    elif r["ts_source"] == "global":
        printer("[ok] 时间戳来源：全局时间戳 timeStampNs（这个版本的数据包里没有单独的全身时间戳，属正常；新的全身样本靠比较 24 个点的内容来判断）")
    if has_ts:
        dd = np.diff(dev)
        r["ts_increasing"] = bool((dd > 0).all())
        r["ts_rate_ratio"] = float((dev[-1] - dev[0]) / max(1, mono[-1] - mono[0]))
        r["clock_drift_ppm"] = float((r["ts_rate_ratio"] - 1) * 1e6)
        printer(f"{mark(r['ts_increasing'])} 头显时间戳{'严格递增' if r['ts_increasing'] else '不是严格递增'}")
        printer(f"{mark(abs(r['ts_rate_ratio'] - 1) < 0.01)} 头显时钟和电脑时钟走过的时间之比 {r['ts_rate_ratio']:.5f}（应接近 1；差很多说明时间戳单位不是 ns）；"
                f"两个时钟每分钟漂移 {abs(r['clock_drift_ppm']) * 60e-3:.1f} ms")
        if r["ts_increasing"]:
            dg = dd * 1e-6
            r["dev_gap_median_ms"], r["dev_gap_over_17_pct"], r["dev_gap_over_60"] = float(np.median(dg)), float(100 * (dg > 17).mean()), int((dg > 60).sum())
            printer(f"     头显时钟上的样本间隔：中位数 {r['dev_gap_median_ms']:.2f} ms（{1e3 / r['dev_gap_median_ms']:.1f} Hz），超过 17 ms 的占 {r['dev_gap_over_17_pct']:.2f}%，"
                    f"超过 60 ms 的有 {r['dev_gap_over_60']} 次（这是头显自己产生数据的节奏；上面“相邻样本间隔”还叠加了传输的抖动）")
            st = align_to_pc_clock(dev, mono)
            ex = (mono - st) * 1e-6
            r["arrival_ms"] = {p: float(np.percentile(ex, p)) for p in (50, 90, 99)}
            r["arrival_ms"]["max"] = float(ex.max())
            printer(f"     传输延迟比最快的那些帧多出来的部分（ms，已扣除时钟漂移）：50% {r['arrival_ms'][50]:.1f}，90% {r['arrival_ms'][90]:.1f}，"
                    f"99% {r['arrival_ms'][99]:.1f}，最大 {r['arrival_ms']['max']:.0f}")
            ticks = np.arange(mono[0] + 2_000_000_000, mono[-1], 20_000_000)
            if len(ticks) > 50:                                # 策略每 20 ms 取一次参考：这一刻手里最新的样本有多“旧”
                age = (ticks - st[np.searchsorted(mono, ticks, side="right") - 1]) * 1e-6
                r["age_ms"] = {p: float(np.percentile(age, p)) for p in (50, 90, 99)}
                r["late"] = {tol: (float(100 * (age >= tol).mean()), float(100 * (age > tol + 12).mean())) for tol in (15, 20, 25, 30)}
                printer(f"     50 Hz 取参考时最新样本的年龄（ms）：50% {r['age_ms'][50]:.1f}，90% {r['age_ms'][90]:.1f}，99% {r['age_ms'][99]:.1f}，最大 {age.max():.0f}")
                for tol, (late, stall) in r["late"].items():
                    printer(f"       容错 {tol} ms：迟到的拍占 {late:5.2f}%；加 12 ms 外推后参考仍会停顿的拍占 {stall:5.2f}%")
    elif body_ts is None:
        printer("[!!] 这个文件是旧版脚本录的，没有录全局时间戳；动作数据可用，时序只能用电脑的接收时刻。用新版脚本重录可以录到全局时间戳")
    else:
        printer("[!!] 全身时间戳和全局时间戳都读不到；这段数据只能用电脑的接收时刻做时序分析")
    if "packet_ts_ns" in d and len(d["packet_ts_ns"]) > 20:
        pm = d["packet_recv_mono_ns"].astype(np.int64)
        r["packet_rate_hz"] = float((len(pm) - 1) / max(1e-9, (pm[-1] - pm[0]) * 1e-9))
        r["body_update_share"] = float(n / len(pm))
        printer(f"     数据包 {len(pm)} 个（{r['packet_rate_hz']:.1f} Hz），其中全身数据有更新的占 {100 * min(1.0, r['body_update_share']):.1f}%")
        pg = np.diff(pm) * 1e-6
        r["packet_burst_pct"] = float(100 * (pg < 2.0).mean())
        printer(f"     成串到达的数据包（和前一个相隔不到 2 ms）占 {r['packet_burst_pct']:.1f}%；轮询慢于这个间隔时，这些包的前一个会被覆盖而丢失")
    if "joint_ts" in d:
        jt = np.asarray(d["joint_ts"])
        r["joint_ts_usable"] = bool((jt != 0).any() and (np.diff(jt.max(1)) != 0).mean() > 0.5)
        printer(f"     每个关节自己的时间戳（joint_ts）：{'有数值且随样本变化，已录下' if r['joint_ts_usable'] else '全是 0 或不变，不可用'}")
    r["nonfinite"] = int((~np.isfinite(pose)).sum())
    qn = np.linalg.norm(pose[:, :, 3:], axis=-1)
    r["quat_norm_err"] = float(np.abs(qn - 1).max())
    printer(f"{mark(r['nonfinite'] == 0 and r['quat_norm_err'] < 1e-2)} 非有限值 {r['nonfinite']} 个；四元数模长偏离 1 最多 {r['quat_norm_err']:.1e}")
    if "consistent" in d:
        r["inconsistent"] = int((~d["consistent"].astype(bool)).sum())
        printer(f"{mark(r['inconsistent'] <= 0.001 * n)} 位姿和时间戳没能确认属于同一帧的样本 {r['inconsistent']} 个")
    pel = pose[:, 0, :3]
    r["pelvis_height_m"] = (float(pel[:, 1].min()), float(pel[:, 1].max()))
    r["pelvis_travel_m"] = float(np.linalg.norm(pel[:, [0, 2]].max(0) - pel[:, [0, 2]].min(0)))
    printer(f"     骨盆高度 {r['pelvis_height_m'][0]:.2f}–{r['pelvis_height_m'][1]:.2f} m（Unity 的 y 轴），水平移动范围 {r['pelvis_travel_m']:.2f} m")
    rel = pose[:, :, :3] - pel[:, None]
    seg = np.linalg.norm(rel[:, 4] - rel[:, 1], axis=-1)       # 左大腿长度（左髋到左膝），应该基本不变
    r["thigh_len_m"] = (float(seg.mean()), float(seg.std()))
    printer(f"     左大腿长度 {seg.mean():.3f} m，全程标准差 {1e3 * seg.std():.1f} mm（骨长应基本不变）")
    if "phase" in d and (d["phase"] == 0).sum() > 100:          # 第一段静止：用二阶差分估计抖动（白噪声标准差 s 的二阶差分标准差是 √6·s）
        m = np.where(d["phase"] == 0)[0]
        m = m[len(m) // 4:]                                    # 去掉刚开始还没站稳的那部分
        p = rel[m]
        d2 = p[2:] - 2 * p[1:-1] + p[:-2]
        r["still_jitter_mm"] = float(1e3 * np.median(d2.std(0)) / np.sqrt(6))
        q = pose[m][:, :, 3:]
        q = q * np.sign((q * q[:1]).sum(-1, keepdims=True))
        dq = q[2:] - 2 * q[1:-1] + q[:-2]
        r["still_jitter_deg"] = float(np.degrees(2 * np.median(dq.std(0)) / np.sqrt(6)))
        printer(f"     第一段静止时的抖动（各点中位数）：位置 {r['still_jitter_mm']:.2f} mm，朝向 {r['still_jitter_deg']:.3f}°")
    if "meta" in d:
        try:
            st = json.loads(str(d["meta"]))["poll"]
            printer(f"     轮询 {st['n_poll']} 次，其中重复帧 {st['n_dup']} 次、没有数据 {st['n_nodata']} 次、形状不对 {st['n_bad_shape']} 次"
                    + (f"；数据包更新了但全身数据没变 {st['n_packets_same_body']} 次" if st.get("n_packets_same_body") else ""))
        except Exception:
            pass
    return r


def main(argv=None, xrt=None, printer=print):
    ap = argparse.ArgumentParser(description="录 PICO 的原始全身数据")
    ap.add_argument("--out", default="pico_rec", help="保存到哪个目录")
    ap.add_argument("--duration", type=float, default=None, help="录多少秒；不给时按提示动作的总时长")
    ap.add_argument("--poll-hz", type=float, default=0.0, help="轮询新样本的频率；0（默认）= 不休眠，丢样本最少，占满一个 CPU 核")
    ap.add_argument("--no-guide", action="store_true", help="不打印动作提示")
    ap.add_argument("--no-extras", action="store_true", help="不录速度、加速度、头显和手柄位姿")
    ap.add_argument("--countdown", type=float, default=5.0, help="开始前倒数几秒")
    ap.add_argument("--note", default="", help="备注，写进文件（例如操作者身高、场地、穿戴方式）")
    ap.add_argument("--check", default=None, help="不录制，只检查这个已有的 .npz 文件")
    a = ap.parse_args(argv)
    if a.check:
        summarize(dict(np.load(a.check, allow_pickle=False)), printer)
        return a.check
    if xrt is None:
        try:
            import xrobotoolkit_sdk as xrt
        except ImportError:
            printer("找不到 xrobotoolkit_sdk。请在装了 XRoboToolkit Python 绑定的环境里运行（和 sim2real 发布程序用的是同一个环境）。")
            return None
    xrt.init()
    guide = not a.no_guide
    duration = float(a.duration) if a.duration is not None else float(sum(d for d, _ in PHASES))
    printer("等待 PICO 的全身数据 ……（戴好头显和追踪器，站到场地中间）")
    t_wait = time.monotonic()
    while not xrt.is_body_data_available():
        if time.monotonic() - t_wait > 30:
            printer("[!!] 30 秒内没有收到全身数据。检查：PICO 里的全身追踪、电脑上的 XRoboToolkit 服务、两者的连接。")
            return None
        time.sleep(0.1)
    if guide:
        printer(f"共 {len(PHASES)} 段动作，总长 {duration:.0f} 秒。每换一段会响一声并打印提示：")
        for i, (dur, text) in enumerate(PHASES):
            printer(f"  {i + 1}. {dur:2d} 秒  {text}")
    for k in range(int(a.countdown), 0, -1):
        print(f"\r  {k} 秒后开始 …… ", end="", flush=True)
        time.sleep(1.0)
    print()
    d, stat = record(xrt, duration, a.poll_hz, guide, not a.no_extras, printer)
    print()
    d["meta"] = np.array(json.dumps(dict(poll=stat, poll_hz=a.poll_hz, guide=guide, duration=duration, note=a.note, host=platform.node(),
                                         python=sys.version.split()[0], started_wall_ns=int(d["recv_wall_ns"][0]) if len(d["recv_wall_ns"]) else 0,
                                         pose_layout="x,y,z,qx,qy,qz,qw; Unity frame (y up), as returned by xrobotoolkit_sdk.get_body_joints_pose"),
                                    ensure_ascii=False))
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, time.strftime("pico_raw_%Y%m%d_%H%M%S.npz"))
    np.savez_compressed(path, **d)
    printer(f"已保存：{path}（{os.path.getsize(path) / 1e6:.1f} MB）\n\n== 检查结果 ==")
    summarize(d, printer)
    return path


if __name__ == "__main__":
    main()
