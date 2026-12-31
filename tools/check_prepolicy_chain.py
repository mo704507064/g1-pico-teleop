"""把“进策略之前”的整条链路连起来跑一遍：PICO 样本 → 重定向 → 打包发布 → 网络 → 策略端缓冲区 → 重采样，
看策略每一拍拿到的参考帧和真实动作差多少。两侧都用真实代码：发布端用 GMR / RobustRetarget 和 SampleGate，
策略端用 sim2real 自己的 RealtimeMotionBuffer（JSON 收帧、对钟、取窗口）。只有 PICO 和网络是模拟的。

    # 新链路（缓存 GMR + 按样本发布 + 容错 15 ms + 迟到时短外推 + 60 ms 前瞻的窗口）
    python tools/check_prepolicy_chain.py --config new   --sim2real_dir <打过补丁的 sim2real> --gmr_dir <GMR>/general_motion_retargeting --motion shard_000.h5
    # 原版链路（原版 GMR + 30 Hz 定时发布 + 容错 40 ms + v1.1 的窗口）
    python tools/check_prepolicy_chain.py --config stock --sim2real_dir <没打补丁的 sim2real> --gmr_dir ... --motion ...

真值的来历：取数据里的 G1 动作，平滑插值成连续的轨迹；在每个 PICO 采样时刻取 G1 姿态，把 GMR 的缩放和偏移反算回去得到人体点。
所以“策略应该拿到什么”是已知的：就是这条轨迹在对应时刻的值。输入不是真实的 PICO 数据。

每一拍、窗口里每一步都和真值比：
  参考误差    策略拿到的关节角 − 真实动作在“这一帧本该对应的时刻”的关节角（重定向误差 + 时间抖动 + 插值/外推误差）
  落后        策略当作“当前帧”的参考 − 真人此刻的姿态（由总延迟决定，动作越快越大）
"""
import argparse
import json
import sys
import time
import types
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools"))
from bench_chain import _stub_import_only_deps  # noqa: E402
from eval_robust_retarget import disturb, human_from_targets, rand_rot  # noqa: E402
from integration.sim2real.pico_gate import SampleGate  # noqa: E402
from integration.sim2real.g1_motor_limits import g1_joint_vel_limits  # noqa: E402
from integration.sim2real.robust_retarget import RobustRetarget, qmul  # noqa: E402
from verify_fast_retarget import load_clips, load_gmr  # noqa: E402

MS = 1_000_000
HEADSET_CLOCK_OFFSET = 777_000_000_000           # 头显时钟和电脑时钟差一个任意常数
# 定版的重定向设置，和发布程序 --robust-retarget enforce 的默认值一致：
# 输入闸门 + 上下半身分开的求解（solver="split"）+ 按关节的输出限速（宇树 URDF 的电机上限，手腕再压到 10 rad/s）
SETTLED = dict(gate="enforce", solver="split", joint_vel_limit=lambda names: g1_joint_vel_limits(names, wrist=10.0))
STOCK_SOLVE = dict(gate="enforce", solver="stock", joint_vel_limit=lambda names: g1_joint_vel_limits(names, wrist=10.0))   # 上一版定版：求解和原版相同
FASTIK = dict(gate="enforce", solver="fast", anchor_reg=3.0, limit_feedback=True)      # 之前的定版：快速求解 + 往上一帧拉
NEW_LINK = dict(future_steps=[-8, -4, -2, 0, 1, 2, 3], tolerance_s=0.015, late_extrap_s=0.012, publish="gate")
CONFIGS = {
    "new": dict(NEW_LINK, robust=SETTLED),
    "stock": dict(future_steps=[-8, -4, -2, 0, 1, 2, 3, 4], tolerance_s=0.040, late_extrap_s=0.0, publish="timer30", robust=None),
    # 以下只用于拆分各项改动的贡献
    "new_hold": dict(NEW_LINK, late_extrap_s=0.0, robust=SETTLED),          # 迟到时不外推（停在最新一帧）
    "new_stocksolve": dict(NEW_LINK, robust=STOCK_SOLVE),                   # 上一版定版：求解和原版相同
    "new_fastik": dict(NEW_LINK, robust=FASTIK),                            # 更早的定版：快速求解
    "new_fastik_hold": dict(NEW_LINK, late_extrap_s=0.0, robust=FASTIK),
}


class Truth:
    """把 (T, 36) 的 qpos 序列变成连续轨迹：位置和关节角用三次样条，根朝向用旋转样条。"""

    def __init__(self, q, fps, lo, hi):
        from scipy.interpolate import CubicSpline
        from scipy.spatial.transform import Rotation, RotationSpline
        t = np.arange(len(q)) / fps
        self.t_end = t[-1]
        self.lin = CubicSpline(t, np.concatenate([q[:, :3], q[:, 7:]], axis=1))
        self.rot = RotationSpline(t, Rotation.from_quat(q[:, 3:7], scalar_first=True))
        self.lo, self.hi = lo, hi

    def __call__(self, t):
        t = np.clip(np.atleast_1d(np.asarray(t, float)), 0.0, self.t_end)
        x = self.lin(t)
        quat = self.rot(t).as_quat(scalar_first=True)
        return np.concatenate([x[:, :3], quat, np.clip(x[:, 3:], self.lo, self.hi)], axis=1)


def pico_stream(duration_s, rng, period_ms=11.1, period_jit_ms=1.5, link_ms=4.0, link_jit_ms=3.0):
    n = int(duration_s * 1000 / period_ms)
    gaps = np.clip(rng.normal(period_ms, period_jit_ms, n), 0.5 * period_ms, 3 * period_ms)
    t_true = (np.cumsum(gaps) * MS).astype(np.int64)
    arrive = np.maximum.accumulate(t_true + ((link_ms + rng.exponential(link_jit_ms, n)) * MS).astype(np.int64))
    return t_true, arrive


def add_noise(Ph, Qh, rng, pos_m, rot_rad):
    Ph = Ph + rng.normal(0, pos_m, Ph.shape)
    Qh = Qh.copy()
    for t in range(Qh.shape[0]):
        for i in range(Qh.shape[1]):
            Qh[t, i] = qmul(rand_rot(rng, rng.normal(0, rot_rad)), Qh[t, i])
    return Ph, Qh


def quat_angle(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    d = np.minimum(np.linalg.norm(a - b, axis=-1), np.linalg.norm(a + b, axis=-1))
    return 2.0 * np.arcsin(np.clip(d / 2.0, 0.0, 1.0))


class Chain:
    def __init__(self, config, gmr_dir, sim2real_dir, oracle=False):
        import mujoco
        self.mj, self.cfg_name, self.c = mujoco, config, CONFIGS[config]
        self.oracle = oracle                                          # 对照：不做重定向，直接发布真值（检验这个工具本身的计时和对比）
        self.gmr = load_gmr(gmr_dir)
        self.helper = RobustRetarget(load_gmr(gmr_dir), gate="off")            # 只用来把 G1 姿态反算成人体点
        self.R = RobustRetarget(self.gmr, **self.c["robust"]) if self.c["robust"] else None
        m = self.gmr.model
        self.model, self.data = m, mujoco.MjData(m)
        self.bid = np.array([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, t.frame_name) for t in self.helper.tasks2])
        self.lo, self.hi = m.jnt_range[1:, 0].copy(), m.jnt_range[1:, 1].copy()
        sys.path.insert(0, str(Path(sim2real_dir).expanduser()))
        self.stubbed = _stub_import_only_deps()
        from sim2real.config.robots import get_robot_cfg
        import sim2real.rl_policy.utils.motion_buffer as mb
        self.mb, self.robot_cfg = mb, get_robot_cfg("g1")
        self.jn, self.bn = list(self.robot_cfg.joint_names), list(self.robot_cfg.body_names)
        ids = np.array([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) for n in self.bn])
        self.pub_ids, self.pub_have = ids, ids >= 0

    def human(self, q_seq):
        tp, tq = np.zeros((len(q_seq), len(self.bid), 3)), np.zeros((len(q_seq), len(self.bid), 4))
        for i, q in enumerate(q_seq):
            self.data.qpos[:] = q; self.mj.mj_kinematics(self.model, self.data)
            tp[i], tq[i] = self.data.xpos[self.bid], self.data.xquat[self.bid]
        return human_from_targets(self.helper, tp, tq)

    def payload(self, q, stamp_ns, seq, first):
        d = self.data
        d.qpos[:] = q; self.mj.mj_kinematics(self.model, d)
        pos = np.zeros((len(self.bn), 3), np.float32); quat = np.tile(np.array([1, 0, 0, 0], np.float32), (len(self.bn), 1))
        pos[self.pub_have] = d.xpos[self.pub_ids[self.pub_have]]; quat[self.pub_have] = d.xquat[self.pub_ids[self.pub_have]]
        return json.dumps({"publish_t_ns": int(stamp_ns), "smplx_t_ns": int(stamp_ns), "pico_recv_time_ns": int(stamp_ns), "paused": False,
                           "motion_first_frame": bool(first), "joint_names": self.jn, "body_names": self.bn,
                           "joint_pos": np.asarray(q[7:7 + len(self.jn)], np.float32).tolist(), "body_pos_w": pos.tolist(),
                           "body_quat_w": quat.tolist(), "qpos": np.asarray(q, np.float32).tolist(), "seq": int(seq)})

    def publish(self, truth, t_true, arrive, Ph, Qh, send_ms=0.5):
        """发布端。返回 [(策略端收到的时刻, JSON, 内容对应的真实采样时刻)] 和每帧求解耗时（毫秒）。"""
        names = self.helper.names
        q0 = truth(t_true[0] * 1e-9)[0]
        self.gmr.configuration.update(q0)
        if self.R is not None:
            self.R.reset()
        out, solve_ms = [], []

        def solve(j, stamp_ns):
            if self.oracle:
                solve_ms.append(0.6)
                return truth(t_true[j] * 1e-9)[0], 0.6
            h = {n: (Ph[j, i].copy(), Qh[j, i].copy()) for i, n in enumerate(names)}
            a = time.perf_counter()
            q = self.R.retarget(h, t_ns=int(stamp_ns)) if self.R is not None else self.gmr.retarget(h)
            ms = (time.perf_counter() - a) * 1e3
            solve_ms.append(ms)
            return np.array(q, np.float64), ms

        if self.c["publish"] == "gate":                               # 高频轮询，新样本才求解并发布，时间戳来自头显
            gate, step = SampleGate("pico"), int(1e9 / 500)
            for t in range(int(arrive[0]), int(arrive[-1]), step):
                j = int(np.searchsorted(arrive, t, side="right")) - 1
                raw = int(t_true[j]) + HEADSET_CLOCK_OFFSET
                if j >= 0 and gate.maybe_new(raw):
                    s = gate.update(raw, t, pose=np.array([j]))
                    if s is not None:
                        q, ms = solve(j, s)
                        out.append((t + int((ms + send_ms) * MS), self.payload(q, s, len(out), not out), int(t_true[j])))
        else:                                                         # 原版：30 Hz 定时取最新一帧，时间戳是读取时刻
            step = int(1e9 / 30)
            for t in range(int(arrive[0]) + step, int(arrive[-1]), step):
                j = int(np.searchsorted(arrive, t, side="right")) - 1
                q, ms = solve(j, t)
                out.append((t + int((ms + send_ms) * MS), self.payload(q, t, len(out), not out), int(t_true[j])))
        return out, np.asarray(solve_ms)

    def receive(self, truth, packets, warmup_s=1.5):
        """策略端：每 20 ms 一拍，先收这一拍之前到的包，再取窗口。返回各项统计。"""
        mb, c = self.mb, self.c
        now = [0]
        real_time = time
        mb.time = types.SimpleNamespace(time_ns=lambda: now[0], sleep=real_time.sleep, monotonic=real_time.monotonic, perf_counter=real_time.perf_counter)
        try:
            kw = dict(motion_zmq_connect=None, dt_s=0.02, tolerance_s=c["tolerance_s"])
            if c["late_extrap_s"] > 0:
                kw["late_extrap_s"] = c["late_extrap_s"]
            buf = mb.RealtimeMotionBuffer(self.robot_cfg, c["future_steps"], **kw)
            append = getattr(buf, "_RealtimeMotionBuffer__append_payload")
            steps = np.asarray(c["future_steps"])
            tol_ns, ext_ns, delay_ns = int(c["tolerance_s"] * 1e9), int(c["late_extrap_s"] * 1e9), int(round(buf.delay_s * 1e9))
            recv = np.array([p[0] for p in packets])
            k, offs, ticks, got_j, got_rp, got_rq, late, stall = 0, [], [], [], [], [], [], []
            T0 = int(recv[0]) + int(warmup_s * 1e9)
            for T in range(T0, int(recv[-1]), 20 * MS):
                while k < len(packets) and recv[k] <= T:
                    now[0] = int(recv[k]); append(packets[k][1], recv_time_ns=int(recv[k]))
                    latest = buf.latest_timestamp_ns
                    if latest is not None:
                        offs.append(int(latest) - packets[k][2])       # 这一帧在策略端的时间戳 − 它内容的真实采样时刻
                    k += 1
                now[0] = T
                o = buf.get_obs()
                latest = buf.latest_timestamp_ns
                late.append(T - tol_ns >= latest); stall.append(T - tol_ns - ext_ns > latest)
                ticks.append(T)
                got_j.append(o.joint_pos[0].copy())
                got_rp.append(o.body_pos_w[0, :, buf._root_body_idx].copy()); got_rq.append(o.body_quat_w[0, :, buf._root_body_idx].copy())
            seg = dict(yaw_offset_quat_wxyz=buf._segment_yaw_offset_quat, src_root_pos_no_z=buf._segment_src_root_pos_no_z,
                       dst_root_pos_no_z=buf._segment_dst_root_pos_no_z)
        finally:
            mb.time = real_time
        ticks = np.asarray(ticks); got_j = np.asarray(got_j); got_rp = np.asarray(got_rp); got_rq = np.asarray(got_rq)
        offset = float(np.median(offs[len(offs) // 10:]))               # 策略端时间轴相对真实时间轴的固定偏移（纳秒）
        nj = len(self.jn)
        err, rp_err, rq_err = np.zeros(got_j.shape), np.zeros(got_rp.shape[:2]), np.zeros(got_rp.shape[:2])
        for i, s in enumerate(steps):
            tq = truth((ticks - delay_ns + s * 20 * MS - offset) * 1e-9)
            err[:, i] = got_j[:, i] - tq[:, 7:7 + nj]
            tp, tr = mb._transform_body_pose_by_xy_yaw(tq[:, :3], tq[:, 3:7], **seg)
            rp_err[:, i] = np.linalg.norm(got_rp[:, i] - tp, axis=-1); rq_err[:, i] = quat_angle(got_rq[:, i], tr)
        cur = int(np.flatnonzero(steps == 0)[0])
        lag = got_j[:, cur] - truth(ticks * 1e-9)[:, 7:7 + nj]          # 当前帧参考 − 真人此刻
        return dict(err=np.degrees(err), root_pos_mm=1e3 * rp_err, root_rot_deg=np.degrees(rq_err), lag=np.degrees(lag),
                    late=np.asarray(late), stall=np.asarray(stall), delay_ms=(delay_ns + offset) / MS, steps=steps, cur=cur,
                    rate_hz=1e9 * (len(packets) - 1) / (recv[-1] - recv[0]))


def summarize(res_list, solve_ms):
    cat = lambda key: np.concatenate([r[key] for r in res_list])
    err, lag = cat("err"), cat("lag")
    steps, cur = res_list[0]["steps"], res_list[0]["cur"]
    rough = np.concatenate([np.abs(np.diff(r["err"][:, -1], axis=0)) for r in res_list])     # 最远一步：相邻两拍误差的变化
    stat = lambda x: dict(rms=float(np.sqrt(np.mean(x ** 2))), p99=float(np.percentile(np.abs(x), 99)), max=float(np.abs(x).max()))
    return dict(
        publish_hz=float(np.mean([r["rate_hz"] for r in res_list])), solve_ms_mean=float(solve_ms.mean()), solve_ms_p99=float(np.percentile(solve_ms, 99)),
        delay_ms=float(np.mean([r["delay_ms"] for r in res_list])), late_pct=float(100 * cat("late").mean()), stall_pct=float(100 * cat("stall").mean()),
        ticks=int(err.shape[0]), far_step=int(steps[-1]),
        err_current=stat(err[:, cur]), err_far=stat(err[:, -1]), err_all=stat(err),
        err_per_step={int(s): float(np.sqrt(np.mean(err[:, i] ** 2))) for i, s in enumerate(steps)},
        rough_far=dict(rms=float(np.sqrt(np.mean(rough ** 2))), max=float(rough.max())),
        root_pos_mm_far=stat(cat("root_pos_mm")[:, -1]), root_rot_deg_far=stat(cat("root_rot_deg")[:, -1]),
        lag=stat(lag),
    )


KINDS = ("clean", "noise_light", "noise", "spike", "flip", "dropout")


def main(argv=None, printer=print):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", choices=list(CONFIGS), required=True)
    ap.add_argument("--sim2real_dir", required=True); ap.add_argument("--gmr_dir", default=None)
    ap.add_argument("--motion", required=True, help="G1 动作：pico_record 的 .h5，或 any4hdmi 数据集目录")
    ap.add_argument("--clips", default="0,1,2"); ap.add_argument("--seconds", type=float, default=40.0)
    ap.add_argument("--kinds", default=",".join(KINDS)); ap.add_argument("--link_jit_ms", type=float, default=3.0)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--json", default=None, help="把结果写到这个文件")
    ap.add_argument("--anchor", type=float, default=None, help="只对 new_fastik：覆盖“往上一帧拉”的权重")
    ap.add_argument("--oracle", action="store_true", help="对照：发布端直接发真值，不做重定向。误差应接近 0，否则是这个工具的计时有问题")
    a = ap.parse_args(argv)
    if a.anchor is not None:
        assert CONFIGS[a.config]["robust"] is not None, "--anchor 只对 new_fastik 有意义"
        CONFIGS[a.config]["robust"] = dict(CONFIGS[a.config]["robust"], anchor_reg=a.anchor)
    chain = Chain(a.config, a.gmr_dir, a.sim2real_dir, oracle=a.oracle)
    clips = load_clips(a.motion)
    out = {}
    for kind in a.kinds.split(","):
        res_list, solve_all = [], []
        for ci in [int(x) for x in a.clips.split(",")]:
            _, q, fps = clips[ci]
            q = q[: int(a.seconds * fps) + 1]
            truth = Truth(q, fps, chain.lo, chain.hi)
            rng = np.random.default_rng(a.seed + 1000 * ci)           # 两种配置用同一组随机数：同样的采样时刻、同样的坏数据
            t_true, arrive = pico_stream(truth.t_end - 0.2, rng, link_jit_ms=a.link_jit_ms)
            Ph, Qh = chain.human(truth(t_true * 1e-9))
            if kind == "noise_light":
                Ph, Qh = add_noise(Ph, Qh, rng, 0.002, np.radians(0.7))
            elif kind != "clean":
                Ph, Qh, _ = disturb(kind, Ph, Qh, rng, chain.helper.root)
            packets, solve_ms = chain.publish(truth, t_true, arrive, Ph, Qh)
            res_list.append(chain.receive(truth, packets)); solve_all.append(solve_ms)
        s = summarize(res_list, np.concatenate(solve_all))
        out[kind] = s
        printer(f"[{a.config}] {kind:11s} publish {s['publish_hz']:5.1f} Hz, solve {s['solve_ms_mean']:.2f} ms (p99 {s['solve_ms_p99']:.2f}), "
                f"delay {s['delay_ms']:6.1f} ms, late {s['late_pct']:5.2f}% stall {s['stall_pct']:5.2f}% | "
                f"error deg: current rms {s['err_current']['rms']:.3f} p99 {s['err_current']['p99']:.2f} max {s['err_current']['max']:.1f}; "
                f"step +{s['far_step']} rms {s['err_far']['rms']:.3f} p99 {s['err_far']['p99']:.2f} max {s['err_far']['max']:.1f} | "
                f"lag rms {s['lag']['rms']:.2f} deg")
    if chain.stubbed:
        printer(f"(import-only placeholders used for: {', '.join(chain.stubbed)})")
    if a.json:
        Path(a.json).write_text(json.dumps(dict(config=a.config, oracle=a.oracle, link_jit_ms=a.link_jit_ms, clips=a.clips, seconds=a.seconds, results=out)))
    return out


if __name__ == "__main__":
    main()
