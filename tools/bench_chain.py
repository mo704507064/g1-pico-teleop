"""在本机上实际运行 MimicLite 部署链路里能脱离硬件运行的各个环节，测每个环节单次处理要多久。

    python tools/bench_chain.py --sim2real_dir /path/to/sim2real --gmr_dir /path/to/GMR/general_motion_retargeting \
        --motion shard_000.h5 [--onnx /path/to/policy.onnx]

测的环节（都是 sim2real / GMR 的原代码，本脚本只负责喂数据和计时）：
  1. GMR 重定向：gmr.retarget()，含它自己的目标准备
  2. 组装要发布的一帧（各连杆位姿）并序列化成 JSON
  3. ZMQ 发送（本机回环；真实链路里还要加上网络传输）
  4. 机器人侧缓冲区收一帧：解析 JSON 并存入（RealtimeMotionBuffer）
  5. 机器人侧缓冲区取参考：get_obs()，按时间插值出策略要的各帧
  6. 策略网络推理：给了 --onnx 就测真实模型；没给就测一个同样层宽（3 层 512）的替身网络，只能当量级参考
没法在这里测的：PICO 头显内部的姿态估计、头显到电脑的传输、策略的观测拼装、电机和机器人的响应。
"""
import argparse
import json
import os
import sys
import time
import types
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify_fast_retarget import load_clips, load_gmr  # noqa: E402


def stats(x, unit="ms"):
    x = np.asarray(x, np.float64)
    return f"mean {x.mean():7.3f}   p50 {np.percentile(x, 50):7.3f}   p99 {np.percentile(x, 99):7.3f}   max {x.max():7.3f} {unit}   (n={len(x)})"


def _stub_import_only_deps():
    """RealtimeMotionBuffer 所在的模块在导入时需要 mjhub、any4hdmi、torch，但收帧和取参考的代码只用 numpy。
    本机没装这三个包时放入空壳，只为让导入通过。返回放了空壳的包名。"""
    stubbed = []
    try:
        import mjhub  # noqa: F401
    except ImportError:
        m = types.ModuleType("mjhub")

        class _Ref(str):
            pass
        m.AssetReference = m.MjcfReference = _Ref
        m.resolve_asset_reference = m.resolve_mjcf_reference = lambda ref, *a, **k: (_ for _ in ()).throw(FileNotFoundError(ref))
        sys.modules["mjhub"] = m; stubbed.append("mjhub")
        # H2 的配置在导入时就要解析它的模型文件（要联网下载）；这里只用 G1，放一个空壳跳过
        h2 = types.ModuleType("sim2real.config.robots.h2"); h2.H2_CFG = types.SimpleNamespace(name="h2")
        sys.modules["sim2real.config.robots.h2"] = h2
    try:
        import any4hdmi  # noqa: F401
    except ImportError:
        a = types.ModuleType("any4hdmi"); a.BaseDataset = object; a.load_any4hdmi_dataset = None
        d = types.ModuleType("any4hdmi.dataset"); dl = types.ModuleType("any4hdmi.dataset.loading"); dl.resolve_input_paths = None
        u = types.ModuleType("any4hdmi.utils"); um = types.ModuleType("any4hdmi.utils.mjcf"); um.resolve_mjcf_path = None
        for name, mod in (("any4hdmi", a), ("any4hdmi.dataset", d), ("any4hdmi.dataset.loading", dl), ("any4hdmi.utils", u), ("any4hdmi.utils.mjcf", um)):
            sys.modules[name] = mod
        stubbed.append("any4hdmi")
    try:
        import torch  # noqa: F401
    except ImportError:
        sys.modules["torch"] = types.ModuleType("torch"); stubbed.append("torch")
    return stubbed


def bench_gmr(gmr, seq):
    import mujoco
    m, d = gmr.model, mujoco.MjData(gmr.model)
    bid = {hn: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, t.frame_name) for hn, t in gmr.human_body_to_task2.items()}

    def human(q):
        d.qpos[:] = q; mujoco.mj_kinematics(m, d)
        return {hn: (d.xpos[b].copy(), d.xquat[b].copy()) for hn, b in bid.items()}
    frames = [human(q) for q in seq]
    gmr.configuration.update(seq[0])
    for h in frames[:20]:
        gmr.retarget(h)
    t, out = [], []
    for h in frames:
        t0 = time.perf_counter(); q = gmr.retarget(h); t.append((time.perf_counter() - t0) * 1e3)
        out.append(np.asarray(q, np.float64).copy())
    return np.array(t), np.stack(out)


def bench_payload(cfg, model, qpos_seq, period_ns, t0_ns):
    """按发布端 _build_payload 的字段组装并序列化。返回 (组装耗时, 序列化耗时, JSON 字符串列表)。"""
    import mujoco
    d = mujoco.MjData(model)
    names = list(cfg.body_names)
    ids = np.array([mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, n) for n in names])
    have = ids >= 0
    jn = list(cfg.joint_names)
    t_build, t_dump, raws = [], [], []
    for k, q in enumerate(qpos_seq):
        ts = t0_ns + k * period_ns
        t0 = time.perf_counter()
        d.qpos[:] = q; mujoco.mj_kinematics(model, d)
        pos = np.zeros((len(names), 3), np.float32); quat = np.tile(np.array([1, 0, 0, 0], np.float32), (len(names), 1))
        pos[have] = d.xpos[ids[have]]; quat[have] = d.xquat[ids[have]]
        payload = {"publish_t_ns": int(ts), "smplx_t_ns": int(ts), "pico_recv_time_ns": int(ts), "paused": False, "motion_first_frame": k == 0,
                   "joint_names": jn, "body_names": names, "joint_pos": np.asarray(q[7:7 + len(jn)], np.float32).tolist(),
                   "body_pos_w": pos.tolist(), "body_quat_w": quat.tolist(), "qpos": np.asarray(q, np.float32).tolist(), "seq": k}
        t1 = time.perf_counter()
        raw = json.dumps(payload)
        t2 = time.perf_counter()
        t_build.append((t1 - t0) * 1e3); t_dump.append((t2 - t1) * 1e3); raws.append(raw)
    return np.array(t_build), np.array(t_dump), raws, int(have.sum()), len(names)


def bench_zmq(raws, n=500):
    import zmq
    ctx = zmq.Context.instance()
    pub = ctx.socket(zmq.PUB); port = pub.bind_to_random_port("tcp://127.0.0.1")
    sub = ctx.socket(zmq.SUB); sub.setsockopt(zmq.SUBSCRIBE, b""); sub.connect(f"tcp://127.0.0.1:{port}")
    time.sleep(0.3)
    t_send, t_trip = [], []
    for k in range(n):
        raw = raws[k % len(raws)]
        t0 = time.perf_counter(); pub.send_string(raw); t1 = time.perf_counter()
        sub.recv_string(); t2 = time.perf_counter()
        t_send.append((t1 - t0) * 1e3); t_trip.append((t2 - t0) * 1e3)
    pub.close(0); sub.close(0)
    return np.array(t_send), np.array(t_trip)


def bench_buffer(mb, cfg, future_steps, raws, period_ns, t0_ns, tol_s=0.04, transit_ns=5_000_000, rl_dt_ns=20_000_000):
    """按真实的时间关系回放：发布端每 period_ns 发一帧，机器人侧每 20 ms 取一次参考。时钟用假的，耗时是真的。"""
    now = [t0_ns]
    real_time = time
    mb.time = types.SimpleNamespace(time_ns=lambda: now[0], sleep=real_time.sleep, monotonic=real_time.monotonic, perf_counter=real_time.perf_counter)
    try:
        buf = mb.RealtimeMotionBuffer(cfg, future_steps, motion_zmq_connect=None, dt_s=rl_dt_ns / 1e9, tolerance_s=tol_s)
        append = getattr(buf, "_RealtimeMotionBuffer__append_payload")
        t_app, t_get, starved, k = [], [], 0, 0
        n_ticks = int((len(raws) * period_ns) // rl_dt_ns) - 30
        for j in range(n_ticks):
            T = t0_ns + 500_000_000 + j * rl_dt_ns
            while k < len(raws) and t0_ns + k * period_ns + transit_ns <= T:
                now[0] = t0_ns + k * period_ns + transit_ns
                t0 = real_time.perf_counter(); append(raws[k], recv_time_ns=now[0]); t_app.append((real_time.perf_counter() - t0) * 1e3)
                k += 1
            now[0] = T
            t0 = real_time.perf_counter(); obs = buf.get_obs(); t_get.append((real_time.perf_counter() - t0) * 1e3)
            latest = buf.latest_timestamp_ns
            latest = latest() if callable(latest) else latest
            if latest is None or latest < T - int(tol_s * 1e9):
                starved += 1
        return np.array(t_app), np.array(t_get), starved / max(n_ticks, 1), buf.delay_s, obs.joint_pos.shape
    finally:
        mb.time = real_time


def _standin_onnx(path, in_dim, hidden=(512, 512, 512), out_dim=29, seed=0):
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    rng = np.random.default_rng(seed)
    dims = [in_dim, *hidden, out_dim]
    nodes, inits, x = [], [], "obs"
    for i in range(len(dims) - 1):
        W = (rng.standard_normal((dims[i + 1], dims[i])) / np.sqrt(dims[i])).astype(np.float32)
        inits += [numpy_helper.from_array(W, f"W{i}"), numpy_helper.from_array(np.zeros(dims[i + 1], np.float32), f"b{i}")]
        y = f"h{i}" if i < len(dims) - 2 else "action"
        nodes.append(helper.make_node("Gemm", [x, f"W{i}", f"b{i}"], [y if i == len(dims) - 2 else f"z{i}"], transB=1))
        if i < len(dims) - 2:
            nodes.append(helper.make_node("Elu", [f"z{i}"], [y]))
        x = y
    g = helper.make_graph(nodes, "standin", [helper.make_tensor_value_info("obs", TensorProto.FLOAT, [1, in_dim])],
                          [helper.make_tensor_value_info("action", TensorProto.FLOAT, [1, out_dim])], inits)
    model = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9          # 让旧一些的 onnxruntime 也能加载
    onnx.save(model, path)


def bench_policy(onnx_path, n=2000):
    import onnxruntime as ort
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    feeds, desc = {}, []
    for inp in sess.get_inputs():
        shape = [s if isinstance(s, int) and s > 0 else 1 for s in inp.shape]
        dtype = {"tensor(float)": np.float32, "tensor(double)": np.float64, "tensor(int64)": np.int64, "tensor(bool)": np.bool_}.get(inp.type, np.float32)
        feeds[inp.name] = np.random.default_rng(0).standard_normal(shape).astype(dtype) if dtype in (np.float32, np.float64) else np.zeros(shape, dtype)
        desc.append(f"{inp.name}{shape}")
    for _ in range(50):
        sess.run(None, feeds)
    t = []
    for _ in range(n):
        t0 = time.perf_counter(); sess.run(None, feeds); t.append((time.perf_counter() - t0) * 1e3)
    return np.array(t), desc


def cpu_name():
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return "unknown"


def main(argv=None, printer=print):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim2real_dir", required=True); ap.add_argument("--gmr_dir", default=None); ap.add_argument("--motion", required=True)
    ap.add_argument("--onnx", default=None, help="真实策略模型；不给就用替身网络")
    ap.add_argument("--frames", type=int, default=1500); ap.add_argument("--clip", type=int, default=2)
    a = ap.parse_args(argv)
    p = printer
    p(f"CPU: {cpu_name()} | cores: {os.cpu_count()}")
    seq = load_clips(a.motion)[a.clip][1][: a.frames]
    gmr = load_gmr(a.gmr_dir)

    t_gmr, qpos = bench_gmr(gmr, seq)
    p(f"\n1. GMR retarget(), all inclusive            {stats(t_gmr)}")

    sys.path.insert(0, str(Path(a.sim2real_dir).expanduser()))
    stubbed = _stub_import_only_deps()
    from sim2real.config.robots import get_robot_cfg
    import sim2real.rl_policy.utils.motion_buffer as mb
    cfg = get_robot_cfg("g1")
    T0 = 1_700_000_000_000_000_000
    t_build, t_dump, raws30, n_have, n_bodies = bench_payload(cfg, gmr.model, qpos, int(1e9 / 30), T0)
    p(f"2a. build one frame (FK + lists)            {stats(t_build)}")
    p(f"2b. json.dumps                              {stats(t_dump)}      message size {len(raws30[0]) / 1024:.1f} kB, {len(cfg.joint_names)} joints, {n_bodies} bodies ({n_have} found in the model)")
    t_send, t_trip = bench_zmq(raws30)
    p(f"3a. zmq send                                {stats(t_send)}")
    p(f"3b. zmq send -> receive on the same machine {stats(t_trip)}")

    _, _, raws90, _, _ = bench_payload(cfg, gmr.model, qpos, int(1e9 / 90), T0)
    for label, fs, raws, per in (("v1.1 window [-8,-4,-2,0,1,2,3,4], 30 Hz publish", [-8, -4, -2, 0, 1, 2, 3, 4], raws30, int(1e9 / 30)),
                                 ("v1.1 window, 90 Hz publish", [-8, -4, -2, 0, 1, 2, 3, 4], raws90, int(1e9 / 90)),
                                 ("f0 window [-8,-4,-2,0], 90 Hz publish", [-8, -4, -2, 0], raws90, int(1e9 / 90))):
        t_app, t_get, starved, delay_s, shape = bench_buffer(mb, cfg, fs, raws, per, T0)
        p(f"\n   robot-side buffer, {label}: fixed delay {delay_s * 1000:.0f} ms, ticks without fresh enough data {100 * starved:.2f}%")
        p(f"4. receive one frame (parse JSON + store)   {stats(t_app)}")
        p(f"5. get_obs() (interpolate {shape[1]} frames)        {stats(t_get)}")

    p("")
    if a.onnx:
        t_pol, desc = bench_policy(a.onnx)
        p(f"6. policy inference, real model             {stats(t_pol)}      inputs {desc}")
    else:
        tmp = os.path.join(os.environ.get("TMPDIR", "/tmp"), "standin_policy.onnx")
        for in_dim in (500, 2000):
            _standin_onnx(tmp, in_dim)
            t_pol, _ = bench_policy(tmp)
            p(f"6. policy inference, STAND-IN 3x512 MLP, {in_dim:4d} inputs   {stats(t_pol)}")
    if stubbed:
        p(f"\n(import-only placeholders used for: {', '.join(stubbed)})")


if __name__ == "__main__":
    main()
