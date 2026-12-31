"""发布端 90 Hz 链路：新样本判定、时间戳、主循环节奏、策略端的年龄统计、离线求标签。"""
import json

import numpy as np

from integration.sim2real.age_monitor import AgeMonitor
from integration.sim2real.pico_gate import SampleGate, read_body_consistent
from integration.sim2real.publish_loop import run_fast_publish


def _pico_stream(n, seed=0, period_ms=11.1, period_jit_ms=1.5, latency_ms=(4.0, 3.0), clock_offset_ns=777_000_000_000):
    """模拟头显：采样间隔约 11 ms 带波动；每帧到达电脑的耗时 = 固定值 + 指数分布的抖动。
    返回 (头显时间戳, 到达电脑的本机时刻, 真实采样时刻（本机时钟）)，单位 ns。"""
    rng = np.random.default_rng(seed)
    gaps = np.clip(rng.normal(period_ms, period_jit_ms, n), 6.0, 30.0)
    t_true = (np.cumsum(gaps) * 1e6).astype(np.int64) + 5_000_000_000
    lat = ((latency_ms[0] + rng.exponential(latency_ms[1], n)) * 1e6).astype(np.int64)
    arrive = np.maximum.accumulate(t_true + lat)                       # 到达顺序不乱
    return t_true + clock_offset_ns, arrive, t_true


def _poll(gate, raw, arrive, poll_ns=2_000_000):
    """按固定间隔轮询“最新一帧”，返回 [(样本序号, 读取时刻, 发布的时间戳)]。"""
    out, k = [], -1
    t = arrive[0]
    while t < arrive[-1] + poll_ns:
        j = int(np.searchsorted(arrive, t, side="right")) - 1          # 此刻 SDK 里的最新一帧
        if j >= 0 and gate.maybe_new(int(raw[j])):
            stamp = gate.update(int(raw[j]), int(t), pose=np.array([j], np.float32))
            if stamp is not None:
                out.append((j, int(t), stamp)); k = j
        t += poll_ns
    return out


def test_gate_dedupes_and_uses_headset_clock():
    raw, arrive, t_true = _pico_stream(3000)
    gate = SampleGate("pico")
    out = _poll(gate, raw, arrive)
    idx = np.array([o[0] for o in out]); recv = np.array([o[1] for o in out]); stamp = np.array([o[2] for o in out])
    assert len(np.unique(idx)) == len(idx)                              # 每个样本最多发布一次
    assert len(idx) > 0.97 * 3000                                       # 轮询间隔 2 ms，几乎不漏
    assert np.all(np.diff(stamp) > 0) and gate.mode == "pico" and not gate.fell_back
    s = slice(100, None)                                                # 检查期之后
    err_pico = (stamp[s] - t_true[idx[s]]) * 1e-6                       # 发布的时间戳相对真实采样时刻的偏差
    err_recv = (recv[s] - t_true[idx[s]]) * 1e-6
    assert err_pico.std() < 0.05                                        # 头显时间戳：只剩一个固定偏移
    assert err_recv.std() > 1.5                                         # 读取时刻：带着链路抖动和轮询间隔
    assert 3.5 < err_pico.mean() < 6.5                                  # 固定偏移 ≈ 最小链路耗时（4 ms）加轮询


def test_gate_falls_back_when_headset_stamp_is_unusable():
    raw, arrive, _ = _pico_stream(600)
    for bad in (raw // 1000, np.zeros_like(raw)):                       # 单位不对（走得慢 1000 倍）；始终为 0
        gate = SampleGate("pico")
        out = _poll(gate, bad, arrive)
        stamp = np.array([o[2] for o in out]); recv = np.array([o[1] for o in out])
        assert gate.mode == "recv" and len(out) > 500
        assert np.all(np.diff(stamp) > 0) and np.array_equal(stamp, recv)   # 全程用读取时刻，没有错误的时间戳发出去
    gate = SampleGate("recv")
    out = _poll(gate, raw, arrive)
    assert gate.mode == "recv" and all(o[1] == o[2] for o in out)


def test_gate_recovers_from_clock_jump_and_stays_monotonic():
    raw, arrive, t_true = _pico_stream(1200)
    raw = raw.copy(); raw[600:] -= 50_000_000_000                       # 头显重启：时间戳往回跳 50 s
    gate = SampleGate("pico")
    out = _poll(gate, raw, arrive)
    idx = np.array([o[0] for o in out]); stamp = np.array([o[2] for o in out])
    assert np.all(np.diff(stamp) > 0) and gate.n_restart == 1 and gate.mode == "pico"
    assert np.abs((stamp - t_true[idx]) * 1e-6).max() < 40             # 跳变前后发布的时间戳都在真实时刻附近
    late = idx > 700
    assert ((stamp[late] - t_true[idx[late]]) * 1e-6).std() < 0.05      # 重新对齐后又恢复成只差固定偏移


class _RacyStreamer:
    """读位姿和读时间戳之间可能插进新的一帧：返回的位姿属于第 k 帧，时间戳却是第 k + 1 帧的。"""

    def __init__(self, race_on_calls):
        self.k, self.calls, self.race = 10, 0, set(race_on_calls)

    def get_raw_body_data(self):
        self.calls += 1
        pose = np.full((24, 7), float(self.k), np.float32)
        if self.calls in self.race:
            self.k += 1                                                 # 读完位姿后来了新帧
        return pose, None, None, None, 1000 + self.k


def test_consistent_read():
    s = _RacyStreamer(race_on_calls=[1])
    pose, *_, ts = read_body_consistent(s)
    assert pose[0, 0] == ts - 1000 == 11                                # 位姿和时间戳属于同一帧
    s = _RacyStreamer(race_on_calls=[])
    pose, *_, ts = read_body_consistent(s)
    assert pose[0, 0] == ts - 1000 == 10 and s.calls == 2
    none = type("S", (), {"get_raw_body_data": lambda self: (None, None, None, None, None)})()
    assert read_body_consistent(none)[0] is None


class _FakeSock:
    def __init__(self):
        self.msgs = []

    def send_string(self, s, flags=0):
        self.msgs.append(json.loads(s))


class _FakeWorker:
    """模拟打过补丁的发布对象：没有新样本时 sample_and_retarget() 返回 None。时间由外面的假时钟推进。"""

    def __init__(self, clock, arrive_s, paused_until=0.0):
        self.clock, self.arrive, self.last, self.paused_until = clock, arrive_s, -1, paused_until
        self.calls = 0

    @property
    def paused(self):
        return self.clock() < self.paused_until

    def sample_and_retarget(self):
        self.calls += 1
        if self.paused:
            return {"paused": True}
        j = int(np.searchsorted(self.arrive, self.clock(), side="right")) - 1
        if j <= self.last:
            return None
        self.last = j
        return {"paused": False, "k": j}


def test_publish_loop_rates():
    raw, arrive, _ = _pico_stream(900)
    arrive_s = (arrive - arrive[0]) * 1e-9 + 1.0                        # 第 1 秒起有数据，之前处于暂停
    now = {"t": 0.0}
    clock = lambda: now["t"]
    def sleep(dt):
        now["t"] += dt
    worker = _FakeWorker(clock, arrive_s, paused_until=1.0)
    sock, views, logs = _FakeSock(), [], []
    viewer = type("V", (), {"render_payload": lambda self, p: views.append(p)})()
    orig = worker.sample_and_retarget
    def timed():
        now["t"] += 0.0004                                              # 每次调用耗时 0.4 ms
        return orig()
    worker.sample_and_retarget = timed
    T = arrive_s[-1] + 0.05
    n_iter = 0
    while now["t"] < T:
        run_fast_publish(worker, sock, viewer, clock=clock, sleep=sleep, max_iters=1, printer=None)
        n_iter += 1
    paused = [m for m in sock.msgs if m["paused"]]
    live = [m["k"] for m in sock.msgs if not m["paused"]]
    assert 45 <= len(paused) <= 52                                      # 暂停的 1 秒里按 50 Hz 发
    assert len(set(live)) == len(live) and len(live) > 0.95 * 900       # 运行中：每个新样本发一次；两帧挤在一个轮询间隔里到达时只能取到后一帧
    dur = arrive_s[-1] - 1.0
    assert 80 < len(live) / dur < 95                                    # 实际发布约 90 Hz
    # 单独检查可视化的节流和序号：连续跑一段
    now["t"] = 0.0
    worker2 = _FakeWorker(clock, arrive_s - 1.0)
    orig2 = worker2.sample_and_retarget
    worker2.sample_and_retarget = lambda: (sleep(0.0004), orig2())[1]
    sock2, views2 = _FakeSock(), []
    viewer2 = type("V", (), {"render_payload": lambda self, p: views2.append(p)})()
    n = run_fast_publish(worker2, sock2, viewer2, clock=clock, sleep=sleep, max_iters=4000, printer=logs.append, stats_every_s=2.0)
    assert [m["seq"] for m in sock2.msgs] == list(range(n))
    assert 10 <= len(views2) / now["t"] <= 16                           # 可视化最多 15 Hz
    assert logs and "Hz" in logs[0]


def test_age_monitor_suggests_tolerance():
    """模拟 90 Hz 带抖动的到达 + 50 Hz 的策略节拍：建议的容错应让“取不到帧”的比例降到千分之二以下。"""
    raw, arrive, t_true = _pico_stream(20000, seed=3)
    gate = SampleGate("pico")
    out = _poll(gate, raw, arrive)
    recv = np.array([o[1] for o in out]); stamp = np.array([o[2] for o in out])
    ticks = np.arange(recv[200], recv[-1], 20_000_000)

    def run(tol_s):
        mon = AgeMonitor(tol_s, printer=None)
        for t in ticks:
            j = int(np.searchsorted(recv, t, side="right")) - 1          # 此刻已经收到的最新一包
            mon.update(int(t), int(stamp[j]))
        return mon.stats()

    s40 = run(0.040)
    assert s40["late_ratio"] < 1e-3 and s40["suggested_ms"] < 40        # 90 Hz 时 40 ms 有富余，建议值更小
    s_new = run(s40["suggested_ms"] * 1e-3)
    assert s_new["late_ratio"] < 2e-3
    s8 = run(0.008)
    assert s8["late_ratio"] > 0.2                                       # 容错小于一个周期：大量节拍取不到帧


def test_input_recorder_and_offline_label(tmp_path, monkeypatch):
    from pico2g1.clock import set_sample_time_ns
    from pico2g1.label import label_dir
    from pico2g1.runtime import InputRecorder

    class Cfg:
        def __init__(self):
            self.data = type("D", (), {})(); self.data.qpos = np.zeros(36)

    from pico2g1.features import PICO_NAMES

    class FakeGMR:
        """假求解器：每次 retarget 向目标靠近一半，所以需要多次迭代才收敛（模拟逐帧迭代的 IK）。"""
        def __init__(self):
            self.configuration, self.n_update = Cfg(), 0
        def _target(self, human):
            return np.concatenate([human["Pelvis"][0], human["Pelvis"][1], np.full(29, human["Head"][0][0])])
        def retarget(self, human, offset_to_ground=False):
            self.configuration.data.qpos[:] += 0.5 * (self._target(human) - self.configuration.data.qpos)
        def update_targets(self, human, offset_to_ground=False):
            self.n_update += 1

    rec = InputRecorder(FakeGMR(), str(tmp_path / "rec"), chunk=150)
    rng = np.random.default_rng(0)
    t = 1_000_000_000
    frames = []
    for i in range(400):
        t += 11_000_000 if i != 200 else 2_000_000_000                  # 中间断了 2 秒
        set_sample_time_ns(t)
        human = {n: [rng.normal(0, 1, 3), np.array([1.0, 0, 0, 0])] for n in PICO_NAMES}
        human["Head"][0][:] = np.sin(i * 0.05)
        rec.update_targets(human)
        rec.update_targets(human)                                       # 同一个样本调两次只录一次
        frames.append(human)
    rec.flush()
    monkeypatch.setattr("pico2g1.clock._state", {"ns": None})
    n = label_dir(FakeGMR(), str(tmp_path / "rec"), str(tmp_path / "pairs"), repeat_first=30)
    assert n == 400
    from pico2g1.dataset import AugConfig, PairData
    data = PairData(str(tmp_path / "pairs"), K=4, aug=AugConfig(), s=1.0)
    assert len(data.t) == 400 and data.qpos.shape == (400, 36) and data.names == list(PICO_NAMES)
    # 段首帧（第 0 帧和断流后的第 200 帧）重复求解后应已收敛到目标
    d0 = np.load(sorted((tmp_path / "pairs").glob("pairs_*.npz"))[0])
    assert np.abs(d0["qpos"][0, :3] - frames[0]["Pelvis"][0]).max() < 1e-5
