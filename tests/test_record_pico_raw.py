import sys
import time
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation as Rot

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import pico_raw_recording as PR  # noqa: E402
import record_pico_raw as REC  # noqa: E402


class FakeSdk:
    """按真实时间产生约 90 Hz 的样本；和 xrobotoolkit_sdk 一样只保留最新一帧。"""
    def __init__(self, hz=90.0, with_ts=True, with_vel=True, with_global=True, body_skip=0, late_body_s=0.0):
        """with_ts：有没有全身时间戳；with_global：有没有全局时间戳；
        body_skip=5：每 5 个数据包里有 1 个不更新全身数据；late_body_s：全局时间戳更新之后过这么久全身数据才更新。"""
        self.hz, self.with_ts, self.with_vel, self.with_global, self.body_skip, self.late = hz, with_ts, with_vel, with_global, body_skip, late_body_s
        self.burst = 0                                               # burst=10：每 10 个包里有 1 个被耽搁到和下一个包几乎同时到
        self.t0 = None
        self.base = 123_456_000_000_000

    def init(self):
        self.t0 = time.perf_counter()

    def _k(self, late=0.0):
        k = int((time.perf_counter() - self.t0 - late) * self.hz)
        if self.burst and k % self.burst == self.burst - 2:          # 这个包被耽搁了：要到下一个包之前 0.4 ms 才到
            if (time.perf_counter() - self.t0 - late) * self.hz - k < 1.0 - 0.0004 * self.hz:
                return k - 1
        return k

    def body_index(self, k):
        return k - 1 if (self.body_skip and k % self.body_skip == self.body_skip - 1) else k

    def is_body_data_available(self):
        return True

    def get_time_stamp_ns(self):
        if not self.with_global:
            raise AttributeError("no global timestamp")
        return self.base + int(self._k() * 1e9 / self.hz)

    def get_body_timestamp_ns(self):
        return self.base + int(self.body_index(self._k()) * 1e9 / self.hz) if self.with_ts else 0

    @staticmethod
    def pose_of(k):
        rng = np.random.default_rng(k)
        p = rng.normal(0, 0.3, (24, 3)); p[:, 1] += 1.0
        q = Rot.random(24, random_state=k).as_quat()            # x, y, z, w
        return np.concatenate([p, q], 1)

    def get_body_joints_pose(self):
        return self.pose_of(self.body_index(self._k(self.late))).tolist()

    def get_body_joints_velocity(self):
        if not self.with_vel:
            raise RuntimeError("not supported")
        return np.zeros((24, 6)).tolist()

    def get_body_joints_acceleration(self):
        return np.zeros((24, 6)).tolist()

    def get_body_joints_timestamp(self):
        return [0] * 24

    def get_headset_pose(self):
        return [0, 1.6, 0, 0, 0, 0, 1]

    def get_left_controller_pose(self):
        return [0] * 7

    def get_right_controller_pose(self):
        return [0] * 7


def _run(tmp_path, sdk, *extra):
    msgs = []
    path = REC.main(["--out", str(tmp_path), "--duration", "1.5", "--countdown", "0", "--no-guide", *extra], xrt=sdk, printer=msgs.append)
    return path, msgs


def test_each_raw_sample_is_recorded_once_and_matches_its_timestamp(tmp_path):
    sdk = FakeSdk()
    path, msgs = _run(tmp_path, sdk)
    d = PR.load_raw(path)
    n = len(d["device_ts_ns"])
    assert 100 <= n <= 140                                              # 1.5 秒 × 90 Hz ≈ 135
    assert (np.diff(d["device_ts_ns"]) > 0).all() and (np.diff(d["recv_mono_ns"]) > 0).all()
    k = np.round((d["device_ts_ns"] - sdk.base) * sdk.hz / 1e9).astype(int)
    ok = d["consistent"].astype(bool)
    assert ok.mean() > 0.95
    for i in np.where(ok)[0]:                                           # 位姿和时间戳属于同一帧
        assert np.allclose(d["body_pose"][i], FakeSdk.pose_of(k[i]))
    assert d["body_pose"].shape == (n, 24, 7) and d["body_vel"].shape == (n, 144) and d["headset_pose"].shape == (n, 7)
    assert d["names"] == REC.BODY_NAMES and (d["phase"] == -1).all()
    assert (d["body_ts_ns"] == d["device_ts_ns"]).all() and '"ts_source": "body"' in d["meta"][0]
    assert any("时间戳来源：全身时间戳" in m for m in msgs)
    assert any("[ok] 平均频率" in m for m in msgs) and not any("[!!]" in m and "频率" in m for m in msgs)
    assert REC.main(["--check", path], printer=msgs.append) == path


def test_guide_marks_phases_and_missing_extras_are_dropped(tmp_path):
    path, msgs = _run(tmp_path, FakeSdk(with_vel=False))
    d = PR.load_raw(path)
    assert "body_vel" not in d and "body_acc" in d
    assert any("body_vel 读不到" in m for m in msgs)
    msgs2 = []
    p2 = REC.main(["--out", str(tmp_path / "g"), "--duration", "0.5", "--countdown", "0"], xrt=FakeSdk(), printer=msgs2.append)
    assert (PR.load_raw(p2)["phase"] == 0).all() and any("第 1/" in m for m in msgs2)
    assert abs(sum(dur for dur, _ in REC.PHASES) - 135) < 1e-9


def test_without_body_timestamp_uses_global_timestamp_and_pose_content(tmp_path):
    """真实 PICO 上遇到的情况：数据包里只有全局时间戳，而且有的数据包不更新全身数据。"""
    sdk = FakeSdk(with_ts=False, body_skip=5)
    path, msgs = _run(tmp_path, sdk)
    d = PR.load_raw(path)
    n = len(d["device_ts_ns"])
    assert 80 <= n <= 112                                               # 135 个数据包里约 4/5 更新了全身数据
    assert (d["body_ts_ns"] == 0).all() and (d["device_ts_ns"] == d["global_ts_ns"]).all() and (np.diff(d["device_ts_ns"]) > 0).all()
    k = np.round((d["device_ts_ns"] - sdk.base) * sdk.hz / 1e9).astype(int)
    assert (k % 5 != 4).all()                                           # 没更新全身数据的数据包不会被录成样本
    for i in np.where(d["consistent"].astype(bool))[0]:                 # 时间戳是这个样本第一次出现时那个数据包的
        assert np.allclose(d["body_pose"][i], FakeSdk.pose_of(k[i]))
    assert 100 <= len(d["packet_ts_ns"]) <= 140 and 0.7 < n / len(d["packet_ts_ns"]) < 0.9
    assert any("时间戳来源：全局时间戳" in m for m in msgs) and any("[ok] 头显时间戳严格递增" in m for m in msgs)
    assert not any("[!!]" in m and "时间戳" in m for m in msgs)
    assert '"ts_source": "global"' in d["meta"][0]


def test_body_update_arriving_just_after_the_global_timestamp_is_not_lost(tmp_path):
    """SDK 先更新全局时间戳、后更新全身数据。读在两者之间时不能把这个数据包当成“没有更新全身数据”。"""
    sdk = FakeSdk(with_ts=False, late_body_s=0.0015)
    path, _ = _run(tmp_path, sdk)
    d = PR.load_raw(path)
    assert len(d["device_ts_ns"]) >= 0.95 * len(d["packet_ts_ns"]) and len(d["device_ts_ns"]) >= 115
    assert '"n_packets_same_body": 0' in d["meta"][0] or len(d["device_ts_ns"]) >= 0.98 * len(d["packet_ts_ns"])


def test_no_timestamp_at_all_falls_back_to_pose_content(tmp_path):
    path, msgs = _run(tmp_path, FakeSdk(with_ts=False, with_global=False))
    d = PR.load_raw(path)
    assert 100 <= len(d["device_ts_ns"]) <= 140 and (d["device_ts_ns"] == 0).all() and len(d["packet_ts_ns"]) == 0
    assert any("全身时间戳和全局时间戳都读不到" in m for m in msgs)
    assert np.array_equal(PR.sample_times_ns(d["device_ts_ns"], d["recv_mono_ns"]), d["recv_mono_ns"])


def test_conversion_matches_gmr_coordinate_transform():
    """和 GMR 的 coordinate_transform_unity_data 的写法逐点对照：位置右乘 R^T，朝向左乘 R。"""
    raw = FakeSdk.pose_of(7)
    pos, quat = PR.gmr_input_from_raw(raw[None])
    M = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
    Rq = Rot.from_matrix(M)
    for j in range(24):
        assert np.allclose(pos[0, j], raw[j, :3] @ M.T)
        ref = (Rq * Rot.from_quat(raw[j, 3:])).as_quat(scalar_first=True)
        assert min(np.abs(quat[0, j] - ref).max(), np.abs(quat[0, j] + ref).max()) < 1e-12
    assert np.allclose(pos[0, :, 2], raw[:, 1])                         # Unity 的 y（朝上）变成 z


def test_sample_times_and_export(tmp_path):
    dev = np.array([10, 20, 30, 40], np.int64) * 1_000_000 + 5_000_000_000
    recv = dev - 5_000_000_000 + np.array([3, 1, 4, 2], np.int64) * 1_000_000 + 77
    t = PR.sample_times_ns(dev, recv)
    assert np.array_equal(np.diff(t), np.diff(dev)) and (recv - t).min() == 0
    d = dict(body_pose=np.stack([FakeSdk.pose_of(k) for k in range(4)]), device_ts_ns=dev, recv_mono_ns=recv, names=REC.BODY_NAMES)
    f = np.load(PR.export_inputs(d, str(tmp_path / "s01")))
    assert f["human_pos"].shape == (4, 24, 3) and f["human_quat"].shape == (4, 24, 4) and list(f["names"]) == REC.BODY_NAMES
    assert np.array_equal(f["t_ns"], t)


def test_check_separates_clock_drift_from_transport_jitter():
    """头显时钟比电脑快 110 ppm（真实数据上见到的），135 秒漂 15 ms。到达延迟的统计不能把漂移算进去。"""
    rng = np.random.default_rng(0)
    n = 10800
    pc = np.arange(n) * 12_500_000                                     # 电脑时钟上的发送时刻
    jit = (rng.exponential(1.0, n) * 1e6).astype(np.int64)            # 传输抖动：平均 1 ms
    recv = pc + 3_000_000 + jit
    recv = np.maximum.accumulate(recv)
    dev = (pc * (1 + 110e-6)).astype(np.int64) + 5_000_000_000_000
    d = dict(device_ts_ns=dev, body_ts_ns=np.zeros(n, np.int64), global_ts_ns=dev, recv_mono_ns=recv, body_pose=np.tile(FakeSdk.pose_of(1), (n, 1, 1)))
    r = REC.summarize(d, printer=lambda *_: None)
    assert abs(r["clock_drift_ppm"] - 110) < 5
    assert abs(r["arrival_ms"][50] - np.median(jit) * 1e-6) < 0.3 and r["arrival_ms"][50] < 1.5      # 全程取最小值的旧算法这里会是约 7 ms
    assert abs(r["dev_gap_median_ms"] - 12.5) < 0.01 and r["dev_gap_over_60"] == 0
    assert r["late"][15][0] < r["late"][15][0] + 1e-9 and r["late"][30][0] <= r["late"][15][0] and r["late"][15][1] <= r["late"][15][0]
    st = REC.align_to_pc_clock(dev, recv)
    assert np.abs((recv - st) - jit).max() < 1_500_000                 # 对齐后的时刻 ≈ 最快路径下的到达时刻


def test_fast_polling_keeps_packets_that_arrive_in_bursts(tmp_path):
    """无线传输下数据包会成串到达。SDK 只保留最新一帧，轮询慢了前一个包就丢了（真实 PICO 上 500 Hz 轮询丢了约 10%）。"""
    def n_samples(tag, *extra):
        sdk = FakeSdk(with_ts=False); sdk.burst = 10
        path, _ = _run(tmp_path / (tag + "".join(extra).replace("-", "")), sdk, *extra)
        return len(PR.load_raw(path)["device_ts_ns"])
    # 这个测试依赖真实的计时：整套测试一起跑、机器忙的时候，不等待的轮询自己也会漏包（见过 135 个里只录到 123 个）。
    # 所以最多量三次，有一次满足就算通过；三次都不满足才说明轮询方式本身有问题。
    seen = []
    for k in range(3):
        slow, fast = n_samples(f"s{k}", "--poll-hz", "500"), n_samples(f"f{k}")
        seen.append((slow, fast))
        if fast >= 120 and slow <= fast - 5:                             # 1.5 秒 135 个包，其中约 13 个成串
            break
    else:
        raise AssertionError(f"三次都没有看到不等待的轮询明显多录到包：(慢, 快) = {seen}")
