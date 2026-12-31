"""发布端：判断 PICO 的数据是不是新样本，并给出要发布的时间戳。

背景（读 XRoboToolkit 的 Python 绑定得到的）：
  - SDK 只保留最新一帧人体数据，后台线程收到新帧就覆盖旧帧；发布端只能“来取”，取不到中间漏掉的帧。
  - get_body_timestamp_ns() 是头显随这一帧发来的时间戳（头显的时钟，单位 ns）。
  - 位姿和时间戳是两次独立的读取，中间如果正好来了新帧，两者就不属于同一帧。

所以发布端要做三件事：
  1. 高频轮询，时间戳变了才算新样本（SampleGate.maybe_new / update）；时间戳不可用时退回比较位姿内容。
  2. 读位姿时保证和时间戳是同一帧（read_body_consistent）。
  3. 发布的时间戳用头显时间戳换算到本机时钟（加一个固定偏移），而不是“读到数据的时刻”。
     头显时间戳先经过检查才启用；异常（不递增、走得和本机时钟不一样快、突然跳变）时自动退回用读取时刻。
"""
import time

import numpy as np


def read_body_consistent(streamer, max_tries=4):
    """调用 streamer.get_raw_body_data()，直到连续两次读到的时间戳相同，返回后一次的结果。
    这样返回的位姿和时间戳一定属于同一帧。没有数据时原样返回（第一个元素为 None）。"""
    a = streamer.get_raw_body_data()
    for _ in range(max_tries):
        if a[0] is None:
            return a
        b = streamer.get_raw_body_data()
        if b[0] is None or b[4] == a[4]:
            return b
        a = b
    return a


class SampleGate:
    """三种状态：
      probation  刚开始或刚重新对齐：先用读取时刻发布，同时用 probation_n 个样本检查头显时间戳是否可用
                 （是否递增、走得是否和本机时钟一样快），并取“读取时刻 − 头显时间戳”的最小值作为偏移；
      pico       检查通过：发布的时间戳 = 头显时间戳 + 偏移；
      recv       检查不通过，或之后反复异常：一直用读取时刻。"""

    def __init__(self, stamp_source="pico", probation_n=30, rate_tol=0.3, max_skew_s=1.0, max_bad=3, bad_window_s=30.0, gap_s=1.0):
        """stamp_source："pico" 优先用头显时间戳，"recv" 始终用读取时刻。
        rate_tol：检查期内，头显时间戳走过的时间与本机时钟走过的时间之比，偏离 1 超过这个值就认为不可用（例如单位不是 ns）。
        max_skew_s：换算后的时间戳与读取时刻相差超过这个值，视为时钟跳变，重新检查。
        bad_window_s 秒内异常超过 max_bad 次，就永久退回 "recv"。"""
        assert stamp_source in ("pico", "recv")
        self.want = stamp_source
        self.probation_n, self.rate_tol = int(probation_n), float(rate_tol)
        self.max_skew_ns, self.max_bad, self.bad_window_ns = int(max_skew_s * 1e9), max_bad, int(bad_window_s * 1e9)
        self.gap_ns = int(gap_s * 1e9)
        self.n_poll = self.n_new = self.n_dup = self.n_restart = 0
        self.fell_back = False
        self.raw_gaps_ms, self.recv_gaps_ms = [], []
        self._bad = []
        self._last_stamp = None
        self.reset()

    def reset(self):
        """数据流中断后重新开始时调用：重新做检查。已发布时间戳的递增性仍然保持。"""
        self.mode = "recv" if (self.want == "recv" or self.fell_back) else "probation"
        self._last_raw = self._last_key = self._last_recv = None
        self._offset = None
        self._prob = []                # 检查期内的 (头显时间戳, 读取时刻)
        self.restarted = False         # 最近一次 update 是否发生了重新对齐

    def maybe_new(self, raw_stamp_ns):
        """便宜的预判：只看时间戳。返回 False 表示肯定不是新样本，可以直接跳过这一拍。"""
        self.n_poll += 1
        if raw_stamp_ns is None or raw_stamp_ns <= 0 or self._last_raw is None:
            return True
        if int(raw_stamp_ns) == self._last_raw:
            self.n_dup += 1
            return False
        return True

    def update(self, raw_stamp_ns, recv_ns, pose=None):
        """新样本返回要发布的时间戳（ns，本机时钟附近，严格递增）；重复样本返回 None。
        raw_stamp_ns：头显时间戳；recv_ns：读到数据的本机时刻；pose：位姿数组，时间戳不可用时用来判重。"""
        recv_ns = int(recv_ns)
        raw_ok = raw_stamp_ns is not None and raw_stamp_ns > 0
        raw = int(raw_stamp_ns) if raw_ok else None
        key = None if pose is None else np.asarray(pose).tobytes()
        if self._last_recv is not None and recv_ns - self._last_recv > self.gap_ns:
            self.reset()                                      # 暂停或断流很久：两边的钟已经走开（实测 74 ppm），偏移要重新量
        if raw_ok and self._last_raw is not None and raw == self._last_raw:
            return None
        if not raw_ok and key is not None and key == self._last_key:
            self.n_dup += 1
            return None
        self.restarted = False
        if self._last_recv is not None:
            self.recv_gaps_ms.append((recv_ns - self._last_recv) * 1e-6)
            if raw_ok and self._last_raw is not None:
                self.raw_gaps_ms.append((raw - self._last_raw) * 1e-6)

        stamp = recv_ns
        if self.mode == "pico":
            backwards = raw_ok and self._last_raw is not None and raw < self._last_raw
            if (not raw_ok) or backwards or abs(raw + self._offset - recv_ns) > self.max_skew_ns:
                self._bad_event(recv_ns)                     # 回到检查期，或永久退回 recv
            else:
                stamp = raw + self._offset
        if self.mode == "probation":
            if not raw_ok or (self._prob and raw <= self._prob[-1][0]):
                self._prob = []
                self._bad_event(recv_ns)
            if self.mode == "probation" and raw_ok:
                self._prob.append((raw, recv_ns))
                if len(self._prob) >= self.probation_n:
                    d_raw = self._prob[-1][0] - self._prob[0][0]
                    d_recv = self._prob[-1][1] - self._prob[0][1]
                    if d_recv > 0 and abs(d_raw / d_recv - 1.0) <= self.rate_tol:
                        self._offset = min(r - w for w, r in self._prob)
                        self.mode = "pico"
                    else:
                        self.mode, self.fell_back = "recv", True
                    self._prob = []
        if self._last_stamp is not None and stamp <= self._last_stamp:
            stamp = self._last_stamp + 1                      # 保证严格递增
        self._last_raw, self._last_key, self._last_recv, self._last_stamp = raw, key, recv_ns, stamp
        self.n_new += 1
        return stamp

    def _bad_event(self, recv_ns):
        self._bad = [t for t in self._bad if recv_ns - t < self.bad_window_ns] + [recv_ns]
        self.n_restart += 1
        self.restarted = True
        self._offset, self._prob = None, []
        if len(self._bad) > self.max_bad:
            self.mode, self.fell_back = "recv", True
        else:
            self.mode = "probation"

    def summary(self, clear=True):
        def pct(v):
            if not v:
                return "n/a"
            v = np.asarray(v)
            return f"p50 {np.percentile(v, 50):.1f} p99 {np.percentile(v, 99):.1f} max {v.max():.1f} ms"
        rate = 1000.0 / np.mean(self.recv_gaps_ms) if self.recv_gaps_ms else 0.0
        s = (f"[gate] stamp={self.mode}{' (fell back)' if self.fell_back else ''} new={self.n_new} "
             f"rate={rate:.1f} Hz restarts={self.n_restart} | pico gap: {pct(self.raw_gaps_ms)} | read gap: {pct(self.recv_gaps_ms)}")
        if clear:
            self.raw_gaps_ms, self.recv_gaps_ms = [], []
        return s
