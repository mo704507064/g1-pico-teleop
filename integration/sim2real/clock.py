"""发布端时钟到策略端时钟的对齐。可替换 sim2real 里 motion_buffer.py 的 _PublisherClockAligner。

原实现：偏移量 = 第一包的（接收时刻 − 发送端时间戳），之后不变。第一包恰好慢了几毫秒，这几毫秒就一直留在偏移量里，
每次启动的参考延迟因此不同；两台机器的时钟漂移也不会被跟上（差到 5 s 才重新对齐）。
这里：偏移量 = 最近 window_s 秒内（接收时刻 − 时间戳）的最小值，也就是“链路最快的那一包”。
这样对齐后的时间戳 = 该样本最早可能到达的时刻，容错只需要盖住“发布周期 + 链路抖动”。
启动 warmup_s 秒后，偏移量每包最多变化 slew_ns，避免时间轴突跳（突跳会让插值出来的参考速度出现毛刺）。
断流超过 gap_s 秒（头显睡着、程序切到后台）后重新对齐：两边的钟每小时能差出几百毫秒（实测 74 ppm，32 分钟差 143 ms），
按每包几微秒慢慢追要追好几分钟，这段时间里样本看起来一直是旧的。

接到 sim2real（sim2real/rl_policy/utils/motion_buffer.py）：把原来的 _PublisherClockAligner 类换成下面几行，其余代码不动。

    from integration.sim2real.clock import MinOffsetClockAligner

    class _PublisherClockAligner(MinOffsetClockAligner):
        def align(self, payload, recv_time_ns):
            seq = _payload_scalar(payload.get(SEQ_KEY))
            return self.align_time(_payload_source_timestamp_ns(payload), recv_time_ns, None if seq is None else int(seq))
"""
from collections import deque


class MinOffsetClockAligner:
    def __init__(self, window_s=5.0, warmup_s=1.0, slew_down_ns=200_000, slew_up_ns=5_000, max_skew_s=5.0, gap_s=1.0):
        self.window_ns, self.warmup_ns = int(window_s * 1e9), int(warmup_s * 1e9)
        self.slew_down_ns, self.slew_up_ns, self.max_skew_ns = int(slew_down_ns), int(slew_up_ns), int(max_skew_s * 1e9)
        self.gap_ns, self._last_recv = int(gap_s * 1e9), None
        self.reset()

    def reset(self):
        self._q = deque()            # 单调队列：(接收时刻, 偏移量)，偏移量递增，队首是窗口内最小值
        self._offset_ns = None
        self._t0_ns = None
        self._last_seq = None

    @property
    def offset_ns(self):
        return self._offset_ns

    def align_time(self, source_time_ns, recv_time_ns, seq=None):
        """返回该样本在策略端时钟下的时间戳（ns）。source_time_ns 为 None 时直接用接收时刻。"""
        if source_time_ns is None:
            return int(recv_time_ns)
        source_time_ns, recv_time_ns = int(source_time_ns), int(recv_time_ns)
        raw = recv_time_ns - source_time_ns
        restart = seq is not None and self._last_seq is not None and seq < self._last_seq
        if self._offset_ns is not None and abs(raw - self._offset_ns) > self.max_skew_ns:
            restart = True
        if self._last_recv is not None and recv_time_ns - self._last_recv > self.gap_ns:
            restart = True
        self._last_recv = recv_time_ns
        if restart:
            self.reset()
        if seq is not None:
            self._last_seq = int(seq)
        while self._q and self._q[-1][1] >= raw:
            self._q.pop()
        self._q.append((recv_time_ns, raw))
        while self._q[0][0] < recv_time_ns - self.window_ns:
            self._q.popleft()
        target = self._q[0][1]
        if self._offset_ns is None:
            self._offset_ns, self._t0_ns = target, recv_time_ns
        elif recv_time_ns - self._t0_ns < self.warmup_ns:
            self._offset_ns = target
        else:
            d = target - self._offset_ns
            self._offset_ns += max(-self.slew_down_ns, min(self.slew_up_ns, d))
        return source_time_ns + self._offset_ns
