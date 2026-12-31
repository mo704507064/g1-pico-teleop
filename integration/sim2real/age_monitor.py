"""策略端：实测“参考数据有多旧”，据此给出容错的建议值。

缓冲区每拍取的最新一帧在“现在 − 延迟 + 最大未来帧 × 20 ms”，也就是“现在 − 容错”。
如果这一刻比缓冲区里最新的样本还新，缓冲区就只能重复最新一帧（参考卡住、速度置零）。
所以判据很直接：每拍量一下 年龄 = 现在 − 最新样本的时间戳，年龄超过容错的那些拍就是会卡住的拍。
容错的建议值 = 年龄的 99.9 分位 + 余量。

接到 sim2real（sim2real/rl_policy/utils/motion_buffer.py，RealtimeMotionBuffer）：
    __init__ 里：   self._age = AgeMonitor(self.tolerance_s)
    get_obs 里，算出 current_time_ns 之后：
                    self._age.update(current_time_ns, self._timestamps_ns[-1] if self._timestamps_ns else None)
"""
import numpy as np


class AgeMonitor:
    def __init__(self, tolerance_s, report_every_s=10.0, window=30000, margin_s=0.003, printer=print, extrap_s=0.0):
        self.tol_ns = int(tolerance_s * 1e9)
        self.extrap_ns, self.n_beyond = int(float(extrap_s) * 1e9), 0   # 开了“迟到时短外推”时：年龄超过 容错 + 外推上限 的拍才会停顿
        self.report_ns, self.window, self.margin_s, self.printer = int(report_every_s * 1e9), window, margin_s, printer
        self.ages, self.n_late, self.n = [], 0, 0
        self._last_report = None

    def update(self, now_ns, latest_stamp_ns):
        if latest_stamp_ns is None:
            return
        age = int(now_ns) - int(latest_stamp_ns)
        self.ages.append(age)
        if len(self.ages) > self.window:
            del self.ages[: len(self.ages) - self.window]
        self.n += 1
        self.n_late += age >= self.tol_ns
        self.n_beyond += age > self.tol_ns + self.extrap_ns
        if self._last_report is None:
            self._last_report = now_ns
        elif self.printer is not None and now_ns - self._last_report >= self.report_ns:
            self._last_report = now_ns
            self.printer(self.summary())

    def stats(self):
        """返回 dict：年龄的分位数（ms）、超出容错的比例、建议的容错（ms）。"""
        a = np.asarray(self.ages, np.float64) * 1e-6
        if len(a) == 0:
            return None
        p999 = float(np.percentile(a, 99.9))
        return dict(n=self.n, p50=float(np.percentile(a, 50)), p99=float(np.percentile(a, 99)), p999=p999, max=float(a.max()),
                    late_ratio=self.n_late / max(self.n, 1), beyond_ratio=self.n_beyond / max(self.n, 1), tolerance_ms=self.tol_ns * 1e-6,
                    suggested_ms=float(np.ceil(p999 + self.margin_s * 1e3)))

    def summary(self):
        s = self.stats()
        if s is None:
            return "[age] no data"
        ex = (f" (extrapolated up to {self.extrap_ns * 1e-6:.0f} ms; beyond that, reference stalls on {100 * s['beyond_ratio']:.2f}% of ticks)"
              if self.extrap_ns > 0 else "")
        return (f"[age] newest sample age: p50 {s['p50']:.1f} p99 {s['p99']:.1f} p99.9 {s['p999']:.1f} max {s['max']:.1f} ms | "
                f"tolerance {s['tolerance_ms']:.0f} ms, late {100 * s['late_ratio']:.2f}% of ticks{ex} | suggested tolerance {s['suggested_ms']:.0f} ms")
