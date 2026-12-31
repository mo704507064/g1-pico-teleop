"""发布端主循环：来一个新样本发一次（约 90 Hz），代替 sim2real 原来“固定频率取一次”的循环。

worker 是 sim2real 的 LiveRetargetPublisher（打过补丁：sample_and_retarget() 在没有新样本时返回 None）。
这里只负责节奏：
  - 运行中：按 poll_hz 轮询，有新样本才发布；
  - 暂停中：按 paused_hz 发布暂停帧；
  - 可视化：最多 viewer_hz 刷新一次，不拖慢发布；
  - 每 stats_every_s 秒打印一次实际发布频率、每拍耗时和样本间隔。
"""
import json
import time


def run_fast_publish(worker, sock, viewer=None, seq_key="seq", poll_hz=500.0, paused_hz=50.0, viewer_hz=15.0,
                     stats_every_s=5.0, gate=None, clock=time.perf_counter, sleep=time.sleep, max_iters=None,
                     dumps=lambda p: json.dumps(p, separators=(",", ":")), send_flags=0, printer=print):
    seq, n_iter = 0, 0
    last_view = last_stats = clock()
    n_pub, busy = 0, []
    while max_iters is None or n_iter < max_iters:
        n_iter += 1
        t0 = clock()
        payload = worker.sample_and_retarget()
        if payload is not None:
            payload[seq_key] = seq
            sock.send_string(dumps(payload), flags=send_flags)
            seq += 1
            n_pub += 1
            busy.append(clock() - t0)
            if viewer is not None and t0 - last_view >= 1.0 / viewer_hz:
                last_view = t0
                viewer.render_payload(payload)
        now = clock()
        if printer is not None and now - last_stats >= stats_every_s:
            dt = now - last_stats
            b = sorted(busy)
            msg = f"[publish] {n_pub / dt:.1f} Hz"
            if b:
                msg += f", per-sample work p50 {b[len(b) // 2] * 1e3:.2f} ms max {b[-1] * 1e3:.2f} ms"
            if gate is not None and not getattr(worker, "paused", False):
                msg += " " + gate.summary()
            printer(msg)
            last_stats, n_pub, busy = now, 0, []
        period = 1.0 / (paused_hz if getattr(worker, "paused", False) else poll_hz)
        rest = period - (clock() - t0)
        if rest > 0:
            sleep(rest)
    return seq
