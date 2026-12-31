"""G1 实时遥操作：两个进程，都跑在 G1 自带的电脑上。说明见 README.md"""
TICK_NS = 20_000_000                                                             # 50 Hz；两个进程都按 CLOCK_MONOTONIC 的整 20 ms 走，第 k 拍 = k × 20 ms
