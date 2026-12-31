"""样本时刻的共享入口。发布脚本每拿到一个新样本就调用 set_sample_time_ns(时间戳)，
各个包装类（录制、重定向网络、预测器）用 sample_time_ns() 取同一个时刻，而不是各自读系统时间。
没有人设置过时退回系统时间，所以不改发布脚本也能用，只是时间的抖动更大。"""
import time

_state = {"ns": None}


def set_sample_time_ns(ns):
    _state["ns"] = None if ns is None else int(ns)


def sample_time_ns():
    return time.time_ns() if _state["ns"] is None else _state["ns"]
