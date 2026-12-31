#!/usr/bin/env python3
"""把 roto 结果的数据集（any4hdmi 格式）的时间轴标回真人的实际时间。只改 manifest.json，不动任何动作文件。

    python3 retime_any4hdmi.py DATASET_DIR --scale 0.7612          # 改
    python3 retime_any4hdmi.py DATASET_DIR --roto-npz ONE.npz      # 从 roto 的一个原始结果文件里读 scale
    python3 retime_any4hdmi.py DATASET_DIR --undo                  # 恢复

为什么要改：roto 按动力学相似把动作在时间上压缩了，结果的每一帧（标称 1/30 秒）对应真人的 1 / (30·√s) 秒，
s 是机器人和人的尺寸比（G1 是 0.7612，一帧 = 38.21 ms，机器人版比真人快 14.6%）。遥操作是实时的，
所以策略应该在真人实际速度的参考上训练。训练程序按 manifest 里的 timestep 把动作重采样到 50 Hz，
把 timestep 从 1/30 改成 1 / (30·√s) 就等于把整套数据放慢到实际速度，姿态一帧都不用重算。

改完后训练程序为这个数据集建的缓存要重建（它会自己发现 manifest 变了；如果没有，手工删掉旧缓存）。
只支持 Python 标准库；--roto-npz 需要 numpy。
"""
import argparse
import json
import math
import os
import shutil


def retime(dataset_dir, scale=None, undo=False, printer=print):
    path = os.path.join(os.path.expanduser(dataset_dir), "manifest.json")
    m = json.load(open(path, encoding="utf-8"))
    info = m.get("retime")
    if undo:
        if not info:
            printer("这个数据集没有被改过，不需要恢复。")
            return m
        m["timestep"] = info["original_timestep"]
        if "total_hours" in m:
            m["total_hours"] = m["total_hours"] * info["original_timestep"] / info["timestep"]
        del m["retime"]
        printer(f"已恢复：每帧 {1000 * m['timestep']:.3f} ms")
    else:
        if info:
            raise SystemExit(f"这个数据集已经改过了（scale = {info['scale']}，每帧 {1000 * info['timestep']:.3f} ms）；要重新改，先 --undo。")
        if not scale or not 0.2 < scale < 3.0:
            raise SystemExit("需要 --scale（机器人和人的尺寸比，roto 结果的 info.scale；G1 是 0.7612），或者 --roto-npz。")
        old = float(m["timestep"])
        new = old / math.sqrt(scale)
        if not os.path.exists(path + ".bak"):
            shutil.copy2(path, path + ".bak")
        m["timestep"] = new
        if "total_hours" in m:
            m["total_hours"] = m["total_hours"] * new / old
        m["retime"] = {"scale": scale, "original_timestep": old, "timestep": new,
                       "note": "timestep = original / sqrt(scale): roto frames on the human's real time axis"}
        printer(f"每帧 {1000 * old:.3f} ms → {1000 * new:.3f} ms（{1 / old:.3f} → {1 / new:.3f} 帧/秒），动作放慢到 {100 * old / new:.1f}% 的速度；"
                f"原来的 manifest 存在 {path}.bak")
    if "total_hours" in m:
        printer(f"总时长现在是 {m['total_hours']:.1f} 小时")
    with open(path, "w", encoding="utf-8") as f:
        f.write(json.dumps(m, indent=2, ensure_ascii=False) + "\n")
    return m


def main(argv=None, printer=print):
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--scale", type=float, default=None)
    ap.add_argument("--roto-npz", default=None, help="roto 的一个原始结果文件（里面的 info.scale）")
    ap.add_argument("--undo", action="store_true")
    a = ap.parse_args(argv)
    scale = a.scale
    if a.roto_npz:
        import numpy as np
        scale = float(json.loads(str(np.load(a.roto_npz)["info"]))["scale"])
        printer(f"从 {a.roto_npz} 读到 scale = {scale:.4f}")
    return retime(a.dataset, scale, a.undo, printer)


if __name__ == "__main__":
    main()
