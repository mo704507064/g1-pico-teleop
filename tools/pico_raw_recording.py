"""读 tools/record_pico_raw.py 录的 PICO 原始数据，并换成 GMR 的输入（和 sim2real 发布程序、GMR 的 XRobotStreamer 做的变换相同）。

    from pico_raw_recording import load_raw, gmr_input_from_raw, sample_times_ns
    d = load_raw("rec/pico_raw_xxx.npz")            # 也可以给目录：按时间顺序拼接里面所有的 pico_raw_*.npz
    pos, quat = gmr_input_from_raw(d["body_pose"])  # (N, 24, 3) 和 (N, 24, 4)，四元数是 w, x, y, z
    human = {n: (pos[i, j], quat[i, j]) for j, n in enumerate(d["names"])}     # 第 i 帧，直接喂给 GMR.retarget

    python tools/pico_raw_recording.py rec/pico_raw_xxx.npz --export-inputs rec/s01   # 导出成 inputs_*.npz（check_recording.py 和 pico2g1.label 用的格式）
"""
import glob
import os

import numpy as np

# GMR 的 coordinate_transform_unity_data：Unity（y 朝上）→ 右手系（z 朝上）
UNITY_TO_RH = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
_S = np.sqrt(0.5)
UNITY_TO_RH_QUAT = np.array([_S, _S, 0.0, 0.0])           # 上面那个矩阵对应的四元数（w, x, y, z）：绕 x 轴转 +90°


def _qmul(a, b):
    aw, ax, ay, az = np.moveaxis(a, -1, 0); bw, bx, by, bz = np.moveaxis(b, -1, 0)
    return np.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], -1)


def load_raw(path):
    files = sorted(glob.glob(os.path.join(path, "pico_raw_*.npz"))) if os.path.isdir(path) else [path]
    assert files, f"no pico_raw_*.npz under {path}"
    parts = [dict(np.load(f, allow_pickle=False)) for f in files]
    keys = [k for k in parts[0] if k not in ("names", "phases", "meta") and not k.startswith("packet_") and all(k in p for p in parts)]
    out = {k: np.concatenate([p[k] for p in parts]) for k in keys}
    order = np.argsort(out["recv_mono_ns"], kind="stable")
    out = {k: v[order] for k, v in out.items()}
    for k in ("packet_ts_ns", "packet_recv_mono_ns"):          # 每个数据包一行，行数和样本数不同
        if all(k in p for p in parts):
            out[k] = np.concatenate([p[k] for p in parts])
    out["names"] = [str(n) for n in parts[0]["names"]]
    out["phases"] = [str(s) for s in parts[0]["phases"]]
    out["meta"] = [str(p["meta"]) for p in parts if "meta" in p]
    out["files"] = files
    return out


def gmr_input_from_raw(body_pose):
    """body_pose (..., 24, 7) = x, y, z, qx, qy, qz, qw（SDK 原样）→ 位置 (..., 24, 3)、四元数 (..., 24, 4)（w, x, y, z）。"""
    bp = np.asarray(body_pose, np.float64)
    pos = bp[..., :3] @ UNITY_TO_RH.T
    quat = _qmul(np.broadcast_to(UNITY_TO_RH_QUAT, bp[..., 3:].shape), bp[..., [6, 3, 4, 5]])
    return pos, quat


def sample_times_ns(device_ts_ns, recv_mono_ns):
    """每个样本在电脑时钟上的时刻：头显时间戳 + 固定偏移（偏移取“接收时刻 − 头显时间戳”的最小值，即最快那一帧的传输时间算作 0）。
    头显时间戳不可用时退回接收时刻。"""
    dev, recv = np.asarray(device_ts_ns, np.int64), np.asarray(recv_mono_ns, np.int64)
    if not (dev > 0).all() or not (np.diff(dev) > 0).all():
        return recv.copy()
    return dev + int((recv - dev).min())


def export_inputs(d, out_dir):
    """导出成 inputs_*.npz（t_ns、human_pos、human_quat、names），已经做过坐标变换。"""
    os.makedirs(out_dir, exist_ok=True)
    pos, quat = gmr_input_from_raw(d["body_pose"])
    t = sample_times_ns(d["device_ts_ns"], d["recv_mono_ns"])
    path = os.path.join(out_dir, f"inputs_{int(t[0])}_0000.npz")
    np.savez_compressed(path, t_ns=t, human_pos=pos.astype(np.float32), human_quat=quat.astype(np.float32), names=np.array(d["names"]))
    return path


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("path"); ap.add_argument("--export-inputs", default=None)
    a = ap.parse_args()
    d = load_raw(a.path)
    print(f"{len(d['device_ts_ns'])} samples from {len(d['files'])} file(s); keys: {sorted(k for k in d if k not in ('names', 'phases', 'meta', 'files'))}")
    if a.export_inputs:
        print("wrote", export_inputs(d, a.export_inputs))
