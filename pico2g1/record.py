"""录数据用的包装类，只依赖 numpy，可以在没有 torch 的环境（例如 sim2real 的 PICO 环境）里使用。"""
import atexit
import os

import numpy as np

from .clock import sample_time_ns


def dict_to_arrays(human_data, names):
    pos = np.stack([np.asarray(human_data[n][0], np.float64) for n in names])
    quat = np.stack([np.asarray(human_data[n][1], np.float64) for n in names])
    return pos, quat


class _Wrap:
    """把没有覆盖的属性都转给内部的 GMR 对象。"""

    def __init__(self, gmr):
        object.__setattr__(self, "_gmr", gmr)

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "_gmr"), name)


class RecordingRetarget(_Wrap):
    def __init__(self, gmr, out_dir, chunk=20000):
        super().__init__(gmr)
        os.makedirs(out_dir, exist_ok=True)
        self._out, self._chunk, self._n, self._names = out_dir, chunk, 0, None
        self._rows = []
        atexit.register(self.flush)

    def retarget(self, human_data, *args, **kw):
        t_ns = sample_time_ns()
        if self._names is None:
            self._names = list(human_data.keys())
        pos, quat = dict_to_arrays(human_data, self._names)          # 先拷贝：GMR 可能就地修改输入
        out = self._gmr.retarget(human_data, *args, **kw)
        qpos = np.asarray(self._gmr.configuration.data.qpos, np.float64).copy()
        self._rows.append((t_ns, pos.astype(np.float32), quat.astype(np.float32), qpos))
        if len(self._rows) >= self._chunk:
            self.flush()
        return out

    def flush(self):
        if not self._rows:
            return
        t, p, q, y = zip(*self._rows)
        np.savez_compressed(f"{self._out}/pairs_{int(t[0])}_{self._n:04d}.npz", t_ns=np.array(t, np.int64),
                            human_pos=np.stack(p), human_quat=np.stack(q), qpos=np.stack(y), names=np.array(self._names))
        self._n += 1
        self._rows = []


class InputRecorder(_Wrap):
    """只录重定向的输入（24 点），不求解标签。用于按 PICO 的原始频率（约 90 Hz）录数据：
    发布脚本用 --skip-retarget 运行（每拍只调用 update_targets，很快），录下来的输入再用 pico2g1.label 离线求标签。
    retarget() 和 update_targets() 两个入口都会录。"""

    def __init__(self, gmr, out_dir, chunk=20000):
        super().__init__(gmr)
        os.makedirs(out_dir, exist_ok=True)
        self._out, self._chunk, self._n, self._names = out_dir, chunk, 0, None
        self._rows, self._last_t = [], None
        atexit.register(self.flush)

    def _log(self, human_data):
        t_ns = sample_time_ns()
        if t_ns == self._last_t:                                      # 同一个样本只录一次
            return
        self._last_t = t_ns
        if self._names is None:
            self._names = list(human_data.keys())
        pos, quat = dict_to_arrays(human_data, self._names)
        self._rows.append((t_ns, pos.astype(np.float32), quat.astype(np.float32)))
        if len(self._rows) >= self._chunk:
            self.flush()

    def retarget(self, human_data, *args, **kw):
        self._log(human_data)
        return self._gmr.retarget(human_data, *args, **kw)

    def update_targets(self, human_data, *args, **kw):
        self._log(human_data)
        return self._gmr.update_targets(human_data, *args, **kw)

    def flush(self):
        if not self._rows:
            return
        t, p, q = zip(*self._rows)
        np.savez_compressed(f"{self._out}/inputs_{int(t[0])}_{self._n:04d}.npz", t_ns=np.array(t, np.int64),
                            human_pos=np.stack(p), human_quat=np.stack(q), names=np.array(self._names))
        self._n += 1
        self._rows = []
