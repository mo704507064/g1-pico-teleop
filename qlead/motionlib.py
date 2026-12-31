"""动作库读写（any4hdmi 格式：<root>/manifest.json + <root>/motions/**/*.npz，npz 里是 qpos (T, 7 + nj)，
根四元数为 wxyz）和按任意时刻取值的插值。"""
import json
from pathlib import Path

import numpy as np


def _resample(m, dt_src, dt_dst):
    """把一条动作从帧间隔 dt_src 重采样到 dt_dst（位置和关节角线性插值，四元数符号对齐后线性插值再归一化）。"""
    n = int(np.floor((len(m) - 1) * dt_src / dt_dst + 1e-6)) + 1
    f = np.arange(n) * dt_dst / dt_src
    i0 = np.minimum(np.floor(f).astype(int), len(m) - 1)
    i1 = np.minimum(i0 + 1, len(m) - 1)
    a = (f - i0)[:, None]
    q0, q1 = m[i0].astype(np.float64), m[i1].astype(np.float64)
    out = (1 - a) * q0 + a * q1
    sgn = np.where((q0[:, 3:7] * q1[:, 3:7]).sum(-1, keepdims=True) < 0, -1.0, 1.0)
    out[:, 3:7] = (1 - a) * q0[:, 3:7] + a * sgn * q1[:, 3:7]
    return out


class MotionLib:
    def __init__(self, motions, dt, names=None, manifest=None):
        """motions：若干 (T, D) 数组；dt：帧间隔（秒），标量。内部用 float32 存放（100 小时、50 帧每秒约 2.6 GB）。"""
        self.dt = float(dt)
        self.names = names or [f"motion_{i:05d}" for i in range(len(motions))]
        self.manifest = manifest
        self.len = np.array([len(m) for m in motions])
        self.start = np.concatenate([[0], np.cumsum(self.len)[:-1]])
        self.q = np.concatenate([np.asarray(m, np.float32) for m in motions])
        norm = np.linalg.norm(self.q[:, 3:7], axis=1, keepdims=True)
        if not np.isfinite(self.q).all() or (norm < 1e-6).any():
            bad = np.flatnonzero((norm[:, 0] < 1e-6) | ~np.isfinite(self.q).all(1))
            which = sorted({self.names[int(np.searchsorted(self.start, i, side="right") - 1)] for i in bad[:1000]})
            raise ValueError(f"动作数据里有无效帧（根朝向四元数为零或含 NaN）：{len(bad)} 帧，涉及 {which[:5]}")
        self.q[:, 3:7] /= norm
        self.D = self.q.shape[1]
        self.nj = self.D - 7

    @classmethod
    def from_any4hdmi(cls, root, max_motions=None, seed=0):
        """root：一个数据集根目录，或若干个根目录的列表。帧率不同的数据集统一重采样到其中最小的帧间隔。
        max_motions：每个数据集最多随机取多少条。只读一个数据集时保留它的 manifest 和文件相对路径。"""
        roots = [root] if isinstance(root, (str, Path)) else list(root)
        loaded = []
        for r in roots:
            r = Path(r)
            man = json.loads((r / "manifest.json").read_text(encoding="utf-8"))
            sub = r / man.get("motions_subdir", "motions")
            files = sorted(sub.rglob("*.npz"))
            assert files, f"no motion npz under {sub}"
            if max_motions is not None and len(files) > max_motions:
                pick = np.random.default_rng(seed).choice(len(files), max_motions, replace=False)
                files = [files[i] for i in sorted(pick)]
            motions, names = [], []
            for f in files:
                m = np.load(f, allow_pickle=False)["qpos"]
                if len(m) >= 2:
                    motions.append(m); names.append(str(f.relative_to(sub)))
            loaded.append((man, motions, names, r.name))
        dt = min(float(man["timestep"]) for man, *_ in loaded)
        if len(loaded) == 1:
            man, motions, names, _ = loaded[0]
            return cls(motions, dt, names, man)
        motions, names = [], []
        for man, ms, ns, rname in loaded:
            src = float(man["timestep"])
            motions += ms if abs(src - dt) < 1e-9 else [_resample(m, src, dt) for m in ms]
            names += [f"{rname}/{n}" for n in ns]
        dims = {m.shape[1] for m in motions}
        assert len(dims) == 1, f"各数据集的 qpos 维度不一致：{dims}"
        return cls(motions, dt, names, None)

    def motion(self, i):
        return self.q[self.start[i]:self.start[i] + self.len[i]].astype(np.float64)

    def duration(self, i=None):
        d = (self.len - 1) * self.dt
        return d if i is None else d[i]

    def at(self, mid, t):
        """mid (B,) 动作编号，t (B, K) 秒 → qpos (B, K, D)。超出范围的时刻取首帧或末帧。
        位置和关节角线性插值；四元数做符号对齐后线性插值再归一化。"""
        mid = np.asarray(mid)
        f = np.clip(np.asarray(t, np.float64) / self.dt, 0, (self.len[mid] - 1)[:, None])
        i0 = np.floor(f).astype(int)
        i1 = np.minimum(i0 + 1, (self.len[mid] - 1)[:, None])
        a = (f - i0)[..., None]
        q0 = self.q[self.start[mid][:, None] + i0].astype(np.float64)
        q1 = self.q[self.start[mid][:, None] + i1].astype(np.float64)
        out = (1 - a) * q0 + a * q1
        sgn = np.where((q0[..., 3:7] * q1[..., 3:7]).sum(-1, keepdims=True) < 0, -1.0, 1.0)
        qq = (1 - a) * q0[..., 3:7] + a * sgn * q1[..., 3:7]
        out[..., 3:7] = qq / np.linalg.norm(qq, axis=-1, keepdims=True)
        return out


def save_any4hdmi(root, lib: MotionLib, motions, dataset_name, source):
    """把 motions（与 lib 一一对应、帧数相同）写成一个新的 any4hdmi 数据集，文件相对路径与原数据集相同。"""
    root = Path(root)
    man = dict(lib.manifest or {})
    sub = man.get("motions_subdir", "motions")
    for name, m in zip(lib.names, motions):
        p = root / sub / name
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(p, qpos=np.asarray(m, np.float32))
    man.update(dataset_name=dataset_name, motions_subdir=sub, timestep=lib.dt, qpos_dim=lib.D,
               num_motions=len(motions), source=source, format_version=man.get("format_version", 2))
    if "mjcf" in man and lib.manifest is not None and not str(man["mjcf"]).startswith(("/", "hf://", "http")):
        man["_note_mjcf"] = "mjcf 是相对原数据集根目录的路径，换目录后请改成绝对路径或拷贝模型文件"
    (root / "manifest.json").write_text(json.dumps(man, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
