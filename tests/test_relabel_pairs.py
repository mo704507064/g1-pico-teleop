import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
import relabel_pairs as P


def _q(x=0.0, n=31):
    q = np.zeros((n, 36), np.float32); q[:, 3] = 1; q[:, 2] = 0.8; q[:, 25] = x; return q


def test_relabel(tmp_path):
    g = "roto_x"; L, B, S, I = (tmp_path / x for x in ("lab", "base", "solved", "lists")); pr = tmp_path / "p"; pr.mkdir(); I.mkdir(); (S / g).mkdir(parents=True); cols = list(P.ROOT + P.G1_JOINTS)
    for D in (L, B):
        (D / g / "motions/a").mkdir(parents=True); json.dump(dict(timestep=1 / 30, qpos_names=cols), open(D / g / "manifest.json", "w"))
    for k, lab, base, pair in (("solved", 0.0, 0.0, 0.0), ("later", 0.0, 0.1, 0.0), ("differs", 0.0, 0.0, 0.5), ("legs", 0.0, 0.0, 0.0), ("same", 0.0, None, 0.0)):
        np.savez(L / g / f"motions/a/{k}.npz", qpos=_q(lab)); pq = _q(pair); pq[:, 10] = pair; np.savez(pr / f"a__{k}.npz", qpos=pq, human=np.arange(3)); f = B / g / f"motions/a/{k}.npz"
        os.symlink(L / g / f"motions/a/{k}.npz", f) if base is None else np.savez(f, qpos=_q(base))
    legs = _q(0.2); legs[:, 10] = 1.0
    for k, q in (("solved", _q(0.2)), ("differs", _q(0.2)), ("legs", legs)):
        np.savez(S / g / f"a__{k}.npz", qpos=q, fps=30.0, joint_names=["root"] + list(P.G1_JOINTS))
    (S / f"{g}_clean.jsonl").write_text("".join(json.dumps(dict(name=f"{g}__a__{k}", status="ok")) + "\n" for k in ("solved", "differs", "legs"))); (I / f"{g}.txt").write_text("a/solved\na/differs\na/legs\n")
    R = dict((s[3:-4], r) for r, s in P.main(["--pairs", str(pr), "--labels", str(L / g), "--base", str(B / g), "--solved", str(S), "--lists", str(I), "--out", str(tmp_path / "o"), "--workers", "1"], printer=lambda *_: None))
    v = lambda k: float(np.load(tmp_path / f"o/a__{k}.npz")["qpos"][5, 25]); assert R == dict(solved="换了", later="换了", differs="和原标签对不上", legs="变化太大")
    assert np.allclose([v("solved"), v("later"), v("differs"), v("legs"), v("same")], [0.2, 0.1, 0.5, 0.0, 0.0]) and np.array_equal(np.load(tmp_path / "o/a__solved.npz")["human"], np.arange(3))


def test_carry_keeps_unchanged_motion():
    """重解没有改动时，放回原时间轴必须和原来一样，结尾也不能停住；四元数中途翻号也要对。"""
    dt = 0.038249
    for n in range(60, 120, 7):
        t = np.arange(n) * dt; b = _q(n=n).astype(float); b[:, 0] = 1.5 * t; b[:, 10] = 0.8 * np.sin(12 * t); a = 2.0 * t; b[:, 3], b[:, 6] = np.cos(a / 2), np.sin(a / 2); b[n // 2:, 3:7] *= -1
        t0 = np.arange(int(t[-1] * 30 + 1e-9) + 1) / 30; x = P.interp(b, t, t0); v = P.carry(b, t, x, t0); assert np.abs(np.delete(v - b, [3, 4, 5, 6], 1)).max() < 1e-9 and np.abs((v[:, 3:7] * b[:, 3:7]).sum(1)).min() > 1 - 1e-9
        y = x.copy(); y[:, 25] += 0.3; assert np.abs(P.carry(b, t, y, t0)[:, 25] - 0.3).max() < 1e-9 and P.judge(P._smooth(b), P.carry(b, t, y, t0))[0] == ""


def test_aligned_allows_one_arm():
    a = _q().astype(float); q = a.copy(); q[:, 30] += 0.3; assert P.aligned(a, q)
    q[:, 23] += 0.3; assert not P.aligned(a, q)
    q = a.copy(); q[:, 10] += 0.1; assert not P.aligned(a, q) and not P.aligned(a, a[:-1])
