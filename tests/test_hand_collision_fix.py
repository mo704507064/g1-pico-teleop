import json
import os
import sys
from types import SimpleNamespace as NS

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
import hand_collision_fix as H


def _q(n=31):
    q = np.zeros((n, 36)); q[:, 3] = 1; q[:, 2] = 0.8; return q


def _dataset(tmp_path, keys):
    ds = tmp_path / "roto_x"; (ds / "motions").mkdir(parents=True); json.dump(dict(timestep=1 / 30, qpos_names=list(H.ROOT + H.G1_JOINTS)), open(ds / "manifest.json", "w"))
    for k in keys:
        p = ds / "motions" / (k + ".npz"); p.parent.mkdir(parents=True, exist_ok=True); np.savez(p, qpos=_q())
    return ds


def test_list_takes_only_bad_clips(tmp_path):
    ds = _dataset(tmp_path, ["a/ok", "a/hand", "a/floor"]); c = tmp_path / "c.csv"
    c.write_text("key,sec,pen,coll\nroto_x__a__ok,1,1,2\nroto_x__a__hand,1,1,30\nroto_x__a__floor,1,9,0\n原版（没过 roto）roto_x__a__ok,1,50,50\n", encoding="utf-8")
    H.make_lists(NS(csv=str(c), out=str(tmp_path / "l"), dataset=[str(ds)]), printer=lambda *_: None)
    assert (tmp_path / "l" / "roto_x.txt").read_text().split() == ["a/floor", "a/hand"]
    c.write_text("key,sec,pen,coll\nroto_x__missing,1,1,30\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        H.make_lists(NS(csv=str(c), out=str(tmp_path / "l"), dataset=[str(ds)]), printer=lambda *_: None)


def test_pick_keeps_good_and_rejects_bad(tmp_path):
    keys = ["a/good", "a/legs", "a/none"]; ds = _dataset(tmp_path, keys); so = tmp_path / "s"; (so / "roto_x").mkdir(parents=True); (tmp_path / "l.txt").write_text("\n".join(keys) + "\n")
    good, legs = _q(), _q(); good[:, 25] = 0.2; legs[:, 10] = 1.0
    for n, q in (("a__good", good), ("a__legs", legs)):
        np.savez(so / "roto_x" / (n + ".npz"), qpos=q, fps=30.0, joint_names=["root"] + list(H.G1_JOINTS))
    (so / "roto_x_clean.jsonl").write_text("".join(json.dumps(dict(name="roto_x__" + n, status="ok")) + "\n" for n in ("a__good", "a__legs")))
    n, bad = H.pick(NS(dataset=str(ds), solved=str(so), list=str(tmp_path / "l.txt"), out=str(tmp_path / "f")), printer=lambda *_: None)
    assert n == 1 and [b[0] for b in bad] == ["a/legs", "a/none"] and np.allclose(np.load(tmp_path / "f/roto_x/motions/a/good.npz")["qpos"], good)
