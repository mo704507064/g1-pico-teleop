import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
import pico2g1.rotonet as RN
import rubber_pairs as RP
from tests.test_low_pose import body
from to_partymimic import G1_JOINTS, ROOT


def ds(root, clips, link=()):
    os.makedirs(root / "motions" / "d"); json.dump(dict(timestep=0.03, qpos_names=ROOT + G1_JOINTS, motions_subdir="motions"), open(root / "manifest.json", "w"))
    for n, q in clips.items():
        f = root / "motions" / "d" / f"{n}.npz"
        os.symlink(link[n], f) if n in link else np.savez(f, qpos=q)


def test_only_resolved_clips_change(tmp_path):
    r = np.random.default_rng(0); Q = {n: r.normal(size=(20, 36)).astype(np.float32) for n in "abc"}; new = {n: q + np.float32(0.1) for n, q in Q.items()}
    ds(tmp_path / "old" / "roto_x", Q); ds(tmp_path / "new" / "roto_x", new, {"c": tmp_path / "old/roto_x/motions/d/c.npz"}); os.makedirs(tmp_path / "pairs")
    np.savez(tmp_path / "pairs/d__a.npz", P=np.ones((5, 17, 3)), qpos=Q["a"], leg=0.8); np.savez(tmp_path / "pairs/d__b.npz", P=np.ones((5, 17, 3)), qpos=Q["b"][:-3], leg=0.8)      # b 的帧数对不上
    np.savez(tmp_path / "pairs/d__c.npz", P=np.ones((5, 17, 3)), qpos=Q["c"], leg=0.8)
    n, bad = RP.build(str(tmp_path / "pairs"), [str(tmp_path / "old/roto_x")], [str(tmp_path / "new/roto_x")], str(tmp_path / "out"), printer=lambda s: None)
    L = lambda n: np.load(tmp_path / "out" / f"d__{n}.npz")
    assert n == 1 and bad == ["d/b"] and np.allclose(L("a")["qpos"], new["a"]) and float(L("a")["leg"]) == 0.8 and L("a")["P"].shape == (5, 17, 3)
    assert os.path.islink(tmp_path / "out/d__b.npz") and np.array_equal(L("c")["qpos"], Q["c"]) and np.array_equal(np.load(tmp_path / "pairs/d__a.npz")["qpos"], Q["a"])


def test_boost_takes_more_of_named_clips():
    ps = [body(T=6000, name="walk"), body(T=300, name="pushAndFall1")]; n = {}
    for share in (0.0, 0.3):
        S = RN.ChainSampler(ps, seed=0, boost="fall", boost_share=share)
        S.batch(512); n[share] = S.boost_share
    assert n == {0.0: 0.0, 0.3: 0.3} and S.boost_w[1] == 1.0 and S.boost_w[0] == 0.0
    assert RN.ChainSampler(ps, seed=0, boost="xyz", boost_share=0.3).boost_share == 0.0       # 一段都不符合：等于没开
