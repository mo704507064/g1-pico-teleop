import os, re, sys

import numpy as np

R = os.path.join(os.path.dirname(__file__), ".."); sys.path.insert(0, os.path.join(R, "tools"))


def test_final_robot_binding_is_left_right_symmetric():
    z = np.load(os.path.join(R, "assets", "g1_final", "retarget_slots.npz")); b = [str(x) for x in z["body_names"]]; other = lambda n: re.sub("^(left|right)", lambda m: "right" if m[1] == "left" else "left", n); S = np.array([1.0, -1.0, 1.0])
    key = lambda n, p, c: (n, *np.round(p * 1e5).astype(int), round(float(c), 6)); a = sorted(key(n, p, c) for n, p, c in zip(b, z["local_pos"], z["point_costs"])); m = sorted(key(other(n), p * S, c) for n, p, c in zip(b, z["local_pos"], z["point_costs"])); assert a == m
    s = np.load(os.path.join(R, "assets", "g1_final", "soma_targets.npz")); assert np.array_equal(s["slot_ids"], z["slot_ids"]) and len(set(z["slot_ids"].tolist())) == len(b) and np.allclose(s["slot_bary"].sum(1), 1, atol=1e-5) and set(s["normal_slot"].tolist()) == set(range(len(b)))


def test_fifty_hz_is_smooth_and_keeps_length():
    from to_partymimic import resample
    import retarget_finish as F
    dt = 1 / (30 * np.sqrt(0.7612)); t = np.arange(80) * dt; f = lambda t: np.sin(2 * np.pi * 1.5 * t); q = np.zeros((80, 36)); q[:, 3] = 1; q[:, 7:] = f(t)[:, None]; a, b = F.to_50hz(q, dt), resample(q, dt); x = np.arange(len(a)) / 50
    assert len(a) == len(b) and np.abs(a[:, 7] - f(x)).max() < 0.15 * np.abs(b[:, 7] - f(x)).max() and np.allclose(np.linalg.norm(a[:, 3:7], axis=1), 1); acc = lambda y: np.abs(np.diff(y[:, 7], 2) * 2500 - np.diff(f(x), 2) * 2500).max(); assert acc(a) < 0.3 * acc(b)
    assert F.to_50hz(q, dt, np.full(29, -0.5), np.full(29, 0.5))[:, 7:].max() == 0.5
