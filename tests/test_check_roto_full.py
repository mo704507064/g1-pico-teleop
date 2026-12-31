import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
import check_roto_full as C


def test_resample_matches_at_source_times():
    q = np.zeros((10, 36)); q[:, 3] = 1; q[:, 10] = np.arange(10) * 0.1
    o = C.resample(q, 1 / 30, np.arange(10) / 30); assert np.allclose(o, q)
    assert np.isclose(C.resample(q, 1 / 30, np.array([0.5 / 30]))[0, 10], 0.05)


def test_why_flags_each_kind():
    ok = dict(pen=1.0, over=0.0, speed=0.9, coll=2.0, hand=0.0, other=0.0, diff=0.01, len=0.0); assert C.why(ok) == ""
    assert "陷地" in C.why({**ok, "pen": 12}) and "超限" in C.why({**ok, "over": 2}) and "速度" in C.why({**ok, "speed": 1.4})
    assert "（手）" in C.why({**ok, "coll": 30, "hand": 30}) and "（不是手）" in C.why({**ok, "coll": 30, "other": 30})
    assert "差" in C.why({**ok, "diff": 3}) and C.why(dict(err="x")) == "x"
