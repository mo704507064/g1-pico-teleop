"""断流处理：没断流时原样返回；断流时忽略网络盲猜；恢复后平滑接回并完全回到网络输出。"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from pico2g1 import gap_hold as G


def seq(n=80):
    t = np.arange(n) * .02; h = .5 * .8 * t; q = np.zeros((n, 36)); q[:, 0] = .8 * t; q[:, 2] = .75; q[:, 3], q[:, 6] = np.cos(h), np.sin(h); q[:, 7:] = .4 * np.sin(4 * t)[:, None]
    return q


def test_untouched_without_gap():
    q = seq(); assert np.array_equal(G.run(q, np.full(len(q), .03)), q)


def test_gap_is_smooth_and_returns():
    q = seq(); bad = q.copy(); age = np.full(len(q), .02); age[30:38] = np.linspace(.06, .17, 8); bad[30:38, 7:] += np.linspace(.1, .9, 8)[:, None]; bad[30:38, 3:7] *= -1
    o = G.run(bad, age); step = lambda x: np.abs(np.diff(x[:, 7:], axis=0)).max(); assert step(bad) > .8 and step(o) < .2
    assert np.array_equal(o[:30], q[:30]) and np.allclose(o[43:], q[43:]) and np.allclose(np.linalg.norm(o[:, 3:7], axis=1), 1)
    assert np.abs([G.rel(a[3:7], b[3:7]) for a, b in zip(o[1:], o[:-1])]).max() < .06      # 四元数换号不会引起转动
