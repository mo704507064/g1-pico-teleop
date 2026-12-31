"""短前瞻的外推：匀速平移、匀速转动、匀速关节运动必须被精确还原；四元数正负号不影响结果。"""
import os
import sys

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "integration", "partymimic"))
import short_lookahead as SL


def test_constant_motion_is_extended_exactly():
    t = torch.arange(12, dtype=torch.float64); half = 0.5 * (0.3 + 0.04 * t); q = torch.stack((torch.cos(half), 0 * t, 0.6 * torch.sin(half), 0.8 * torch.sin(half)), -1)
    p = torch.stack((0.02 * t, 0.5 - 0.01 * t, 0.7 + 0 * t), -1); jp = torch.outer(t, torch.linspace(-0.02, 0.02, 29, dtype=torch.float64)) + 0.1; rr = torch.cat((p, q), -1)
    for W in (2, 3, 4):
        J, R = SL.extend(jp[: W + 1], rr[: W + 1], 11 - W); assert J.shape == (12, 29) and (J - jp).abs().max() < 1e-9 and (R - rr).abs().max() < 1e-9
        f = rr[: W + 1].clone(); f[-1, 3:] *= -1; R2 = SL.extend(jp[: W + 1], f, 11 - W)[1]; d = (R2[W + 1:, 3:] * rr[W + 1:, 3:]).sum(-1).abs(); assert (d - 1).abs().max() < 1e-9
