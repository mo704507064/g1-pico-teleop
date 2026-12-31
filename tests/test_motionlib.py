

def test_invalid_frames_are_rejected():
    import numpy as np
    import pytest
    from qlead.motionlib import MotionLib
    q = np.zeros((4, 36)); q[:, 3] = 1.0
    MotionLib([q], 0.02)
    bad = q.copy(); bad[2, 3:7] = 0.0
    with pytest.raises(ValueError):
        MotionLib([bad], 0.02)
    bad = q.copy(); bad[1, 10] = np.nan
    with pytest.raises(ValueError):
        MotionLib([bad], 0.02)
