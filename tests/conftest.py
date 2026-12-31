import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
TOY = str(ROOT / "tests" / "toy_robot.xml")
torch.set_num_threads(2)


@pytest.fixture(scope="session")
def toy_model():
    from pico2g1.robot_fk import load_kinematic_model
    return load_kinematic_model(TOY)


@pytest.fixture(scope="session")
def toy_data(tmp_path_factory, toy_model):
    """合成的训练集和验证集（any4hdmi 格式）。"""
    from qlead.synth import write_dataset
    d = tmp_path_factory.mktemp("data")
    write_dataset(d / "train", toy_model, n=40, seconds=12, seed=0, mjcf=TOY)
    write_dataset(d / "val", toy_model, n=4, seconds=12, seed=9, mjcf=TOY)
    return d


@pytest.fixture(scope="session")
def toy_ckpt(tmp_path_factory, toy_data):
    """在玩具机器人上训练几百步的预测器检查点（只为测试流程，不代表精度）。"""
    from qlead import train
    out = tmp_path_factory.mktemp("run")
    argv = sys.argv
    sys.argv = ["train", "--data", str(toy_data / "train"), "--val", str(toy_data / "val"), "--mjcf", TOY, "--out", str(out),
                "--steps", "400", "--batch", "256", "--d", "128", "--layers", "2", "--eval_every", "200", "--device", "cpu"]
    try:
        train.main()
    finally:
        sys.argv = argv
    return str(out / "best.pt")


# 公开仓库里没有考试片段和 sim2real 的补丁（见 README“没有放进来的”）：要用到它们的测试自动跳过；放回去就会照常跑
EXAM = "integration/partymimic/exam_"
NEED = {"test_g1_motor_limits.py": {"test_settled_settings_agree_across_patch_and_tools": "integration/sim2real/sim2real_90hz.patch"},
        "test_leg_clear.py": {"test_solver_keeps_feet_where_asked": EXAM + "new", "test_made_clips_are_narrow_and_legs_stay_apart": EXAM + "cross"}, "test_policy_exam.py": {"test_real_paper_is_complete": EXAM + "real"},
        "test_stress.py": {n: EXAM + "real" for n in ("test_gap_only_changes_the_gap_and_the_blend", "test_gap_is_smooth_and_longer_gaps_are_worse", "test_lateness_of_a_shifted_motion", "test_flights_and_fullness", "test_move_cases_find_their_clips")}}


def pytest_collection_modifyitems(items):
    for t in items:
        p = NEED.get(os.path.basename(str(t.fspath)), {}).get(t.name.split("[")[0])
        if p and not os.path.exists(ROOT / p):
            t.add_marker(pytest.mark.skip(reason=f"仓库里没有 {p}"))
