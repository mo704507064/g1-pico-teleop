"""用 MimicLite 自己的训练类核对 future_head.patch，并用它自己的配置树核对新增的配置文件。没有 MimicLite 源码时跳过。

需要的环境变量见 tests/mimiclite_paths.py；MIMICLITE_DIR 要指向打过 future_head.patch 的那一份。
"""
import os
import shutil
import sys
import warnings
from pathlib import Path

import pytest
import yaml

from tests.mimiclite_paths import add_paths, stub_mjhub_if_missing

ROOT = Path(__file__).resolve().parent.parent
add_paths()
stub_mjhub_if_missing()
sys.path.insert(0, str(ROOT / "tools"))
try:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        import check_future_head as C
        import mimic_lite_learning.ppo_roa as P
except Exception as e:                                           # noqa: BLE001
    pytest.skip(f"MimicLite 的训练代码不可用：{type(e).__name__}: {e}", allow_module_level=True)
if "future_coef" not in P.PPOConfig.__dataclass_fields__:
    pytest.skip("mimic_lite_learning 没有打 future_head.patch", allow_module_level=True)

LONG = [-8, -4, -2, 0, 1, 2, 3, 4, 8, 12, 16]


def test_per_step_loss_layout():
    """每个参考步的损失：按“根位置 3 + 根朝向 6 + 关节 J”三块、每块逐步排列的布局拆开。"""
    import torch
    t, j = 4, 5
    step_value = torch.tensor([1.0, 2.0, 3.0, 4.0])
    blocks = [step_value[:, None].expand(t, w).reshape(-1) for w in (3, 6, j)]
    err2 = torch.cat(blocks)[None].expand(7, -1)
    assert torch.allclose(P.future_per_step_mse(err2, t), step_value)
    assert P.future_per_step_mse(err2, 5) is None                  # 维度对不上：不报每步损失
    assert P.future_per_step_mse(err2[:, : t * 9], t) is None      # 没有关节块


def test_future_head_in_the_real_training_class():
    out = C.run_checks(printer=lambda *_: None, iters=40)
    assert out["adapt_last"] < 0.5 * out["adapt_first"]
    assert set(out["adapt_per_step_last"]) == set(LONG)


def test_switch_off_is_identical_to_unpatched_code():
    orig, patched = os.environ.get("MIMICLITE_ORIG_DIR"), os.environ.get("MIMICLITE_DIR")
    if not (orig and patched):
        pytest.skip("需要 MIMICLITE_DIR（已打补丁）和 MIMICLITE_ORIG_DIR（未打补丁）")
    p, o = C.compare_with_original(patched, orig, os.environ.get("ACTIVE_ADAPTATION_DIR"))
    assert p == o and set(p) == {"train", "adapt", "finetune"}


def test_new_config_files_compose_in_the_real_config_tree(tmp_path):
    """把新增的配置拷进 MimicLite 配置树的一份副本，按三个阶段各合成一次：只应当比 v1_1_f3 多出预期的那几项。"""
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra
    from omegaconf import OmegaConf
    import mimic_lite_learning  # noqa: F401  注册 algo 配置

    src = Path(P.__file__).resolve().parent.parent / "cfg"
    if not src.is_dir():
        pytest.skip("找不到 MimicLite 的 cfg 目录")
    cfg_dir = tmp_path / "cfg"
    shutil.copytree(src, cfg_dir)
    ours = ROOT / "integration" / "mimiclite"
    for name in ("student_f3.yaml", "student_f3_late.yaml"):
        shutil.copy(ours / name, cfg_dir / "task" / "patches" / name)
    new = yaml.safe_load((ours / "stages" / "v1_1_f3_future.yaml").read_text(encoding="utf-8"))["stages"]
    base = yaml.safe_load((ours / "stages" / "v1_1_f3.yaml").read_text(encoding="utf-8"))["stages"]
    assert [s["name"] for s in new] == [s["name"] for s in base] == ["train", "adapt", "finetune"]

    def flat(node, prefix=""):
        if isinstance(node, dict):
            return {k2: v for k, sub in node.items() for k2, v in flat(sub, f"{prefix}{k}.").items()}
        return {prefix[:-1]: node}

    GlobalHydra.instance().clear()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with initialize_config_dir(config_dir=str(cfg_dir), version_base=None):
            for s_new, s_base in zip(new, base):
                common = ["task=tracking-base", "task/robot=g1", "backend=mjlab"]
                a = flat(OmegaConf.to_container(compose(config_name="train", overrides=common + s_new["overrides"]), resolve=False))
                b = flat(OmegaConf.to_container(compose(config_name="train", overrides=common + s_base["overrides"]), resolve=False))
                changed = {k for k in set(a) | set(b) if a.get(k, "<absent>") != b.get(k, "<absent>") and not k.startswith("hydra.")}
                expected = {"algo.future_coef", "algo.future_log_steps", "task.command._target_",
                            "task.observation.command.ref_joint_pos_future._target_", "task.observation.command.ref_root_ori_future_b._target_",
                            "task.observation.command.ref_root_pos_future_local._target_"}
                assert {k for k in changed if not k.startswith("task.command.late_")} == expected, sorted(changed)
                assert a["algo.future_coef"] == 0.5 and a["algo.future_log_steps"] == LONG
                assert a["task.command._target_"] == "mimic_lite.RobotTrackingLate" and a["task.command.late_step"] == 3
                # 教师的长指令仍然是读真值的原版观测项，不带噪声
                for term, target in (("ref_joint_pos_future", "mimic_lite.ref_joint_pos_future"), ("ref_root_ori_future_b", "mimic_lite.ref_root_ori_future_b"),
                                     ("ref_root_pos_future_local", "mimic_lite.ref_body_pos_future_local")):
                    assert a[f"task.observation.command_long.{term}._target_"] == target
                    assert a[f"task.observation.command_long.{term}.noise_std"] == 0.0
                    assert a[f"task.observation.command.{term}.future_steps"] == [-8, -4, -2, 0, 1, 2, 3]
    GlobalHydra.instance().clear()
