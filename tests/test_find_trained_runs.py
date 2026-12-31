import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import find_trained_runs as F  # noqa: E402


def _make(root, name, patches, finished=3):
    for i, st in enumerate(("train", "adapt", "finetune")):
        d = root / "outputs" / "2026-12-10" / name / "stages" / f"{i + 1:02d}-{st}"
        (d / ".hydra").mkdir(parents=True)
        (d / ".hydra" / "overrides.yaml").write_text(
            "- task=tracking-base\n- task/robot=g1\n- backend=mjlab\n- task/motion=g1/lafan\n- task.num_envs=4096\n"
            f"- +exp=ppo_roa/{st}\n- +task/patches=[{patches}]\n- total_iters=2000\n- algo.train_every=32\n"
            f"- hydra.run.dir={d}\n- checkpoint_path=/x/prev.pt\n- wandb.id=abc_{st}\n- wandb.mode=disabled\n")
        if i < finished:
            (d / "checkpoint_latest.pt").write_bytes(b"x")


def test_finds_runs_and_builds_eval_commands(tmp_path):
    _make(tmp_path, "10-00-00-train-sequential", "teacher_future_t16,root_window_xyz")
    _make(tmp_path, "10-05-00-train-sequential", "teacher_future_t16,root_window_xyz,student_f3")
    _make(tmp_path, "11-00-00-train-sequential", "teacher_future_t16,root_window_xyz,student_f1", finished=2)
    msgs = []
    found = F.main([str(tmp_path), "--motion", "g1/lafan", "--num_envs", "256"], printer=msgs.append)
    text = "\n".join(msgs)
    assert len(found) == 2                                              # 没跑完的那次不给评估命令
    assert "原版窗口（80 ms）" in text and "student_f3" in text and "这次训练没有跑完" in text
    for run_dir, cmd, out_json in found:
        assert "scripts/eval.py" in cmd and "+exp=ppo_roa/finetune" in cmd and "task/robot=g1" in cmd and "task/motion=g1/lafan" in cmd
        assert "task.num_envs=256" in cmd and "task.num_envs=4096" not in cmd
        assert "total_iters" not in cmd and "wandb" not in cmd and "hydra.run.dir" not in cmd and "/x/prev.pt" not in cmd
        assert f"checkpoint_path={run_dir}/stages/03-finetune/checkpoint_latest.pt" in cmd
        assert out_json == os.path.join(run_dir, "eval_summary.json")
    assert sum("student_f3" in c for _, c, _ in found) == 1
    assert "'+task/patches=[teacher_future_t16,root_window_xyz,student_f3]'" in "\n".join(c for _, c, _ in found)


def test_run_that_stopped_after_the_first_stage_is_not_offered_for_evaluation(tmp_path):
    """真实遇到的情况：只建了 01-train 目录并且有检查点（试跑），不能当成训练完的模型。"""
    d = tmp_path / "outputs" / "2026-12-18" / "09-41-42-train-sequential" / "stages" / "01-train"
    (d / ".hydra").mkdir(parents=True)
    (d / ".hydra" / "overrides.yaml").write_text("- task=tracking-base\n- +exp=ppo_roa/train\n- +task/patches=[teacher_future_t16,root_global_xyz,student_f0]\n")
    (d / "checkpoint_latest.pt").write_bytes(b"x")
    msgs = []
    assert F.main([str(tmp_path)], printer=msgs.append) == []
    assert any("只跑到 01-train" in m for m in msgs) and not any("评估命令" in m for m in msgs)


def test_reports_when_nothing_is_found(tmp_path):
    msgs = []
    assert F.main([str(tmp_path)], printer=msgs.append) == [] and "没有找到" in msgs[0]


def test_training_motion_set_is_reported_and_kept_unless_overridden(tmp_path):
    """真实遇到的情况：训练用的是 lafan_hf（数据在 Hugging Face 缓存里），评估时被 --motion g1/lafan 换成了一个本地不存在的目录。"""
    base = tmp_path / "outputs" / "2026-12-17" / "17-12-12-train-sequential" / "stages"
    for st, exp in (("01-train", "train"), ("02-adapt", "adapt"), ("03-finetune", "finetune")):
        d = base / st
        (d / ".hydra").mkdir(parents=True)
        (d / ".hydra" / "overrides.yaml").write_text(f"- task=tracking-base\n- task/motion=g1/lafan_hf\n- +exp=ppo_roa/{exp}\n")
        (d / "checkpoint_latest.pt").write_bytes(b"x")
    msgs = []
    (_, cmd, _), = F.main([str(tmp_path)], printer=msgs.append)
    assert "task/motion=g1/lafan_hf" in cmd and any("训练用的动作集：g1/lafan_hf" in m for m in msgs)
    assert not any("注意" in m for m in msgs)
    msgs = []
    (_, cmd, _), = F.main([str(tmp_path), "--motion", "g1/lafan"], printer=msgs.append)
    assert "task/motion=g1/lafan" in cmd and "lafan_hf" not in cmd
    assert any("和训练时不同" in m for m in msgs)
