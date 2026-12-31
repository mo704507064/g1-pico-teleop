import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import fix_deploy_yaml as F  # noqa: E402

STUDENT = [-8, -4, -2, 0, 1, 2, 3]
TEACHER = [-8, -4, -2, 0, 1, 2, 3, 4, 8, 12, 16]


def _exported(late=True):
    """按 MimicLite play.py 导出的样子造一份配置：观测项原样拷贝，motion.future_steps 是教师的窗口。"""
    pre = "mimic_lite.late_" if late else "mimic_lite."
    return {
        "observation": {
            "command": {
                "ref_root_pos_future_local": {"_target_": pre + "ref_body_pos_future_local", "body_names": "pelvis", "future_steps": list(STUDENT), "noise_std": 0.002},
                "ref_root_ori_future_b": {"_target_": pre + "ref_root_ori_future_b", "future_steps": list(STUDENT), "noise_std": 0.02},
                "ref_joint_pos_future": {"_target_": pre + "ref_joint_pos_future", "future_steps": list(STUDENT), "noise_std": 0.01},
            },
            "policy": {"joint_pos_history": {"_target_": "mimic_lite.joint_pos_history", "history_steps": [0, 1, 2]}},
        },
        "joint_kp": {"a": 1.0}, "action_scale": [0.5, 0.25],
        "motion": {"future_steps": list(TEACHER), "root_body_name": "pelvis", "joint_names": ["a", "b"]},
    }


def test_window_shrinks_to_what_the_student_uses_and_names_are_restored():
    src = _exported()
    out, notes = F.fix(src)
    assert out["motion"]["future_steps"] == STUDENT                     # 延迟从 16 步降到 3 步
    assert [t["_target_"] for t in out["observation"]["command"].values()] == [
        "mimic_lite.ref_body_pos_future_local", "mimic_lite.ref_root_ori_future_b", "mimic_lite.ref_joint_pos_future"]
    assert src["motion"]["future_steps"] == TEACHER                     # 输入没有被改
    # 其余内容原样保留
    for key in ("joint_kp", "action_scale"):
        assert out[key] == src[key]
    assert out["observation"]["policy"] == src["observation"]["policy"]
    assert out["motion"]["joint_names"] == ["a", "b"]
    for term_out, term_src in zip(out["observation"]["command"].values(), src["observation"]["command"].values()):
        assert {k: v for k, v in term_out.items() if k != "_target_"} == {k: v for k, v in term_src.items() if k != "_target_"}
    assert any("320 ms -> 60 ms" in n for n in notes)


def test_plain_export_only_changes_the_window():
    src = _exported(late=False)
    out, _ = F.fix(src)
    src["motion"]["future_steps"] = STUDENT
    assert out == src
    again, _ = F.fix(out)                                               # 再跑一次不变
    assert again == out


def test_rejects_inconsistent_configs():
    bad = _exported(); bad["motion"]["future_steps"] = [-8, -4, -2, 0, 1, 2]      # 观测项要 +3，窗口里没有
    with pytest.raises(ValueError):
        F.fix(bad)
    with pytest.raises(ValueError):
        F.fix({"observation": {}, "motion": {"future_steps": [0, 1]}})
    with pytest.raises(ValueError):
        F.fix({"observation": {"command": {}}})


def test_command_line_writes_a_new_file(tmp_path):
    p = tmp_path / "policy-abc-100.yaml"
    p.write_text(yaml.safe_dump(_exported(), sort_keys=False))
    out = F.main([str(p)], printer=lambda *_: None)
    assert out.name == "policy-abc-100-deploy.yaml" and yaml.safe_load(out.read_text())["motion"]["future_steps"] == STUDENT
    assert yaml.safe_load(p.read_text())["motion"]["future_steps"] == TEACHER
