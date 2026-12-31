"""tools/training_curves.py：从 wandb 的本地记录和 metrics.jsonl 里读训练曲线。"""
import importlib.util
import json
import math
import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("training_curves", ROOT / "tools" / "training_curves.py")
T = importlib.util.module_from_spec(spec)
spec.loader.exec_module(T)


def _curve(i, n):                       # 先快后慢地下降，最后走平在 0.05
    return 0.05 + 0.2 * math.exp(-8 * i / n)


def test_reads_metrics_jsonl_and_reports_a_flat_tail(tmp_path):
    d = tmp_path / "outputs" / "run1"
    d.mkdir(parents=True)
    n = 400
    with open(d / "metrics.jsonl", "w") as f:
        for i in range(n):
            f.write(json.dumps({"iteration": i, "reward.tracking_metrics/joint_pos": _curve(i, n), "note": "x",
                                "train/stats/termination/body_pos_error": 0.5 - 0.001 * i, "performance/iter_time": 1.0}) + "\n")
    msgs = []
    (path, keys, out), = T.main([str(tmp_path), "--out", str(tmp_path / "curves")], printer=msgs.append)
    assert keys == ["reward.tracking_metrics/joint_pos", "train/stats/termination/body_pos_error"]   # 默认不打印耗时类的量
    line = next(m for m in msgs if m.strip().startswith("reward.tracking_metrics/joint_pos"))
    change = float(line.split()[-1].rstrip("%"))
    assert abs(change) < 1.0                                    # 末段已经走平
    line = next(m for m in msgs if m.strip().startswith("train/stats/termination"))
    assert float(line.split()[-1].rstrip("%")) < -20            # 这一项还在明显下降
    rows = list(open(out))
    assert rows[0].startswith("iteration,") and 300 <= len(rows) <= 401


def test_reads_an_offline_wandb_run(tmp_path, monkeypatch):
    wandb = pytest.importorskip("wandb")
    monkeypatch.setenv("WANDB_MODE", "offline")
    monkeypatch.setenv("WANDB_SILENT", "true")
    run = wandb.init(project="t", mode="offline", dir=str(tmp_path), id="abc123_G1TrackBase_train")
    n = 200
    for i in range(n):
        run.log({"reward.tracking_metrics/joint_pos": _curve(i, n), "train/stats/termination/root_ori_error": 0.1, "text": "skip"}, step=i)
    run.finish()
    files = T.find_sources(str(tmp_path))
    assert len(files) == 1 and files[0].endswith(".wandb")
    label, series = T.read_wandb(files[0])
    assert "abc123_G1TrackBase_train" in label
    got = series["reward.tracking_metrics/joint_pos"]
    assert len(got) == n and abs(got[0] - _curve(0, n)) < 1e-9 and abs(got[n - 1] - _curve(n - 1, n)) < 1e-9
    assert "text" not in series
    msgs = []
    done = T.main([str(tmp_path), "--out", str(tmp_path / "curves")], printer=msgs.append)
    assert done and os.path.exists(done[0][2])
    msgs = []
    T.main([str(tmp_path), "--list"], printer=msgs.append)
    assert any("reward.tracking_metrics/joint_pos  (200 轮)" in m for m in msgs)


def test_says_so_when_nothing_is_found(tmp_path):
    msgs = []
    assert T.main([str(tmp_path)], printer=msgs.append) == []
    assert "没有找到训练记录" in msgs[0]
