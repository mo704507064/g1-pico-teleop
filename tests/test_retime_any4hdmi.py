"""tools/retime_any4hdmi.py：把 roto 数据集的时间轴标回真人实际时间。"""
import importlib.util
import json
import math
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("retime_any4hdmi", ROOT / "tools" / "retime_any4hdmi.py")
T = importlib.util.module_from_spec(spec)
spec.loader.exec_module(T)


def _dataset(tmp_path):
    m = {"format_version": 2, "dataset_name": "roto_g1", "timestep": 1 / 30, "num_motions": 3, "total_hours": 215.5, "source": {"fps": 30.0}}
    (tmp_path / "manifest.json").write_text(json.dumps(m))
    return m


def test_retime_changes_only_the_time_axis_and_can_be_undone(tmp_path):
    m0 = _dataset(tmp_path)
    msgs = []
    m = T.main([str(tmp_path), "--scale", "0.7612"], printer=msgs.append)
    assert abs(m["timestep"] - 1 / (30 * math.sqrt(0.7612))) < 1e-12 and abs(1000 * m["timestep"] - 38.21) < 0.01
    assert abs(m["total_hours"] - 215.5 / math.sqrt(0.7612)) < 1e-9          # 同样的帧数，时长变成 1/√s 倍
    assert m["source"] == m0["source"] and m["num_motions"] == 3
    assert json.loads((tmp_path / "manifest.json.bak").read_text()) == m0
    assert any("38.2" in s and "87.2%" in s for s in msgs)
    with pytest.raises(SystemExit):                                          # 不能改两次
        T.main([str(tmp_path), "--scale", "0.7612"], printer=msgs.append)
    back = T.main([str(tmp_path), "--undo"], printer=msgs.append)
    assert abs(back["timestep"] - 1 / 30) < 1e-15 and abs(back["total_hours"] - 215.5) < 1e-9 and "retime" not in back


def test_retime_needs_a_plausible_scale(tmp_path):
    _dataset(tmp_path)
    with pytest.raises(SystemExit):
        T.main([str(tmp_path)], printer=lambda *_: None)
    with pytest.raises(SystemExit):
        T.main([str(tmp_path), "--scale", "30"], printer=lambda *_: None)
