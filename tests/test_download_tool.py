"""下载工具的逻辑检查（用假的 huggingface_hub，不联网）：地址解析、断线重试、链接和模型文件。"""
import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def _load_tool():
    spec = importlib.util.spec_from_file_location("download_any4hdmi", ROOT / "tools" / "download_any4hdmi.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_parse_hf_ref():
    tool = _load_tool()
    assert tool.parse_hf_ref("hf://elijahgalahad/g1_xmls@1c1d08/g1-mode_13_15.xml") == ("elijahgalahad/g1_xmls", "1c1d08", "g1-mode_13_15.xml")
    assert tool.parse_hf_ref("hf://a/b/sub/x.xml") == ("a/b", "main", "sub/x.xml")
    assert tool.parse_hf_ref("hf://a/b") == ("a/b", "main", "")


def test_download_with_retries(tmp_path, monkeypatch, capsys):
    tool = _load_tool()
    cache = tmp_path / "cache"
    calls = {"snap": 0, "file": []}

    def snapshot_download(repo_id, repo_type, revision):
        assert repo_type == "dataset"
        calls["snap"] += 1
        if calls["snap"] <= 2:
            raise ConnectionError("connection closed")              # 前两次断线
        if repo_id.endswith("broken"):
            raise FileNotFoundError("404")
        d = cache / repo_id.replace("/", "--")
        (d / "motions").mkdir(parents=True, exist_ok=True)
        qpos = np.zeros((5, 36), np.float32); qpos[:, 3] = 1.0
        np.savez(d / "motions" / "m.npz", qpos=qpos)
        (d / "manifest.json").write_text(json.dumps(dict(mjcf="hf://org/g1_xmls@abc/g1.xml", timestep=0.02, qpos_dim=36,
                                                         num_motions=1, total_hours=0.1)))
        return str(d)

    def hf_hub_download(repo_id, filename, revision, repo_type):
        calls["file"].append(repo_type)
        if repo_type == "model":
            raise FileNotFoundError("404")                          # 模型文件在 dataset 类型的仓库里
        assert (repo_id, filename, revision) == ("org/g1_xmls", "g1.xml", "abc")
        p = cache / "g1.xml"
        p.write_text("<mujoco/>")
        return str(p)

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(snapshot_download=snapshot_download, hf_hub_download=hf_hub_download))
    monkeypatch.setattr(tool.time, "sleep", lambda s: None)
    names, xml = tool.main(["--out", str(tmp_path / "out"), "--repos", "org/any4hdmi-g1-lafan", "org/any4hdmi-g1-real-pico", "org/broken", "--tries", "4"])
    assert names == ["g1-lafan", "g1-real-pico"]                    # 断线后重试成功；不存在的仓库被跳过，不影响其他
    assert (tmp_path / "out" / "g1-lafan" / "manifest.json").exists() and (tmp_path / "out" / "g1-lafan").is_symlink()
    assert xml == tmp_path / "out" / "g1.xml" and xml.read_text() == "<mujoco/>" and "dataset" in calls["file"]
    from qlead.motionlib import MotionLib
    lib = MotionLib.from_any4hdmi(tmp_path / "out" / "g1-lafan")    # 通过链接也能读
    assert lib.q.shape == (5, 36)
    assert "qlead.train" in capsys.readouterr().out
