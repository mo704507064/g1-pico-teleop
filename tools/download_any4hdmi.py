"""把 MimicLite 用的 G1 动作库（Hugging Face 上的 any4hdmi 数据集）下载到本机，并取回与之配套的 G1 模型文件。

    pip install huggingface_hub
    export HF_TOKEN=...                       # 需要的话
    python tools/download_any4hdmi.py --out ~/data/any4hdmi

下载走 Hugging Face 的本地缓存（~/.cache/huggingface），和 MimicLite 训练时自动下载用的是同一份，不会重复占空间；
--out 目录里放的是指向缓存的链接。网络断开会自动重试，已下载的部分不会重下。
"""
import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

# MimicLite 的 g1/mixture 里能直接下载的 8 个数据集
DEFAULT_REPOS = [
    "elijahgalahad/any4hdmi-g1-lafan",
    "elijahgalahad/any4hdmi-g1-100style",
    "elijahgalahad/any4hdmi-g1-ground-motions",
    "elijahgalahad/any4hdmi-g1-amass-hard",
    "elijahgalahad/any4hdmi-g1-extreme-motions",
    "elijahgalahad/any4hdmi-g1-extreme-demo",
    "elijahgalahad/any4hdmi-g1-high-dynamic-sequences",
    "elijahgalahad/any4hdmi-g1-real-pico",
]


def parse_hf_ref(ref):
    """'hf://<namespace>/<repo>[@revision]/<path>' → (repo_id, revision, path)。"""
    assert ref.startswith("hf://"), ref
    parts = ref[len("hf://"):].split("/", 2)
    namespace, repo, path = parts[0], parts[1], (parts[2] if len(parts) > 2 else "")
    repo, _, revision = repo.partition("@")
    return f"{namespace}/{repo}", (revision or "main"), path


def retry(fn, tries, wait, what):
    for k in range(1, tries + 1):
        try:
            return fn()
        except Exception as e:                                   # 网络错误的类型很多，这里一律重试
            if k == tries:
                raise
            print(f"  [{what}] attempt {k}/{tries} failed: {type(e).__name__}: {str(e)[:120]} — retrying in {wait}s", flush=True)
            time.sleep(wait)


def link(src, dst):
    dst = Path(dst)
    if dst.is_symlink() or dst.exists():
        if dst.is_symlink() or dst.is_file():
            dst.unlink()
        else:
            shutil.rmtree(dst)
    os.symlink(src, dst)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="放链接的目录，例如 ~/data/any4hdmi")
    ap.add_argument("--repos", nargs="+", default=DEFAULT_REPOS, help="要下载的数据集（Hugging Face 的 dataset 仓库）")
    ap.add_argument("--revision", default="main"); ap.add_argument("--tries", type=int, default=30)
    ap.add_argument("--wait", type=float, default=5.0)
    a = ap.parse_args(argv)
    from huggingface_hub import hf_hub_download, snapshot_download
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    mjcf_refs, ok = {}, []
    for repo in a.repos:
        name = repo.split("/")[-1].replace("any4hdmi-", "")
        print(f"downloading {repo} ...", flush=True)
        try:
            snap = retry(lambda: snapshot_download(repo_id=repo, repo_type="dataset", revision=a.revision), a.tries, a.wait, name)
        except Exception as e:
            print(f"  FAILED {repo}: {type(e).__name__}: {str(e)[:200]}", flush=True)
            continue
        man_path = Path(snap) / "manifest.json"
        if not man_path.exists():
            print(f"  {repo}: 没有 manifest.json，跳过（不是 any4hdmi 格式的数据集根目录）")
            continue
        man = json.loads(man_path.read_text(encoding="utf-8"))
        link(snap, out / name)
        ok.append((name, man))
        mjcf_refs.setdefault(str(man.get("mjcf", "")), []).append(name)
        print(f"  ok: {out / name}  motions={man.get('num_motions')} hours={man.get('total_hours')} "
              f"timestep={man.get('timestep')} qpos_dim={man.get('qpos_dim')}", flush=True)
    # 模型文件：按 manifest 里的 mjcf 字段取
    xml = None
    for ref, names in mjcf_refs.items():
        if not ref.startswith("hf://"):
            print(f"note: {names} 的 mjcf 字段是 {ref!r}，不是 hf:// 地址，需要自己准备对应的模型文件")
            continue
        repo_id, revision, path = parse_hf_ref(ref)
        got = None
        for repo_type in ("model", "dataset"):
            try:
                got = retry(lambda: hf_hub_download(repo_id=repo_id, filename=path, revision=revision, repo_type=repo_type),
                            3 if repo_type == "model" else a.tries, a.wait, "mjcf")
                break
            except Exception:
                continue
        if got is None:
            print(f"FAILED to download model file {ref}")
            continue
        dst = out / Path(path).name
        link(got, dst)
        xml = xml or dst
        print(f"model file for {names}: {dst}")
    if len([r for r in mjcf_refs if r]) > 1:
        print("note: 这些数据集引用了不止一个模型文件，训练预测器时只能把模型相同的数据集放在一起")
    if ok:
        dirs = " ".join(str(out / n) for n, _ in ok if n != "g1-real-pico")
        print("\n训练预测器的命令示例：")
        print(f"python -m qlead.train --data {dirs} \\\n  --val {out / 'g1-real-pico'} --mjcf {xml or '<G1 模型文件>'} --out runs/qlead --steps 30000 --batch 512")
    return [n for n, _ in ok], xml


if __name__ == "__main__":
    main()
