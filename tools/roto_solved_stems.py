#!/usr/bin/env python3
"""列出 roto run 输出目录里解算正常结束的片段（清单打到标准输出，统计打到标准错误）。只读。

    python3 tools/roto_solved_stems.py OUT [--drop stop ...] > solved.txt

OUT/<目录>/<文件>.npz → 清单里的一行是 <目录>__<文件>，和 roto run、ground_clips.py、to_any4hdmi.py 用的写法一样。
片段带有 --drop 里任何一个质检标记（默认 stop：没解到收敛就停了）就不列。
"""
import argparse, ast, glob, json, os, sys
from collections import Counter
import numpy as np


def clip_info(path):
    d = np.load(path, allow_pickle=True)
    raw = d["info"]
    try:
        info = json.loads(str(raw))
    except Exception:
        info = raw.item() if hasattr(raw, "item") else dict(raw)
    qa = info.get("qa") or {}
    if isinstance(qa, str):
        try:
            qa = ast.literal_eval(qa)
        except Exception:
            qa = {}
    return str(info.get("reason", "?")), list(qa.get("flags", []) if isinstance(qa, dict) else []), int(info.get("frames", len(d["qpos"])))


def main(argv=None, out=sys.stdout, err=sys.stderr):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out"); ap.add_argument("--drop", nargs="*", default=["stop"])
    a = ap.parse_args(argv)
    root = os.path.expanduser(a.out); files = sorted(glob.glob(os.path.join(root, "*", "*.npz")))
    reasons, flags, kept, frames = Counter(), Counter(), 0, 0
    for f in files:
        try:
            reason, fl, n = clip_info(f)
        except Exception as e:
            reasons[f"读不了（{type(e).__name__}）"] += 1; continue
        reasons[reason] += 1; flags.update(fl)
        if not set(fl) & set(a.drop):
            kept += 1; frames += n
            print(f"{os.path.basename(os.path.dirname(f))}__{os.path.basename(f)[:-4]}", file=out)
    print(f"{len(files)} 个片段，列出 {kept} 个（{frames} 帧）；结束原因：{dict(reasons)}；质检标记：{dict(flags) or '无'}", file=err)
    return kept


if __name__ == "__main__":
    main()
