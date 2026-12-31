#!/usr/bin/env python3
"""在 A 上收下统一动作集（下载服务器做的 motion_set_v1.tar），核对后拼成训练用的库。包里没带的片段，给了 --roto 就用 A 上原有的。

    python tools/unpack_motion_set.py motion_set_v1.tar --sha256 <下载服务器上打印的校验值> --out ~/policy_runs/motion_set [--roto ~/roto_full_v2]

包来自另一台机器，所以只收数据：只允许 motion_set/{extra/*.npz, lists/*.txt, table.csv, README.md}，都必须是普通文件；npz 用 allow_pickle=False 打开，查字段、形状、坏值、帧率。
有任何一个不对就停下，已经解开的改名成 .bad_时间（不会被训练用到）。不改 A 上原来的动作。
"""
import argparse
import hashlib
import os
import sys
import tarfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from unpack_roto import check_clip


def kind(n):
    p = n.split("/")
    if any(ord(c) < 32 for c in n) or ".." in p or p[0] != "motion_set" or any(x.startswith(".") or not x for x in p):
        return None
    if len(p) == 3 and ((p[1] == "extra" and p[2].endswith(".npz")) or (p[1] == "lists" and p[2].endswith(".txt"))):
        return p[1]
    return "top" if len(p) == 2 and p[1] in ("table.csv", "README.md") else None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("tar"); ap.add_argument("--sha256", required=True); ap.add_argument("--roto", default=None); ap.add_argument("--out", required=True); a = ap.parse_args(argv)
    out = os.path.abspath(os.path.expanduser(a.out)); clips = os.path.join(os.path.abspath(os.path.expanduser(a.roto)), "clips") if a.roto else None; part = out + ".part"
    if os.path.exists(out) or os.path.exists(part):
        raise SystemExit(f"!! {out} 或 {part} 已经存在：先把它改名")
    h = hashlib.sha256()
    with open(os.path.expanduser(a.tar), "rb") as f:
        while b := f.read(1 << 24):
            h.update(b)
    if h.hexdigest() != a.sha256.strip().lower():
        raise SystemExit("!! 校验值不同：没传完整，或校验值抄错了。重新传一次")
    try:
        os.makedirs(os.path.join(part, "policy")); n = fill(os.path.expanduser(a.tar), part, clips)
    except SystemExit:
        os.rename(part, f"{out}.bad_{time.strftime('%m%d_%H%M%S')}"); raise
    os.rename(part, out); print(open(os.path.join(out, "README.md"), encoding="utf-8").read() if os.path.exists(os.path.join(out, "README.md")) else ""); print(f"全部通过：策略用 {n[0]} 段（包里 {n[1]}，A 上原有 {n[2]}）→ {out}/policy")


def fill(tar, part, clips):
    got = set()
    with tarfile.open(tar, "r:") as t:
        for m in t:
            if m.isdir():
                continue
            if not m.isreg() or kind(m.name) is None or m.name in got:
                raise SystemExit(f"!! 包里有不该有的东西：{m.name!r}。不要用这个包")
            got.add(m.name); b = t.extractfile(m).read()
            if kind(m.name) == "extra":
                try:
                    w = check_clip(b)
                except Exception as e:
                    w = f"打不开（{type(e).__name__}）"
                if w:
                    raise SystemExit(f"!! {m.name}：{w}。不要用这个包")
            p = os.path.join(part, *m.name.split("/")[1:]); os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p, "wb") as f:
                f.write(b)
            os.chmod(p, 0o644)
    if "motion_set/lists/policy.txt" not in got:
        raise SystemExit("!! 包里没有 lists/policy.txt")
    want = [x.strip() for x in open(os.path.join(part, "lists", "policy.txt"), encoding="utf-8") if x.strip()]; bad = [k for k in want if "/" in k or k.startswith(".") or any(ord(c) < 32 for c in k)]
    if bad:
        raise SystemExit(f"!! 名单里有不对的名字：{bad[0]!r}")
    extra = {n.split("/")[2][:-4] for n in got if kind(n) == "extra"}; have = {f[:-4] for f in os.listdir(clips) if f.endswith(".npz")} if clips else set(); miss = [k for k in want if k not in extra and k not in have]
    if miss:
        raise SystemExit(f"!! 名单 {len(want)} 段，缺 {len(miss)} 段（例如 {miss[0]}）：把这行发给我，先别训")
    for k in want:
        os.symlink(f"../extra/{k}.npz" if k in extra else os.path.join(clips, k + ".npz"), os.path.join(part, "policy", k + ".npz"))
    return len(want), len(extra & set(want)), len(set(want) - extra)


if __name__ == "__main__":
    main()
