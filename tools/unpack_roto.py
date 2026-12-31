#!/usr/bin/env python3
"""把从别的机器拷来的动作数据包（roto_full_v2.tar）逐个文件检查后解开。包来自别的机器，所以只收数据：
    - 只允许 clips/*.npz、lists/*.txt、clips.csv、README.md，都必须是普通文件（没有链接、可执行位、别的目录）；
    - 每个 npz 用 allow_pickle=False 打开（不会执行任何东西），检查字段、形状、坏值、帧率、四元数；
    - 段数和清单对得上，lib_t3、lib_t4 在本机重新做。
    python3 tools/unpack_roto.py roto_full_v2.tar --sha256 <旧机器上算出的值> --out ~/roto_full_v2
有任何一个文件不对就停下，不产生 .done。只需要 numpy。
"""
import argparse
import hashlib
import io
import os
import tarfile

import numpy as np

KEYS = {"fps", "joint_pos", "body_pos_w", "body_quat_w"}


def check_clip(b):
    z = np.load(io.BytesIO(b), allow_pickle=False)
    if set(z.files) != KEYS:
        return f"字段是 {sorted(z.files)}"
    q, p, w, fps = z["joint_pos"], z["body_pos_w"], z["body_quat_w"], np.ravel(z["fps"])
    if q.ndim != 2 or q.shape[1] != 29 or p.shape != (len(q), 1, 3) or w.shape != (len(q), 1, 4) or fps.shape != (1,) or fps[0] != 50:
        return "形状或帧率不对"
    if not all(np.isfinite(x).all() for x in (q, p, w)) or np.abs(q).max() > 6.3 or np.abs(np.linalg.norm(w[:, 0], axis=1) - 1).max() > 1e-2:
        return "有坏值"
    return ""


def kind(name):
    p = name.split("/")
    if any(ord(c) < 32 for c in name) or ".." in p or p[0] in ("", "."):
        return None
    if len(p) == 3 and ((p[1] == "clips" and p[2].endswith(".npz")) or (p[1] == "lists" and p[2].endswith(".txt"))) and not p[2].startswith("."):
        return p[1]
    return "top" if len(p) == 2 and p[1] in ("clips.csv", "README.md") else None


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); a.add_argument("tar"); a.add_argument("--sha256", required=True); a.add_argument("--out", required=True); a = a.parse_args(argv); out = os.path.abspath(os.path.expanduser(a.out))
    if os.path.exists(out):
        raise SystemExit(f"!! {out} 已经存在：换个目录，或把它改名")
    h = hashlib.sha256()
    with open(a.tar, "rb") as f:
        while b := f.read(1 << 24):
            h.update(b)
    if h.hexdigest() != a.sha256.strip().lower():
        raise SystemExit("!! 校验值不同：没拷完整，或文件变过。重新拷一次")
    print("校验值一致，开始逐个检查", flush=True); part = out + ".part"; os.makedirs(os.path.join(part, "clips")); os.makedirs(os.path.join(part, "lists")); n = 0
    with tarfile.open(a.tar, "r:") as t:
        for m in t:
            if m.isdir() and m.name.count("/") <= 1:
                continue
            k = kind(m.name)
            if not m.isreg() or k is None:
                raise SystemExit(f"!! 包里有不该有的东西：{m.name!r}。不要用这个包")
            b = t.extractfile(m).read()
            if k == "clips":
                try:
                    w = check_clip(b)
                except Exception as e:
                    w = f"打不开（{type(e).__name__}）"
                if w:
                    raise SystemExit(f"!! {m.name}：{w}。不要用这个包")
                n += 1
                if n % 10000 == 0:
                    print(f"  {n} 段", flush=True)
            p = os.path.join(part, *m.name.split("/")[1:])
            with open(p, "wb") as f:
                f.write(b)
            os.chmod(p, 0o644)
    L = lambda x: [r.split("\t")[0].strip() for r in open(os.path.join(part, "lists", x + ".txt"), encoding="utf-8") if r.strip()]
    have = {f[:-4] for f in os.listdir(os.path.join(part, "clips"))}
    for x in ("all", "t3", "t4", "holdout"):
        miss = [r for r in L(x) if r not in have]
        if miss:
            raise SystemExit(f"!! 清单 {x} 里有 {len(miss)} 段找不到，例如 {miss[0]}")
    for x in ("t3", "t4"):
        os.makedirs(os.path.join(part, "lib_" + x))
        for r in L(x):
            os.symlink(f"../clips/{r}.npz", os.path.join(part, "lib_" + x, r + ".npz"))
    c = [len(L(x)) for x in ("all", "t3", "t4", "holdout")]; os.rename(part, out); open(os.path.join(out, ".done"), "w").close()
    print(f"全部通过：{n} 段，可用 {c[0]}，T3 {c[1]}，T4 {c[2]}，考试 {c[3]} → {out}")


if __name__ == "__main__":
    main()
