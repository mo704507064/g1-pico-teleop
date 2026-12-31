#!/usr/bin/env bash
# 把我们自己拼的片段（换手臂 arms_*、一字步 line、交叉步 cross）用 roto 再修正一遍，约束和其他数据完全一样：关节范围、速度、不进地、不自碰撞、手按橡胶手。
#   bash tools/roto_mix.sh <现在的库> <输出目录>
# 要 roto：先找 ROTO=目录、~/roto_T800pro；没有就从 GitHub 取一份装在 <输出目录>_work/roto（要联网、要编译器，几分钟）。装不上就返回 3，什么都不改。
# 输出目录里是同名的 npz（50 Hz）；没解好的不写。原文件只读。
set -uo pipefail
R=$(cd "$(dirname "$0")/.." && pwd); BASE=${1:?用法：roto_mix.sh 库 输出}; OUT=${2:?用法：roto_mix.sh 库 输出}; PY=${PY:-python3}; WORKERS=${WORKERS:-$(( $(nproc) / 3 + 1 ))}; W=${OUT}_work; URL=${ROTO_URL:-https://github.com/mo704507064/roto_T800pro.git}
say() { echo "$(date '+%m-%d %H:%M:%S')  $*"; }
[ -d "$OUT" ] && { say "拼接的片段已经过完 roto：$OUT（$(ls "$OUT" | wc -l) 段）"; exit 0; }
works() { [ -d "$1" ] && for p in "$1/.venv/bin/python"; do [ -x "$p" ] && (cd "$1" && "$p" -c "import roto, roto._core" > /dev/null 2>&1) && return 0; done; return 1; }
mkdir -p "$W"; D=""; for d in "${ROTO_REPO:-}" "$HOME/roto_T800pro" "$W/roto"; do [ -n "$d" ] && works "$d" && { D=$d; break; }; done
if [ -z "$D" ]; then
    command -v uv > /dev/null || { say "这台没有 roto，也没有 uv，装不了"; exit 3; }
    say "这台没有能用的 roto：取一份装在 $W/roto（几分钟）"; [ -d "$W/roto/.git" ] || timeout 300 git clone -q "$URL" "$W/roto" > "$W/install.log" 2>&1 || { say "取不到（网络）：$(tail -1 "$W/install.log" | cut -c1-200)"; exit 3; }
    (cd "$W/roto" && env -u VIRTUAL_ENV timeout 1500 uv sync -q --no-default-groups) >> "$W/install.log" 2>&1; works "$W/roto" || { say "装不上，看 $W/install.log 的末尾：$(tail -1 "$W/install.log" | cut -c1-200)"; exit 3; }; D=$W/roto
fi
say "roto：$D"; RB=$W/g1_final; [ -f "$RB/.done" ] || { [ -e "$RB" ] && mv "$RB" "${RB}_old_$(date +%m%d_%H%M%S)"; cp -r "$D/assets/unitree_g1" "$RB" && cp "${ROBOT_OVERLAY:-$R/assets/g1_final}"/* "$RB/" && touch "$RB/.done"; } || { say "!! 做机器人（橡胶手、左右对称）出错"; exit 1; }
T=$(date +%m%d_%H%M%S); I=$W/in_$T; mkdir -p "$I/src" "$I/ds" "$I/solved"
for f in "$BASE"/arms_up__*.npz "$BASE"/arms_mix__*.npz "$BASE"/line__*.npz "$BASE"/cross__*.npz; do [ -e "$f" ] && ln -s "$(readlink -f "$f")" "$I/src/$(basename "$f")"; done; N=$(ls "$I/src" | wc -l); [ "$N" -gt 0 ] || { say "库里没有拼接的片段"; mkdir -p "$OUT"; exit 0; }
"$PY" "$R/tools/party_to_any4hdmi.py" "$I/src" --out "$I/ds/roto_mix" || exit 1
say "过 roto：$N 段，$WORKERS 个进程，进度看 $I/solve.log"
(cd "$D" && PYTHONPATH=$R nice -n 10 .venv/bin/python -u -m pico2g1.roto_clean "$I/ds/roto_mix" "$I/solved" --robot "$RB" --workers "$WORKERS") > "$I/solve.log" 2>&1 || { say "!! roto 出错，看 $I/solve.log 的末尾"; exit 1; }
tail -1 "$I/solve.log"
"$PY" - "$R" "$I" "$OUT" <<'PY'
import os
import sys

import numpy as np

R, I, out = sys.argv[1:4]; sys.path.insert(0, os.path.join(R, "tools")); import rubber_hand_fix as RB
key = lambda f: f[:-4].replace("__", "_"); src = {key(f): f for f in sorted(os.listdir(os.path.join(I, "src")))}; assert len(src) == len(os.listdir(os.path.join(I, "src"))), "重名"
open(os.path.join(I, "all.txt"), "w", encoding="utf-8").write("".join(k + "\n" for k in src))
RB.merge(os.path.join(I, "ds", "roto_mix"), os.path.join(I, "solved"), os.path.join(I, "all.txt"), os.path.join(I, "merged"), reasons=("stationary", "trust_region_collapsed", "max_iter"))
import json
ok = {r["name"].split("__", 1)[1] for r in map(json.loads, open(os.path.join(I, "solved", "roto_mix_clean.jsonl"), encoding="utf-8")) if r.get("status") == "ok"}; part = out + ".part"
if os.path.exists(part):
    os.rename(part, part + "_old_" + os.path.basename(I))
os.makedirs(part); n = 0; dq = []
for k, f in src.items():
    m = os.path.join(I, "merged", "motions", k + ".npz")
    if k not in ok or not os.path.exists(m):
        continue
    q = np.load(m)["qpos"].astype(np.float32); o = np.load(os.path.join(I, "src", f)); assert q.shape == (len(o["joint_pos"]), 36), (k, q.shape)
    np.savez(os.path.join(part, f), fps=o["fps"], joint_pos=q[:, 7:], body_pos_w=q[:, None, :3], body_quat_w=q[:, None, 3:7]); n += 1; dq.append(np.degrees(np.sqrt(np.mean((q[:, 7:] - o["joint_pos"]) ** 2))))
os.rename(part, out); print(f"拼接的片段过完 roto：{n} / {len(src)} 段，关节平均改动（中位）{np.median(dq) if dq else 0:.2f}° → {out}")
PY
