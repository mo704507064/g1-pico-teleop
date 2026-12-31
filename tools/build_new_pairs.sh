#!/usr/bin/env bash
# 给新数据集生成重定向网络的配对数据，写到 $OUT（默认 ~/roto_pairs_v2）下的三个目录：
#   roto_lafan1/、roto_100style/   人体动作（换到 SOMA 骨架的 BVH）↔ roto 的结果，和 BONES-SEED 的配对同一个工具、同样的核对
#   small/                         六个小数据集：只有机器人动作，人体点由反推网络生成（和以前的做法相同）
# BONES-SEED 的配对（~/roto_pairs）不动。最后打印各目录的统计，并核对 ~/roto_pairs 取自哪一份 BONES-SEED。只写 $OUT。
#
#   bash tools/build_new_pairs.sh
# 环境变量：ROTO WORK DS OUT ROBOT WORKERS INVERSE（反推网络的文件；不给就在家目录下找 inverse*.pt 里最新的），MINE_PY。
set -euo pipefail
R=$(cd "$(dirname "$0")/.." && pwd)
ROTO=${ROTO:-$HOME/roto_T800pro}; WORK=${WORK:-$HOME/human_soma_v2}; DS=${DS:-$HOME/mimiclite_g1_roto/datasets}
OUT=${OUT:-$HOME/roto_pairs_v2}; ROBOT=${ROBOT:-assets/g1_lower}; M=$ROTO/assets/unitree_g1/g1_retarget.xml
RIG=${RIG:-$HOME/.cache/roto/soma_rig.npz}; BONES_PAIRS=${BONES_PAIRS:-$HOME/roto_pairs}; WORKERS=${WORKERS:-32}
SMALL=(roto_amass_hard roto_extreme_demo roto_extreme_motions roto_ground_motions roto_high_dynamic_sequences roto_real_pico)
mine() { PYTHONPATH=$R ${MINE_PY:-uv run python} "$@"; }
say() { printf '\n== %s  %s\n' "$(date +%H:%M:%S)" "$*"; }
cd "$ROTO"; mkdir -p "$OUT"

say "0 准备"
miss=0; for n in "${SMALL[@]}"; do [ -f "$DS/$n/manifest.json" ] || miss=1; done
if [ $miss = 1 ]; then echo "小数据集还没有导出，先导出"; bash "$R/tools/export_roto_clean.sh" 2>&1 | grep -v "^\["; fi
[ -f "$RIG" ] || RIG=$(find "$HOME" -maxdepth 5 -name soma_rig.npz -print -quit 2>/dev/null || true)
[ -n "$RIG" ] && [ -f "$RIG" ] || { echo "!! 找不到 soma_rig.npz，用 RIG=路径 指定"; exit 1; }
if [ -z "${INVERSE:-}" ]; then INVERSE=$(find "$HOME" -maxdepth 4 -name "inverse*.pt" -printf '%T@ %p\n' 2>/dev/null | sort -n | tail -1 | cut -d' ' -f2- || true); fi
[ -n "$INVERSE" ] && [ -f "$INVERSE" ] || { echo "!! 找不到反推网络（inverse*.pt），用 INVERSE=路径 指定"; exit 1; }
echo "骨架文件 $RIG"; echo "反推网络 $INVERSE"

for NAME in lafan1 100style; do
    say "1 [$NAME] 人体动作 ↔ roto 结果"
    [ -d "$WORK/$NAME" ] && [ -f "$DS/roto_$NAME/manifest.json" ] || { echo "!! 缺 $WORK/$NAME 或 $DS/roto_$NAME，停下"; exit 1; }
    rm -rf "$OUT/roto_$NAME"
    mine "$R/tools/make_roto_pairs.py" --bvh-root "$WORK/$NAME" --roto-root "$DS/roto_$NAME" --out "$OUT/roto_$NAME" --rig "$RIG" --mjcf "$M" \
        --robot-dir "$ROTO/$ROBOT" --workers "$WORKERS" --group "roto_$NAME"
done

say "2 六个小数据集：反推人体点"
rm -rf "$OUT/small"
args=(); for n in "${SMALL[@]}"; do args+=(--dataset "$DS/$n"); done
mine -m pico2g1.inverse apply --model "$INVERSE" --out "$OUT/small" "${args[@]}"

say "3 统计"
mine - "$OUT" "$BONES_PAIRS" "$DS" <<'PY'
import glob, json, os, sys
import numpy as np
out, bones, ds = sys.argv[1:]
for d in ("roto_lafan1", "roto_100style", "small"):
    files = sorted(glob.glob(os.path.join(out, d, "*.npz"))); g = {}
    for f in files:
        z = np.load(f); k = str(z["group"]) if "group" in z.files else "bones_seed"
        r = g.setdefault(k, dict(n=0, sec=0.0, chk=[], fps=[]))
        r["n"] += 1; r["sec"] += min((len(z["P"]) - 1) * float(z["dt_h"]), (len(z["qpos"]) - 1) * float(z["dt_r"]))
        r["chk"].append(float(z["ankle_check_mm"])); r["fps"].append(1.0 / float(z["dt_h"]))
    for k, r in sorted(g.items()):
        c = np.array(r["chk"]); c = c[np.isfinite(c)]
        chk = (f"脚踝核对 mm：中位数 {np.median(c):.1f}，90% {np.percentile(c, 90):.1f}，99% {np.percentile(c, 99):.1f}，最大 {c.max():.1f}；超过 20 mm 的 {int((c > 20).sum())} 段"
               if len(c) else "（反推的人体点，没有脚踝核对）")
        print(f"{d + '/' + k:<44}{r['n']:>6} 段 {r['sec'] / 3600:>7.2f} 小时  人体点 {np.median(r['fps']):.0f} 帧/秒  {chk}")
for name in ("roto_amass_hard", "roto_extreme_demo"):          # 导出时这两个数据集报的总帧数恰好相同（各 15 段、2994 帧）：列出每段的帧数看是不是巧合
    n = sorted(len(np.load(f)["qpos"]) for f in glob.glob(os.path.join(ds, name, "motions", "**", "*.npz"), recursive=True))
    print(f"{name} 每段的帧数（共 {sum(n)}）：{n}")
files = sorted(glob.glob(os.path.join(bones, "*.npz")))
print(f"BONES-SEED 的配对 {bones}：{len(files)} 段")
log = os.path.join(bones, "summary.jsonl")
if os.path.exists(log):                                      # 作为参照：BONES-SEED 自己的脚踝核对是什么水平
    c = []
    for ln in open(log, encoding="utf-8"):
        try:
            v = json.loads(ln).get("ankle_check_mm")
        except ValueError:
            continue
        if v is not None and np.isfinite(v):
            c.append(v)
    if c:
        c = np.array(c)
        print(f"  参照，BONES-SEED 的脚踝核对 mm：中位数 {np.median(c):.1f}，90% {np.percentile(c, 90):.1f}，99% {np.percentile(c, 99):.1f}；超过 20 mm 的 {100 * (c > 20).mean():.1f}%")
if files:                                                    # 这些配对取自哪一份 BONES-SEED：抽 20 段和两份数据集逐帧比
    rng = np.random.default_rng(0); pick = [files[i] for i in rng.permutation(len(files))[:20]]
    for name in ("roto_bones_seed_sym", "roto_bones_seed"):
        same = diff = absent = 0
        for f in pick:
            stem = os.path.basename(f)[:-4]; date, _, key = stem.partition("__")
            src = os.path.join(ds, name, "motions", date, key + ".npz")
            if not os.path.exists(src):
                absent += 1; continue
            a, b = np.load(f)["qpos"], np.load(src)["qpos"]
            if a.shape == b.shape and float(np.abs(a - b).max()) < 1e-5:
                same += 1
            else:
                diff += 1
        print(f"  和 {name} 比（抽 20 段）：逐帧相同 {same} 段，不同 {diff} 段，那边没有 {absent} 段")
PY

say "4 训练要用的环境（只查看）"
for py in "python3" "uv run python"; do
    echo "[$py] $($py -c 'import torch, mujoco, sys; print("torch", torch.__version__, "显卡可用" if torch.cuda.is_available() else "没有可用的显卡", "；python", sys.executable)' 2>&1 | tail -1)"
done
for d in "$HOME"/rotonet_runs/mid_v4; do [ -f "$d/train.log" ] && { echo "mid_v4 的训练参数："; grep -m1 "^参数" "$d/train.log" | cut -c1-900; }; done
say "完成"
