#!/usr/bin/env bash
# 一条命令把一个真人动作数据集（LAFAN1、100STYLE 这类 BVH）做成 roto 版的训练数据集：
#   换到 SOMA 骨架 → roto 解算 → 去掉没收敛的 → 落地处理 → 导出成 any4hdmi → 时间轴标成实际时间 → 去掉站在半空的片段 → 检查
#
#   tools/human_to_roto_dataset.sh NAME PRESET SRC_DIR [FRAME_CUTS.csv]
#       NAME      数据集名字，结果是 $DS/roto_NAME（已有的同名目录会先删掉重做）
#       PRESET    关节对应表：lafan1 / 100style
#       SRC_DIR   原始 BVH 所在目录
#       FRAME_CUTS.csv  可选，100STYLE 的截取清单
#   可用环境变量改：ROTO（roto 仓库）、WORK（中间结果）、DS（数据集目录）、ROBOT、WORKERS、BVH（BONES-SEED 的 BVH 目录）、
#                   SOMA_PROFILE、LIMIT（只转前几个文件，试跑用）
set -euo pipefail
NAME=${1:?要给数据集名字}; PRESET=${2:?要给关节对应表}; SRC=${3:?要给原始 BVH 目录}; CUTS=${4:-}
R=$(cd "$(dirname "$0")/.." && pwd)
ROTO=${ROTO:-$HOME/roto_T800pro}; WORK=${WORK:-$HOME/human_soma_v2}; DS=${DS:-$HOME/mimiclite_g1_roto/datasets}
ROBOT=${ROBOT:-assets/g1_lower}; WORKERS=${WORKERS:-48}; BVH=${BVH:-$HOME/bones_seed/soma_uniform/bvh}
SOMA_PROFILE=${SOMA_PROFILE:-$HOME/human_soma/soma_profile.json}
M=$ROTO/assets/unitree_g1/g1_retarget.xml
# 注意：这里开了 pipefail，不能写 find ... | head -1（head 先退出会让 find 报错，整个脚本跟着退出），用 -print -quit
XML=$(find "$HOME/mimiclite_g1_roto" -name "g1-mode_13_15.xml" -print -quit 2>/dev/null || true); XML=${XML:-$M}
MJREF=${MJREF:-hf://elijahgalahad/g1_xmls@main/g1-mode_13_15.xml}
OUT=$WORK/roto_out_$NAME; GR=$WORK/grounded_$NAME; DEST=$DS/roto_$NAME
say() { printf '\n== %s  [%s] %s\n' "$(date +%H:%M:%S)" "$NAME" "$*"; }
mine() { PYTHONPATH=$R ${MINE_PY:-uv run python} "$@"; }      # 本仓库的工具（要 torch、mujoco；roto 的环境里都有）
mkdir -p "$WORK"; cd "$ROTO"

say "1 统计各关节的解剖方向"
[ -f "$SOMA_PROFILE" ] || mine -m pico2g1.bvh_to_soma profile --bvh-root "$BVH" --preset soma --clips 300 --workers 32 --out "$SOMA_PROFILE"
mine -m pico2g1.bvh_to_soma profile --bvh-root "$SRC" --preset "$PRESET" --clips 300 --workers 32 --out "$WORK/${NAME}_profile.json"

say "2 换到 SOMA 骨架"
rm -rf "$WORK/$NAME"
ONE=$(find "$BVH" -name "*.bvh" -print -quit)
mine -m pico2g1.bvh_to_soma convert --src-root "$SRC" --src-profile "$WORK/${NAME}_profile.json" --soma-profile "$SOMA_PROFILE" --soma-bvh "$ONE" \
    --out "$WORK" --name "$NAME" --max-seconds 60 --workers 32 ${CUTS:+--frame-cuts "$CUTS"} ${LIMIT:+--limit "$LIMIT"}

say "3 roto 解算（$(wc -l < "$WORK/${NAME}_stems.txt") 段，$WORKERS 个进程）"
uv run roto run --stems "$WORK/${NAME}_stems.txt" --bvh-root "$WORK" --out "$OUT" --workers "$WORKERS" --robot "$ROBOT" | tail -2

say "4 去掉没收敛的，落地处理"
mine "$R/tools/roto_solved_stems.py" "$OUT" > "$WORK/${NAME}_solved.txt"
rm -rf "$GR"
uv run python tools/ground_clips.py "$OUT" "$GR" "$WORK/${NAME}_solved.txt" --robot "$ROBOT" --workers 32

say "5 导出成训练格式，时间轴标成实际时间"
rm -rf "$DEST"
uv run python tools/to_any4hdmi.py "$GR" "$DEST" "$WORK/${NAME}_solved.txt" --name "roto_$NAME" --mjcf "$MJREF" --robot "$ROBOT" --target-mjcf "$XML" --workers 32
python3 "$R/tools/retime_any4hdmi.py" "$DEST" --roto-npz "$(find "$GR" -name "*.npz" -print -quit)"

say "6 去掉站在半空的片段"
mine "$R/tools/elevated_clips.py" "$DEST" --mjcf "$M" > "$WORK/${NAME}_elevated.txt"
if [ -s "$WORK/${NAME}_elevated.txt" ]; then
    uv run python tools/drop_from_any4hdmi.py "$DEST" $(cat "$WORK/${NAME}_elevated.txt")
fi

say "7 检查"
mine "$R/tools/check_feet_any4hdmi.py" "$DEST" --mjcf "$M" --sample 400
say "完成：$DEST"
