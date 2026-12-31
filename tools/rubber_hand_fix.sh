#!/usr/bin/env bash
# G1 装的是橡胶手（约 17 cm），roto 求解时用的却是 9 cm 的小球，手撑地的动作里手会陷进地里。这里：
#   1 做一个橡胶手版的 roto 机器人；2 扫描各数据集，找出陷地的片段；3 只重解这些片段（目标就是原来的 roto 动作，只把手抬起来）；
#   4 写成新的数据集目录 $NEW/<同名>，再检查一遍。原数据集只读；中断后重跑会接着做；不删除任何文件。
#   nohup bash tools/rubber_hand_fix.sh > ~/rubber_hand.log 2>&1 &
# 环境变量：ROTO DS NEW WORK ROBOT WORKERS，RPY（roto 的 Python，默认 uv run python）；参数：只做这几个数据集。
set -euo pipefail
R=$(cd "$(dirname "$0")/.." && pwd)
ROTO=${ROTO:-$HOME/roto_T800pro}; DS=${DS:-$HOME/mimiclite_g1_roto/datasets}; NEW=${NEW:-$HOME/mimiclite_g1_roto/datasets_rubber}; WORK=${WORK:-$HOME/roto_rubber}
ROBOT=${ROBOT:-assets/g1_lower}; WORKERS=${WORKERS:-48}; RB=$WORK/g1_rubber
py() { PYTHONPATH=$R ${RPY:-uv run python} -u "$@"; }
say() { printf '\n== %s  %s\n' "$(date '+%m-%d %H:%M:%S')" "$*"; }
[ $# -gt 0 ] && NAMES=("$@") || NAMES=(roto_lafan1 roto_ground_motions roto_real_pico roto_extreme_demo roto_extreme_motions roto_high_dynamic_sequences roto_amass_hard roto_100style roto_bones_seed_sym)
mkdir -p "$WORK/solved" "$NEW"; cd "$ROTO"

say "1 橡胶手机器人"
if [ -f "$RB/.done" ]; then echo "已经有了：$RB"; else
    [ -e "$RB" ] && { echo "!! $RB 存在但没做完：把它改名或移走再跑"; exit 1; }
    py "$R/tools/build_rubber_hand_robot.py" "$ROBOT" "$RB" | tail -2; touch "$RB/.done"
fi
for N in "${NAMES[@]}"; do
    [ -f "$DS/$N/manifest.json" ] || { echo "!! 没有 $DS/$N，跳过"; continue; }
    [ -e "$NEW/$N" ] && { say "[$N] 已经做好，跳过"; continue; }
    say "2 [$N] 扫描"
    py "$R/tools/rubber_hand_fix.py" list "$DS/$N" --out "$WORK/${N}_list.txt" --workers "$WORKERS"
    if [ -s "$WORK/${N}_list.txt" ]; then
        say "3 [$N] 重解 $(wc -l < "$WORK/${N}_list.txt") 段"
        py -m pico2g1.roto_clean "$DS/$N" "$WORK/solved" --robot "$RB" --workers "$WORKERS" --only-list "$WORK/${N}_list.txt" > "$WORK/${N}_solve.log" 2>&1 || { echo "!! 重解出错，看 $WORK/${N}_solve.log 的末尾"; exit 1; }
        tail -1 "$WORK/${N}_solve.log"
    fi
    py "$R/tools/rubber_hand_fix.py" merge "$DS/$N" "$WORK/solved" "$WORK/${N}_list.txt" "$NEW/$N"
done
say "4 检查新数据集"
D=(); for N in "${NAMES[@]}"; do [ -d "$NEW/$N" ] && D+=("$NEW/$N"); done
py "$R/tools/check_party_motions.py" "${D[@]}" --workers "$WORKERS" --worst 10
say "全部完成：$NEW"
