#!/usr/bin/env bash
# 核对 ~/roto_full 是不是符合 roto（tools/check_roto_full.py）。只读，默认全查（SAMPLE=3000 改成抽查），结果在 ~/roto_check.txt 和 ~/roto_check.csv。
#   nohup bash tools/check_roto_full.sh > ~/roto_check.txt 2>&1 &
set -uo pipefail
R=$(cd "$(dirname "$0")/.." && pwd); ROTO=${ROTO:-$HOME/roto_T800pro}; RB=${RB:-$HOME/roto_rubber/g1_rubber}; ARM=${ARM:-$HOME/mimiclite_g1_roto/datasets_arm}; WORK=${WORK:-$HOME/roto_full_work}; FULL=${FULL:-$HOME/roto_full}; WORKERS=${WORKERS:-48}; SAMPLE=${SAMPLE:-1000000000}
[ -f "$FULL/.done" ] || { echo "!! $FULL 还没做完"; exit 1; }
S=(); for N in roto_lafan1 roto_100style roto_ground_motions roto_real_pico roto_extreme_demo roto_extreme_motions roto_high_dynamic_sequences roto_amass_hard roto_bones_seed_sym; do [ -d "$WORK/merged/$N" ] && S+=("$WORK/merged/$N") || S+=("$ARM/$N"); done
B=(); for N in roto_kneel_crawl roto_kungfu roto_xtreme; do [ -d "$WORK/merged/$N" ] && { S+=("$WORK/merged/$N"); B+=("$WORK/in/$N"); }; done
cd "$ROTO" && ${RPY:-uv run python} -u "$R/tools/check_roto_full.py" --full "$FULL" --src "${S[@]}" --before "${B[@]}" --robot "$RB" --all-in "$FULL/lists/t4.txt" --sample "$SAMPLE" --workers "$WORKERS" --out "${OUT:-$HOME/roto_check.csv}" || { echo "!! 核对没跑完"; exit 1; }
echo "全部结束"
