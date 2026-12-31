#!/usr/bin/env bash
# LAFAN1 留出片段：v4_low、v3_wide、full_v1、GMR 比突变、打滑、脚踝偏差最大的地方。只读，结果在 ~/v4_lafan1.txt。
set -u
R=$(cd "$(dirname "$0")/.." && pwd); cd "$R"
RUNS=${RUNS:-$HOME/rotonet_runs}; M=${M:-$HOME/roto_T800pro/assets/unitree_g1/g1_retarget.xml}; P=${P:-$HOME/roto_pairs_v2/roto_lafan1}; RAW=${RAW:-$HOME/human_src/lafan1}; OUT=${OUT:-$HOME/v4_lafan1.txt}
G=${G:-$(find "$HOME/GMR" -name motion_retarget.py -path "*general_motion_retargeting*" 2>/dev/null | head -1)}; [ -f "$G" ] && G=$(dirname "$G")
[ -d "$G" ] || { echo "!! 在 ~/GMR 里找不到 general_motion_retargeting"; exit 1; }
PYB=""; for c in ${PY:-} "$HOME/gmr_env/bin/python" python3; do "$c" -c "import torch, mujoco, mink" 2>/dev/null && { PYB=$c; break; }; done
[ -n "$PYB" ] || { echo "!! 没有一个 Python 同时装了 torch、mujoco、mink（试了 ~/gmr_env 和当前环境）"; exit 1; }
CK=""; for n in ${NETS:-v4_low v3_wide full_v1}; do [ -f "$RUNS/$n/rotonet_chain.pt" ] && CK="$CK $RUNS/$n/rotonet_chain.pt"; done
echo "用 $PYB，网络：$CK"
"$PYB" -u tools/compare_gmr_vs_net_lafan1.py --ckpt $CK --pairs "$P" --raw "$RAW" --gmr_dir "$G" --mjcf "$M" --clips 20 ${EXTRA:-} 2>&1 | tee "$OUT"
