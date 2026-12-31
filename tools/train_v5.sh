#!/usr/bin/env bash
# 重定向网络 v5：从 v4_low 接着训，只改两处：
#   1. 手撑地的片段换成橡胶手的标签（要先跑完 tools/rubber_hand_fix.sh）；2. 被推、踉跄、摔倒、起身、翻滚、爬的片段多取 10%。
# 三步：换配对标签 → 训练 → 和 v4_low、v3_wide 在同一批留出片段（橡胶手标签）上比，再查 LAFAN1 突变。原来的配对和网络只读，不删除任何文件；重跑会跳过做完的步骤。
#   nohup bash tools/train_v5.sh > ~/rotonet_runs/v5_queue.log 2>&1 &
set -u
R=$(cd "$(dirname "$0")/.." && pwd); cd "$R"
RUNS=${RUNS:-$HOME/rotonet_runs}; PY=${PY:-python3}; N=${N:-v5_rubber}; INIT=${INIT:-$RUNS/v4_low/rotonet_chain.pt}; STEPS=${STEPS:-25000}; WORKERS=${WORKERS:-24}; DEVICE=${DEVICE:-cuda}; EXTRA=${EXTRA:-}
M=${M:-$HOME/roto_T800pro/assets/unitree_g1/g1_retarget.xml}; P1=${P1:-$HOME/roto_pairs}; V2=${V2:-$HOME/roto_pairs_v2}; V3=${V3:-$HOME/roto_pairs_v3}
OLD=${OLD:-$HOME/mimiclite_g1_roto/datasets}; NEW=${NEW:-$HOME/mimiclite_g1_roto/datasets_rubber}
MIX=${MIX-bones_seed=0.6,roto_100style=0.2,roto_lafan1=0.1,roto_ground_motions=0.03,roto_real_pico=0.03,roto_amass_hard=0.01,roto_extreme_motions=0.01,roto_extreme_demo=0.01,roto_high_dynamic_sequences=0.01}
say() { echo "$(date '+%m-%d %H:%M:%S')  $*"; }
die() { say "!! $*"; exit 1; }
[ -f "$INIT" ] || die "找不到 v4 网络 $INIT"
mkdir -p "$V3" "$RUNS/$N"

swap() {  # 输出名 配对目录 数据集...
    local o=$1 p=$2; shift 2; local a=() b=() d
    [ -f "$V3/$o.done" ] && { say "配对 $o 已经换好"; return; }
    for d in "$@"; do [ -f "$NEW/$d/manifest.json" ] || die "没有 $NEW/$d：先跑完 tools/rubber_hand_fix.sh"; a+=("$OLD/$d"); b+=("$NEW/$d"); done
    $PY -u tools/rubber_pairs.py --pairs "$p" --old "${a[@]}" --new "${b[@]}" --out "$V3/$o" || die "换标签出错（$o）"
    touch "$V3/$o.done"
}
say "1 换成橡胶手的标签"
swap bones "$P1" roto_bones_seed_sym
swap roto_lafan1 "$V2/roto_lafan1" roto_lafan1
swap small "$V2/small" roto_ground_motions roto_real_pico roto_extreme_demo roto_extreme_motions roto_high_dynamic_sequences roto_amass_hard
PAIRS="$V3/bones $V3/roto_lafan1 $V2/roto_100style $V3/small"; [ -d "$V2/roto_100style" ] || PAIRS="$V3/bones $V3/roto_lafan1 $V3/small"

if [ -f "$RUNS/$N/rotonet_chain.pt" ]; then say "2 $N 已经训完"; else
    say "2 开始训练 $N，进度看 $RUNS/$N.log"
    $PY -u -m pico2g1.train_rotonet --pairs $PAIRS ${MIX:+--mix $MIX} --mjcf "$M" --out "$RUNS/$N" --init "$INIT" --steps "$STEPS" --batch 1024 --lr 0.0003 --d 448 --layers 3 --arch seq --enc 192 --tok 48 --tconv 0 \
        --device "$DEVICE" --workers "$WORKERS" --max-check-mm 35 --val-frac 0.02 --eval-clips 200 --save-every 5000 --seed 0 --noise-mm 0.5 --slide-weight 20 --acc-weight 1000 --prev-noise-max 15 --zero-wrist \
        --heading stable --mirror --fix-human --low-share 0.12 --boost-share 0.10 $EXTRA > "$RUNS/$N.log" 2>&1 || die "训练没跑完，看 $RUNS/$N.log 的末尾"
    say "训练完成"
fi
mkdir -p "$HOME/rotonet_upload" && cp "$RUNS/$N/rotonet_chain.pt" "$HOME/rotonet_upload/rotonet_$N.pt"
CK=""; for n in $N v4_low v3_wide; do [ -f "$RUNS/$n/rotonet_chain.pt" ] && CK="$CK $RUNS/$n/rotonet_chain.pt"; done
say "3 评估：$CK"
$PY -u tools/eval_rotonet_heldout.py --ckpt $CK --pairs $PAIRS --mjcf "$M" --fix-human --low ${EVAL_EXTRA:-} > "$HOME/v5_eval.txt" 2>&1 && say "评估完成：~/v5_eval.txt" || say "!! 评估出错，看 ~/v5_eval.txt 的末尾"
NETS="$N v4_low v3_wide" P="$V3/roto_lafan1" OUT="$HOME/v5_lafan1.txt" bash tools/check_v4_lafan1.sh > /dev/null 2>&1 && say "LAFAN1 突变检查完成：~/v5_lafan1.txt" || say "!! LAFAN1 检查出错，看 ~/v5_lafan1.txt"
say "全部结束。请上传 ~/v5_eval.txt、~/v5_lafan1.txt 和 ~/rotonet_upload/rotonet_$N.pt"
