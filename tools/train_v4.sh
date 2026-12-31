#!/usr/bin/env bash
# 重定向网络 v4：在 v3_wide 的设置上只改“地面动作”查出来的几处：
#   1. 根位置的标签不再跟着训练时随机改的腿长走（代码里已改，对所有数据集都生效）；
#   2. --fix-human：反推数据集的腿长、以及地面高度按站着的时刻算；
#   3. --low-share 0.12：另外拿 12% 的样本专门取跪、爬、趴、躺的时刻。
# 训完自动和 v3_wide、full_v1 在同一批留出片段上比，结果在 ~/v4_eval.txt。不删除任何文件；已训完就只做评估。
# 用法：nohup bash tools/train_v4.sh > ~/rotonet_runs/v4_queue.log 2>&1 &
set -u
R=$(cd "$(dirname "$0")/.." && pwd); cd "$R"
RUNS=${RUNS:-$HOME/rotonet_runs}; PY=${PY:-python3}; N=${N:-v4_low}; STEPS=${STEPS:-60000}; WORKERS=${WORKERS:-24}; DEVICE=${DEVICE:-cuda}; EXTRA=${EXTRA:-}
M=${M:-$HOME/roto_T800pro/assets/unitree_g1/g1_retarget.xml}; P1=${P1:-$HOME/roto_pairs}; V2=${V2:-$HOME/roto_pairs_v2}
PAIRS=${PAIRS:-"$P1 $V2/roto_lafan1 $V2/roto_100style $V2/small"}
MIX=${MIX-bones_seed=0.6,roto_100style=0.2,roto_lafan1=0.1,roto_ground_motions=0.03,roto_real_pico=0.03,roto_amass_hard=0.01,roto_extreme_motions=0.01,roto_extreme_demo=0.01,roto_high_dynamic_sequences=0.01}
say() { echo "$(date '+%m-%d %H:%M:%S')  $*"; }
mkdir -p "$RUNS/$N"
if [ -f "$RUNS/$N/rotonet_chain.pt" ]; then say "$N 已经训完，直接评估"; else
    say "开始训练 $N，进度看 $RUNS/$N.log"
    $PY -u -m pico2g1.train_rotonet --pairs $PAIRS ${MIX:+--mix $MIX} --mjcf "$M" --out "$RUNS/$N" --steps "$STEPS" --batch 1024 --lr 0.001 --d 448 --layers 3 --arch seq --enc 192 --tok 48 --tconv 0 \
        --device "$DEVICE" --workers "$WORKERS" --max-check-mm 35 --val-frac 0.02 --eval-clips 200 --save-every 5000 --seed 0 --noise-mm 0.5 --slide-weight 20 --acc-weight 1000 --prev-noise-max 15 --zero-wrist \
        --heading stable --mirror --fix-human --low-share 0.12 $EXTRA > "$RUNS/$N.log" 2>&1 || { say "!! 训练没跑完，看 $RUNS/$N.log 的末尾"; exit 1; }
    say "训练完成"
fi
CK=""; for n in $N v3_wide full_v1; do [ -f "$RUNS/$n/rotonet_chain.pt" ] && CK="$CK $RUNS/$n/rotonet_chain.pt"; done
say "评估：$CK"
$PY -u tools/eval_rotonet_heldout.py --ckpt $CK --pairs $PAIRS --mjcf "$M" --fix-human --low > "$HOME/v4_eval.txt" 2>&1 && say "评估完成：~/v4_eval.txt" || say "!! 评估出错，看 ~/v4_eval.txt 的末尾"
mkdir -p "$HOME/rotonet_upload" && cp "$RUNS/$N/rotonet_chain.pt" "$HOME/rotonet_upload/rotonet_$N.pt" && say "网络文件：~/rotonet_upload/rotonet_$N.pt"
