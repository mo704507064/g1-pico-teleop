#!/usr/bin/env bash
# 依次训练三版重定向网络（一张卡，不并行）；已经训完的跳过；有训练正在跑就先等它结束。
#   A v3_stable：朝向 stable，不加镜像      B v3_hold：朝向 hold，不加镜像      C v3_wide：和 full_v2 相同（stable + 镜像），宽度 352 → 448
# 用法：nohup bash tools/train_v3_queue.sh > ~/rotonet_runs/queue.log 2>&1 &
set -u
R=$(cd "$(dirname "$0")/.." && pwd); cd "$R"
RUNS=${RUNS:-$HOME/rotonet_runs}; PY=${PY:-python3}; POLL=${POLL:-60}
M=${M:-$HOME/roto_T800pro/assets/unitree_g1/g1_retarget.xml}; V2=$HOME/roto_pairs_v2
say() { echo "$(date '+%m-%d %H:%M:%S')  $*"; }
exec 9> "$RUNS/.queue.lock"; flock -n 9 || { say "已经有一个排队脚本在跑，这个退出"; exit 1; }
busy() { pgrep -u "$(id -u)" -f "pico2g1.train_rotonet" > /dev/null; }
busy && say "有训练正在跑，等它（以及它后面串着的）结束"
while busy; do sleep "$POLL"; done
one() {                                          # 名字 宽度 其余参数
    local n=$1 d=$2; shift 2
    [ -f "$RUNS/$n/rotonet_chain.pt" ] && { say "$n 已经训完，跳过"; return; }
    mkdir -p "$RUNS/$n"; say "$n 开始（宽度 $d，$*）"
    $PY -m pico2g1.train_rotonet --pairs "$HOME/roto_pairs" "$V2/roto_lafan1" "$V2/roto_100style" "$V2/small" \
        --mix bones_seed=0.6,roto_100style=0.2,roto_lafan1=0.1,roto_ground_motions=0.03,roto_real_pico=0.03,roto_amass_hard=0.01,roto_extreme_motions=0.01,roto_extreme_demo=0.01,roto_high_dynamic_sequences=0.01 \
        --mjcf "$M" --out "$RUNS/$n" --steps 60000 --batch 1024 --lr 0.001 --d "$d" --layers 3 --arch seq --enc 192 --tok 48 --tconv 0 --device cuda --workers 24 \
        --max-check-mm 35 --val-frac 0.02 --eval-clips 200 --save-every 5000 --seed 0 --noise-mm 0.5 --slide-weight 20 --acc-weight 1000 --prev-noise-max 15 --zero-wrist \
        "$@" > "$RUNS/$n.log" 2>&1 9>&-
    local rc=$?
    [ $rc = 0 ] && say "$n 完成" || say "!! $n 出错（返回值 $rc），看 $RUNS/$n.log；继续下一版"
}
one v3_stable 352 --heading stable
one v3_hold 352 --heading hold
one v3_wide 448 --heading stable --mirror
say "全部结束"
