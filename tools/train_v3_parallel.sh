#!/usr/bin/env bash
# 三版重定向网络同时训练（v3_stable / v3_hold / v3_wide，内容见 train_v3_queue.sh）。
# 已训完的跳过；正在训的保留、不打断；其余的逐个加上去：每加一个之前先看内存够不够，等前一个读完数据、真正开始训练了再加下一个。
# 会先结束原来的排队脚本（只结束“排队”，正在跑的那个训练继续），否则它之后会重复启动同一版。不删除任何文件。
# 用法：nohup bash tools/train_v3_parallel.sh > ~/rotonet_runs/parallel.log 2>&1 &
set -u
R=$(cd "$(dirname "$0")/.." && pwd); cd "$R"
RUNS=${RUNS:-$HOME/rotonet_runs}; PY=${PY:-python3}; POLL=${POLL:-10}; MEASURE=${MEASURE:-180}; RESERVE=${RESERVE:-8}
M=${M:-$HOME/roto_T800pro/assets/unitree_g1/g1_retarget.xml}; V2=$HOME/roto_pairs_v2; ME=$(id -u)
say() { echo "$(date '+%m-%d %H:%M:%S')  $*"; }
pids() { pgrep -u "$ME" -f -- "pico2g1.train_rotonet .*--out $RUNS/$1( |\$)"; }
running() { [ -n "$(pids "$1")" ]; }
steps() { grep '^step' "$RUNS/$1.log" 2>/dev/null | tail -1 | awk '{print $2}'; }
pss_gb() { local p s=0 v; for p in $(pids "$1"); do v=$(awk '/^Pss:/{print $2}' "/proc/$p/smaps_rollup" 2>/dev/null); s=$((s + ${v:-0})); done; echo $(((s + 1048575) / 1048576)); }
avail_gb() { awk '/^MemAvailable/{print int($2/1048576)}' /proc/meminfo; }

pkill -u "$ME" -f "tools/train_v3_queue.sh" && say "已结束原来的排队脚本（正在跑的训练不受影响）"
for p in $(pgrep -u "$ME" -f "pico2g1.train_rotonet"); do       # 更早的那条命令用的是 sh -c "训练1; 训练2"：只结束外层的 sh
    case "$(cat "/proc/$p/comm" 2>/dev/null)" in sh|dash|bash) kill "$p" && say "已结束串联两次训练的外层命令（正在跑的训练不受影响）";; esac
done
sleep 1
need=0
wait_started() {                                # 等到开始出 step；训练退出了就返回失败
    while [ -z "$(steps "$1")" ]; do running "$1" || return 1; sleep "$POLL"; done
    local g; g=$(pss_gb "$1"); [ "$g" -gt "$need" ] && need=$g; say "$1 在训练中，占内存约 $g GB；机器还剩 $(avail_gb) GB"
}
one() {
    local n=$1 d=$2; shift 2
    [ -f "$RUNS/$n/rotonet_chain.pt" ] && { say "$n 已经训完，跳过"; return; }
    if running "$n"; then say "$n 已经在训，保留"; return; fi
    if [ "$need" -gt 0 ] && [ "$(avail_gb)" -lt $((need * 3 / 2 + RESERVE)) ]; then
        say "!! 内存不够再加一个（还剩 $(avail_gb) GB，一个训练约 $need GB），$n 没有启动；等其他的训完后再运行一次本脚本"; return
    fi
    mkdir -p "$RUNS/$n"; say "$n 启动（宽度 $d，$*）"
    setsid nohup $PY -m pico2g1.train_rotonet --pairs "$HOME/roto_pairs" "$V2/roto_lafan1" "$V2/roto_100style" "$V2/small" \
        --mix bones_seed=0.6,roto_100style=0.2,roto_lafan1=0.1,roto_ground_motions=0.03,roto_real_pico=0.03,roto_amass_hard=0.01,roto_extreme_motions=0.01,roto_extreme_demo=0.01,roto_high_dynamic_sequences=0.01 \
        --mjcf "$M" --out "$RUNS/$n" --steps 60000 --batch 1024 --lr 0.001 --d "$d" --layers 3 --arch seq --enc 192 --tok 48 --tconv 0 --device cuda --workers 24 \
        --max-check-mm 35 --val-frac 0.02 --eval-clips 200 --save-every 5000 --seed 0 --noise-mm 0.5 --slide-weight 20 --acc-weight 1000 --prev-noise-max 15 --zero-wrist \
        "$@" > "$RUNS/$n.log" 2>&1 < /dev/null &
    sleep 3
    wait_started "$n" || say "!! $n 没有训起来，看 $RUNS/$n.log 的末尾"
}
ALL="v3_stable v3_hold v3_wide"
for n in $ALL; do running "$n" && wait_started "$n"; done       # 先量一下已经在跑的占多少内存
one v3_stable 352 --heading stable
one v3_hold 352 --heading hold
one v3_wide 448 --heading stable --mirror
declare -A s0; for n in $ALL; do s0[$n]=$(steps "$n"); done; sleep "$MEASURE"
say "一起跑时的速度（CPU 负载 $(cut -d' ' -f1 /proc/loadavg)，共 $(nproc) 核）："
for n in $ALL; do
    running "$n" || continue
    s1=$(steps "$n"); awk -v n="$n" -v a="${s0[$n]:-0}" -v b="${s1:-0}" -v t="$MEASURE" 'BEGIN{v=(b-a)/t; if(v>0) printf "   %-10s 第 %d 步，约 %.1f 步/秒，还要约 %.1f 小时\n",n,b,v,(60000-b)/v/3600; else printf "   %-10s 第 %d 步（没量出速度）\n",n,b}'
done
say "启动完成"
