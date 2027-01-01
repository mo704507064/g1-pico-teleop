#!/usr/bin/env bash
# v8：PICO → 机器人动作的转换网络，从 v7 接着训。在下载服务器上跑，用一张空闲的显卡，不联网；不动别人的进程，不改不删旧文件。训练中断的话重跑会从 v7 重新开始训。
#   nohup bash tools/train_v8.sh > ~/v8.log 2>&1 &          可选：GPU=显卡编号  STEPS=步数  PAIRS=配对目录
# 和 v7 比改了四处（PICO 里踩着的脚会滑，由网络前面的 pico2g1/foot_hold.py 还原，不靠网络学）：
#   1 标签：全部来源从头用 roto 重新解过（左右对称的机器人，和策略训练用的是同一套动作），三次样条加密，少了折线带来的腿抖
#   2 数据：武术、跪爬、Xtreme 这些以前没有的来源也进来，每个给很小的比例
#   3 跑、跳、踢腿、摔倒起身多取一些
#   4 抬脚：roto 的标签里走、跑时脚底比真人低 0.5–1.3 厘米（机器人脚尖长，摆动时朝下），补到真人的 1.1 倍（pico2g1/lift.py；网络自己会低一成左右）
# 备选 STAMP=3.5：训练时让样本标的时刻随机错几毫秒（真机 PICO 就是这样）。小规模试过，参考里的腿抖少 10–20%，但机器人身上没有差别、踢腿低一点，先不开
set -uo pipefail
R=$(cd "$(dirname "$0")/.." && pwd); cd "$R"; W=${W:-$HOME/retarget_v3_work}; PAIRS=${PAIRS:-$HOME/roto_pairs_v8}; M=${M:-$W/g1_final/g1_retarget.xml}; RUNS=${RUNS:-$HOME/rotonet_runs}; UP=${UP:-$HOME/rotonet_upload}; N=v8; EVAL=${EVAL:-$HOME/v8_eval.txt}
say() { echo "$(date '+%m-%d %H:%M:%S')  $*"; }
die() { say "!! $*"; exit 1; }
OTHER=$(ps -eo pid=,ppid=,args= | awk -v me=$$ -v up=$PPID '$1!=me && $2!=me && $1!=up && $3 ~ /bash$/ && $4 ~ /train_v8[.]sh$/ {print $1}' | head -1); [ -z "$OTHER" ] || die "已经有一个在跑（进程号 $OTHER）。看进度：tail -3 $RUNS/$N.log"
say "1 检查"
busy() { ps -u "$(id -u)" -o args= | awk '$1 ~ /bash$/ && $2 ~ /retarget_all[.]sh$/ {f = 1} END {exit !f}'; }
if busy; then say "   数据还在重新解（retarget_all.sh 在跑），等它做完自动开始训练。看它的进度：tail -5 ~/retarget_all.log"; while busy; do sleep "${POLL:-120}"; done; fi
[ -d "$PAIRS/bones" ] && [ -f "$M" ] || die "新的配对还没做好（$PAIRS）：先等 start_retarget.sh 跑到“全部结束”，再运行这个。看它的进度：tail -5 ~/retarget_all.log"
[ -d "$PAIRS/small" ] || say "   注意：没有 $PAIRS/small，武术、跪爬这些只有机器人动作的来源这次不进来（上一步没找到带 torch 的 Python）"
INIT=${INIT:-}; for f in "$RUNS/v7_hand/rotonet_chain.pt" "$UP/rotonet_v7_hand.pt"; do [ -n "$INIT" ] || { [ -f "$f" ] && INIT=$f; }; done; [ -f "$INIT" ] || die "找不到 v7（$RUNS/v7_hand/rotonet_chain.pt）。在别处的话：INIT=路径 再运行"
PY=""; for p in "${TORCH_PY:-}" python3 python "$HOME/roto_T800pro/.venv/bin/python"; do [ -n "$p" ] && "$p" -c "import torch, mujoco, numpy, scipy" 2> /dev/null && { PY=$p; break; }; done; [ -n "$PY" ] || die "没有带 torch、mujoco、scipy 的 Python：进到训 v7 时用的环境里再运行，或者 TORCH_PY=那个python 再运行"
CORES=$(env -u OMP_NUM_THREADS nproc); WORKERS=${LOAD_WORKERS:-$(( CORES / 3 < 24 ? CORES / 3 : 24 ))}; DEVICE=${DEVICE:-cuda}
if [ "$DEVICE" = cuda ]; then
    "$PY" -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" || die "这个 Python（$PY）用不了显卡"
    if [ -z "${GPU:-}" ]; then GPU=$(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits | awk -F', *' '$2 < 2000 && $3 < 20 {print $1; exit}'); [ -n "$GPU" ] || { nvidia-smi --query-gpu=index,memory.used,memory.free,utilization.gpu --format=csv; die "没有空闲的显卡。等一张空出来再运行；或者挑一张剩余显存 6 GB 以上的：GPU=编号 再运行"; }; fi
    export CUDA_VISIBLE_DEVICES=$GPU; say "   用第 $GPU 张显卡"
fi
P=""; for d in bones roto_lafan1 roto_100style small; do [ -d "$PAIRS/$d" ] && P="$P $PAIRS/$d"; done; mkdir -p "$RUNS/$N" "$UP"
if [ -f "$RUNS/$N/rotonet_chain.pt" ]; then say "2 $N 已经训完"; else
    say "2 从 v7 接着训 $N，进度看 $RUNS/$N.log"
    "$PY" -u -m pico2g1.train_rotonet --pairs $P --mix "${MIX:-bones_seed=0.6,roto_100style=0.15,roto_lafan1=0.12,rest=0.015}" --mjcf "$M" --out "$RUNS/$N" --init "$INIT" --steps "${STEPS:-40000}" --batch "${BATCH:-1024}" --lr 0.0003 --d 448 --layers 3 --arch seq --enc 192 --tok 48 --tconv 0 \
        --device "$DEVICE" --workers "$WORKERS" --max-check-mm 35 --val-frac "${VAL:-0.02}" --eval-clips "${EVAL_CLIPS:-200}" --save-every 5000 --seed 0 --noise-mm 0.5 --slide-weight 20 --acc-weight 1000 --prev-noise-max 15 --zero-wrist --heading stable --mirror --fix-human \
        --low-share 0.12 --boost "fall|stumble|push|trip|slip|getup|get_up|tumble|roll|crawl|_(jog|run|sprint|jump|hop|leap|kick)" --boost-share 0.2 --fine-labels --lift-feet "${LIFT:-1.1}" --stamp-ms "${STAMP:-0}" > "$RUNS/$N.log" 2>&1 || { tail -5 "$RUNS/$N.log" | cut -c1-300; die "训练没跑完，把上面几行发给我"; }
fi
cp "$RUNS/$N/rotonet_chain.pt" "$UP/rotonet_$N.pt"
say "3 和 v7 比（同一批没练过的动作）"
"$PY" -u tools/eval_rotonet_heldout.py --ckpt "$RUNS/$N/rotonet_chain.pt" "$INIT" --pairs $P --mjcf "$M" --fix-human --low --pico-feet --val-frac "${VAL:-0.02}" --eval-clips "${EVAL_CLIPS:-200}" > "$EVAL" 2>&1 || { tail -5 "$EVAL" | cut -c1-300; die "评估出错，把上面几行发给我"; }
say "全部结束。把这两个文件发给我：$UP/rotonet_$N.pt 和 $EVAL"
