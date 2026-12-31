#!/usr/bin/env bash
# v7：把配对标签换成“手不穿身体”的 roto 重解结果，从 v6 接着训，再和 v6 一起评估。不需要网络。
#   nohup bash tools/train_v7.sh > ~/v7.log 2>&1 &
# 需要先跑完 tools/hand_collision_fix.sh。原数据、原配对、v6 只读，不删除任何文件；中断后重跑会接着做。环境变量：TRAIN=0 只做数据；GPU=显卡编号；WORKERS。
set -uo pipefail
R=$(cd "$(dirname "$0")/.." && pwd); cd "$R"
PY=${PY:-python3}; WORKERS=${WORKERS:-48}; ROTO=${ROTO:-$HOME/roto_T800pro}; M=${M:-$ROTO/assets/unitree_g1/g1_retarget.xml}; ARM=${ARM:-$HOME/mimiclite_g1_roto/datasets_arm}; FW=${FW:-$HOME/roto_full_work}; HW=${HW:-$HOME/roto_full_v2_work}
V4=${V4:-$HOME/roto_pairs_v4}; V7=${V7:-$HOME/roto_pairs_v7}; RUNS=${RUNS:-$HOME/rotonet_runs}; UP=${UP:-$HOME/rotonet_upload}; N=v7_hand
say() { echo "$(date '+%m-%d %H:%M:%S')  $*"; }
die() { say "!! $*"; exit 1; }
OTHER=$(ps -eo pid=,ppid=,args= | awk -v me=$$ -v up=$PPID '$1!=me && $2!=me && $1!=up && $3 ~ /bash$/ && $4 ~ /train_v7[.]sh$/ {print $1}' | head -1); [ -z "$OTHER" ] || die "已经有一个在跑（进程号 $OTHER）"
INIT=${INIT:-$RUNS/v6_arm/rotonet_chain.pt}; [ -f "$INIT" ] || INIT=$UP/rotonet_v6_arm.pt; [ -f "$INIT" ] || die "找不到 v6"
[ -f "$M" ] || die "没有 $M"; [ -f "$HW/lists.done" ] && [ -f "$HW/clips.done" ] || die "$HW 没做完"; 
VER=2                                                                                  # 换标签的算法改过就加 1：旧版的结果改名留着，从头换
if [ -e "$V7" ] && [ "$(cat "$V7/.version" 2>/dev/null)" != "$VER" ]; then T=$(date +%m%d_%H%M%S); mv "$V7" "${V7}_old_$T" && say "旧版换的标签改名为 ${V7}_old_$T" || die "改名失败"; [ -e "$RUNS/$N" ] && { mv "$RUNS/$N" "$RUNS/${N}_old_$T" || die "改名失败"; }; fi
mkdir -p "$V7"; echo "$VER" > "$V7/.version"

say "1 换标签"
swap() {  # 输出名 数据集...
    local o=$1; shift; local l=() b=() d
    [ -f "$V7/$o.done" ] && { echo "$o 已经换好"; return; }; [ -d "$V4/$o" ] || { say "!! 没有 $V4/$o，跳过"; return; }
    for d in "$@"; do [ -f "$ARM/$d/manifest.json" ] || continue; l+=("$ARM/$d"); [ -f "$FW/merged/$d/manifest.json" ] && b+=("$FW/merged/$d") || b+=("$ARM/$d"); done
    $PY -u tools/relabel_pairs.py --pairs "$V4/$o" --labels "${l[@]}" --base "${b[@]}" --solved "$HW/solved" --lists "$HW/lists" --out "$V7/$o" --workers "$WORKERS" || die "[$o] 换标签出错"
    touch "$V7/$o.done"
}
swap small roto_ground_motions roto_real_pico roto_extreme_demo roto_extreme_motions roto_high_dynamic_sequences roto_amass_hard; swap roto_lafan1 roto_lafan1; swap roto_100style roto_100style; swap bones roto_bones_seed_sym
P=""; for d in bones roto_lafan1 roto_100style small; do [ -d "$V7/$d" ] && P="$P $V7/$d"; done; [ -n "$P" ] || die "没有配对"
[ "${TRAIN:-1}" = 1 ] || { say "数据做完，没有训练（TRAIN=0）"; exit 0; }

[ -n "${GPU:-}" ] && export CUDA_VISIBLE_DEVICES=$GPU
if [ -f "$RUNS/$N/rotonet_chain.pt" ]; then say "2 $N 已经训完"; else
    say "2 从 v6 接着训 $N，进度看 $RUNS/$N.log"; mkdir -p "$RUNS/$N"
    $PY -u -m pico2g1.train_rotonet --pairs $P --mix ${MIX:-bones_seed=0.6,roto_100style=0.2,roto_lafan1=0.1,roto_ground_motions=0.03,roto_real_pico=0.03,roto_amass_hard=0.01,roto_extreme_motions=0.01,roto_extreme_demo=0.01,roto_high_dynamic_sequences=0.01} \
        --mjcf "$M" --out "$RUNS/$N" --init "$INIT" --steps "${STEPS:-25000}" --batch "${BATCH:-1024}" --lr 0.0003 --d 448 --layers 3 --arch seq --enc 192 --tok 48 --tconv 0 \
        --device "${DEVICE:-cuda}" --workers "${LOAD_WORKERS:-24}" --max-check-mm 35 --val-frac "${VAL:-0.02}" --eval-clips 200 --save-every 5000 --seed 0 --noise-mm 0.5 --slide-weight 20 --acc-weight 1000 --prev-noise-max 15 --zero-wrist \
        --heading stable --mirror --fix-human --low-share 0.12 --boost-share 0.10 > "$RUNS/$N.log" 2>&1 || die "训练没跑完，看 $RUNS/$N.log 的末尾"
fi
mkdir -p "$UP" && cp "$RUNS/$N/rotonet_chain.pt" "$UP/rotonet_$N.pt"
say "3 评估"
$PY -u tools/eval_rotonet_heldout.py --ckpt "$RUNS/$N/rotonet_chain.pt" "$INIT" --pairs $P --mjcf "$M" --fix-human --low --val-frac "${VAL:-0.02}" > "${EVAL:-$HOME/v7_eval.txt}" 2>&1 && say "评估完成：${EVAL:-$HOME/v7_eval.txt}" || say "!! 评估出错，看 ${EVAL:-$HOME/v7_eval.txt} 的末尾"
say "全部结束。请上传 ${EVAL:-$HOME/v7_eval.txt} 和 $UP/rotonet_$N.pt"
