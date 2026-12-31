#!/usr/bin/env bash
# 修 roto 标签里手臂停在错误解上的片段（肩顶在 129° 附近），得到新数据集 $NEW 和新配对 $V4，然后（默认）从 v5 接着训 v6 并评估。
#   nohup bash tools/arm_label_fix.sh > ~/arm_fix.log 2>&1 &
# 步骤：1 学 roto 的手臂习惯  2 找坏片段、修手臂  3 从修好的姿势过一遍 roto 的碰撞和地面约束  4 写新数据集  5 写新配对  6 统计剩下的坏标签  7 训 v6、评估
# 原数据集、原配对、v5 只读，不删除任何文件；中断后重跑会接着做。环境变量：TRAIN=0 只做数据；WORKERS；DEVICE。
set -u
R=$(cd "$(dirname "$0")/.." && pwd); cd "$R"
PY=${PY:-python3}; WORKERS=${WORKERS:-48}; ROTO=${ROTO:-$HOME/roto_T800pro}; M=${M:-$ROTO/assets/unitree_g1/g1_retarget.xml}; RB=${RB:-$HOME/roto_rubber/g1_rubber}
OLD=${OLD:-$HOME/mimiclite_g1_roto/datasets_rubber}; NEW=${NEW:-$HOME/mimiclite_g1_roto/datasets_arm}; WORK=${WORK:-$HOME/roto_arm}; V2=${V2:-$HOME/roto_pairs_v2}; V3=${V3:-$HOME/roto_pairs_v3}; V4=${V4:-$HOME/roto_pairs_v4}
RUNS=${RUNS:-$HOME/rotonet_runs}; FIT_EXTRA=${FIT_EXTRA:-}
say() { echo "$(date '+%m-%d %H:%M:%S')  $*"; }
die() { say "!! $*"; exit 1; }
[ -f "$M" ] || die "没有 $M"; [ -f "$RB/.done" ] || die "没有橡胶手机器人 $RB"
SMALL="roto_ground_motions roto_real_pico roto_extreme_demo roto_extreme_motions roto_high_dynamic_sequences roto_amass_hard"; NAMES=${NAMES:-"$SMALL roto_lafan1 roto_100style roto_bones_seed_sym"}
pairs_of() { case $1 in roto_bones_seed_sym) echo "$V3/bones";; roto_lafan1) echo "$V3/roto_lafan1";; roto_100style) echo "$V2/roto_100style";; *) echo "$V3/small";; esac; }
OTHER=$(ps -eo pid=,ppid=,args= | awk -v me=$$ -v up=$PPID '$1!=me && $2!=me && $1!=up && $3 ~ /bash$/ && $4 ~ /arm_label_fix[.]sh$/ {print $1}' | head -1)
[ -z "$OTHER" ] || die "已经有一个在跑（进程号 $OTHER）：先等它结束，或者先停掉它再运行"
VER=2                                                                                  # 修法改过就加 1：旧版做到一半的结果改名留着，从头做，免得新旧混在一起
if [ -e "$WORK" ] && [ "$(cat "$WORK/.version" 2>/dev/null)" != "$VER" ]; then
    T=$(date +%m%d_%H%M%S); say "发现旧版的结果，改名为 *_old_$T（没有删除）"
    for d in "$WORK" "$NEW" "$V4" "$RUNS/v6_arm"; do [ -e "$d" ] && { mv "$d" "${d}_old_$T" || die "改名失败：$d"; }; done
fi
mkdir -p "$WORK/in" "$WORK/solved" "$NEW" "$V4"; echo "$VER" > "$WORK/.version"

say "1 学 roto 的手臂习惯"
if [ -f "$WORK/map.npz" ]; then echo "已经学好"; else
    P=""; for d in "$V3/bones" "$V3/roto_lafan1" "$V2/roto_100style" "$V3/small"; do [ -d "$d" ] && P="$P $d"; done
    $PY -u tools/arm_label_fix.py fit --pairs $P --mjcf "$M" --out "$WORK/map.npz" --workers "$WORKERS" $FIT_EXTRA || die "没学成"
fi
for N in $NAMES; do
    [ -f "$OLD/$N/manifest.json" ] || { say "!! 没有 $OLD/$N，跳过"; continue; }
    [ -f "$WORK/$N.done" ] && { say "[$N] 已经做好"; continue; }
    say "2 [$N] 找坏片段、修手臂"
    if [ ! -f "$WORK/$N.fixed" ]; then
        [ -e "$WORK/in/$N" ] && die "$WORK/in/$N 是上次没做完的：把它改名后重跑"
        $PY -u tools/arm_label_fix.py fix --dataset "$OLD/$N" --pairs $(pairs_of "$N") --map "$WORK/map.npz" --mjcf "$M" --out "$WORK/in/$N" --workers "$WORKERS" || die "[$N] 修手臂出错"
        touch "$WORK/$N.fixed"
    fi
    if [ -s "$WORK/in/${N}_list.txt" ]; then
        say "3 [$N] 过 roto 的约束：$(wc -l < "$WORK/in/${N}_list.txt") 段，进度看 $WORK/${N}_solve.log"
        (cd "$ROTO" && PYTHONPATH=$R ${RPY:-uv run python} -u -m pico2g1.roto_clean "$WORK/in/$N" "$WORK/solved" --robot "$RB" --workers "$WORKERS" --only-list "$WORK/in/${N}_list.txt" --warm-input) > "$WORK/${N}_solve.log" 2>&1 || die "重解出错，看 $WORK/${N}_solve.log 的末尾"
        tail -1 "$WORK/${N}_solve.log"
    fi
    say "4 [$N] 写新数据集"
    [ -e "$NEW/$N" ] && die "$NEW/$N 是上次没写完的：把它改名后重跑"
    $PY -u tools/arm_label_fix.py merge --dataset "$OLD/$N" --solved "$WORK/solved" --list "$WORK/in/${N}_list.txt" --dest "$NEW/$N" --mjcf "$M" || die "[$N] 写数据集出错"
    touch "$WORK/$N.done"
done

say "5 写新配对"
swap() {  # 输出名 配对目录 数据集...
    local o=$1 p=$2; shift 2; local a=() b=() d
    [ -f "$V4/$o.done" ] && { echo "$o 已经写好"; return; }; [ -d "$p" ] || return 0
    for d in "$@"; do [ -d "$NEW/$d" ] && { a+=("$OLD/$d"); b+=("$NEW/$d"); }; done; [ ${#a[@]} -gt 0 ] || return 0
    $PY -u tools/rubber_pairs.py --pairs "$p" --old "${a[@]}" --new "${b[@]}" --out "$V4/$o" || die "写配对出错（$o）"
    touch "$V4/$o.done"
}
swap small "$V3/small" $SMALL; swap roto_lafan1 "$V3/roto_lafan1" roto_lafan1; swap roto_100style "$V2/roto_100style" roto_100style; swap bones "$V3/bones" roto_bones_seed_sym
P4=""; for d in bones roto_lafan1 roto_100style small; do [ -d "$V4/$d" ] && P4="$P4 $V4/$d"; done
say "6 剩下的坏标签"
$PY -u tools/shoulder_pin_report.py --pairs $P4 --mjcf "$M" 2>&1 | tee "$HOME/shoulder_pin_after.txt"
[ "${TRAIN:-1}" = 1 ] || { say "数据做完，没有训练（TRAIN=0）"; exit 0; }

N=v6_arm
if [ -f "$RUNS/$N/rotonet_chain.pt" ]; then say "7 $N 已经训完"; else
    say "7 从 v5 接着训 $N，进度看 $RUNS/$N.log"; mkdir -p "$RUNS/$N"
    $PY -u -m pico2g1.train_rotonet --pairs $P4 --mix ${MIX:-bones_seed=0.6,roto_100style=0.2,roto_lafan1=0.1,roto_ground_motions=0.03,roto_real_pico=0.03,roto_amass_hard=0.01,roto_extreme_motions=0.01,roto_extreme_demo=0.01,roto_high_dynamic_sequences=0.01} \
        --mjcf "$M" --out "$RUNS/$N" --init "$RUNS/v5_rubber/rotonet_chain.pt" --steps "${STEPS:-25000}" --batch 1024 --lr 0.0003 --d 448 --layers 3 --arch seq --enc 192 --tok 48 --tconv 0 \
        --device "${DEVICE:-cuda}" --workers "${LOAD_WORKERS:-24}" --max-check-mm 35 --val-frac 0.02 --eval-clips 200 --save-every 5000 --seed 0 --noise-mm 0.5 --slide-weight 20 --acc-weight 1000 --prev-noise-max 15 --zero-wrist \
        --heading stable --mirror --fix-human --low-share 0.12 --boost-share 0.10 > "$RUNS/$N.log" 2>&1 || die "训练没跑完，看 $RUNS/$N.log 的末尾"
fi
mkdir -p "$HOME/rotonet_upload" && cp "$RUNS/$N/rotonet_chain.pt" "$HOME/rotonet_upload/rotonet_$N.pt"
say "8 评估"
$PY -u tools/eval_rotonet_heldout.py --ckpt "$RUNS/$N/rotonet_chain.pt" "$RUNS/v5_rubber/rotonet_chain.pt" --pairs $P4 --mjcf "$M" --fix-human --low > "$HOME/v6_eval.txt" 2>&1 && say "评估完成：~/v6_eval.txt" || say "!! 评估出错，看 ~/v6_eval.txt 的末尾"
NETS="$N v5_rubber" P="$V4/roto_lafan1" OUT="$HOME/v6_lafan1.txt" bash tools/check_v4_lafan1.sh > /dev/null 2>&1 && say "LAFAN1 突变检查完成：~/v6_lafan1.txt" || say "!! LAFAN1 检查出错，看 ~/v6_lafan1.txt"
say "全部结束。请上传 ~/v6_eval.txt、~/v6_lafan1.txt 和 ~/rotonet_upload/rotonet_$N.pt"
