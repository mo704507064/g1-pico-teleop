#!/usr/bin/env bash
# 训练遥操作策略并考试，在训练服务器上跑（docs/policy_training_plan.md）。
#   nohup bash tools/train_policy.sh > ~/policy.log 2>&1 &          # 默认训 T3、T4，再和官方策略一起考试
#   bash tools/train_policy.sh T1 T2                                # 只在 T3、T4 不达标时才需要：查是配方还是数据的问题
# T1 官方动作库 + 真机配方（10 帧前瞻）   T2 = T1 + 60 ms 前瞻   T3 = T2 换成修好的 roto 库   T4 = T3 + 低姿态、地面、真实 PICO 片段
# T6 = T4 + 脚踝单独打分   T7 = T6 + 已知的未来帧数可变（75 / 55 / 35 / 15 ms 缓冲用同一个策略）。T8 = T7 + 手臂比腿提前（腿 75 ms、手臂 75 到 −5 ms 都练）。改动在 integration/partymimic/improve.py，打在 $OUT/partymimic_x 这份拷贝上，原仓库不动
# T9 = T7 + 库里加“腿在走、双手举过肩膀”的片段（integration/partymimic/arms_mix.py）+ 滞后 5–30 ms、每台固定、动力学模型看得见（lag_aware.py，打在 $OUT/partymimic_x3）。75 ms 缓冲不变
# T10 = T9 + 训练时两腿不到 5 cm 就扣分（leg_clear.py，打在 $OUT/partymimic_x4）+ 库里加一字步、交叉步、跑步（cross_mix.py）。T10b = 同样的库，扣分的权重只有 0.3，用来看权重是不是太重
# T11 = T10 + 不理想的电机（motor_model.py，打在 $OUT/partymimic_x5）：刚度 ±20%、阻尼 ±40%、力气 80–100%、干摩擦 0–2%、阶跃响应 0–8 ms、延时每拍抖 ±5 ms、各段重量 ±15%。库和 T10 一样。T11b = 范围减半，用来看范围是不是太大
# T12 = T11 + 按真机测出来的电机练（real_motor.py，打在 $OUT/partymimic_x6）：髋、膝一起出力 70–100%（真机约 84%），其余关节 85–100%，阻尼以真机测的倍数为中心 ±25%，干摩擦按真机的量级，延时 0–30 ms（T11 在 0 ms 时腿会抖）。T12b = 范围窄，贴着真机测的数
# T13 = T11 + 脚抬到位、落地不抖（foot_work.py，打在 $OUT/partymimic_x7）：参考里抬着的脚，鞋底没到参考高度（再加最多 1 cm）就扣分；参考里踩着的脚，晃、滑就扣分。T13b = 两项权重减半，看权重是不是太大
# T14 = 整体版（whole.py，打在 $OUT/partymimic_x8）：电机、摩擦、滞后都从真机参数表 robot/g1.json 抽，代替 T11 手写的范围；十项评分（robot/card.json）代替 T13 那两项，目标是 T11 在同一个训练场里成绩的几成，权重在训练中自动调；库 = T10 的库 + 断流片段（stall_mix.py）。T14b = 同样的评分，权重不自动调，看自动调有没有用
# T15 = T14 + 机器人自己找平衡（balance.py，打在 $OUT/partymimic_x9）：没落地的脚按身体速度差挪落脚点，落地后允许下沉、不许弹回；平衡项代替两脚间距；权重自动调。库和真机参数表与 T14 相同
# T16 = T15 + 腿不抖（calm.py，打在 $OUT/partymimic_x10）：“指令平稳”那一项改成腿关节比参考多动多快，目标 T11 的六成
# T17 = T16 + 腿晚 40 ms 到（代码和 T16 同一份 $OUT/partymimic_x10）：参考多看 2 帧，缓冲 115 ms，腿比人晚约 105 ms；手臂提前 2 帧，延时和原来一样。T17b = 手臂不提前，全身都晚。同一个策略也能用 75 ms 缓冲
# T18 = 跟人的姿势 + 跟人的动态（human_scale.py，打在 $OUT/partymimic_x12）：没有手写的走路打分、没有自动调权重；腿和腰怎么动和同一时刻的真人比，按快慢分开，用真人自己的大小当尺子（从动作库算）。--human 2。脚踝不再单独打分。T18b = --human 5，看动态占多少合适。75 ms 缓冲和 T16 一样
# T19 = T18 + 脚掌平着落地（flat_foot.py，打在 $OUT/partymimic_x13）：策略看到的参考不变，训练里拿来比的脚换成放平的。T19b = T18b + 同样的改动
# T20 = T19 的打分改对（how_much.py，打在 $OUT/partymimic_x14）：T18/T19 的尺子让“少动”占便宜，脚抬不起来；改成动多大、什么时候动、多出来的抖分开算。抖占 2 份；T20b 占 1 份
# T22b = T20b + 动态占 5 份（以前 2 份）；T22 = T22b + 打分多一组“走了多远、朝哪转”（go_turn.py，打在 $OUT/partymimic_x15；一共 6.25 份，原来每组的分量和 T22b 一样）；T22c = T22 + 训练 40000 步、学习率走完。每版只多改一样
# T21 = T20 的训练方法 + 统一动作集（motion_set.py：所有来源过完 roto 的动作，同一套规则挑选，$OUT/motion_set/policy）+ 训练 60000 步（以前 12000）
# 真机配方就是 PartyMimic 仓库的默认参数：电机指令晚 5–20 ms，惯量、阻尼、接触随机，手腕按骨盆系打分；PD 增益不改。--goal_frames 3 = 参考最远到 60 ms，配 75 ms 缓冲。
# 需要：$PARTY（PartyMimic 仓库和它的 .venv，只读不改）、$ROTO（从下载服务器拷来的 lib_t4、lists、holdout）。
# 只用空闲的显卡（占用低于 3 GB），不动别人的程序；GPUS="0" 可以直接指定，不查 nvidia-smi；几张空闲就同时训几个。训完的会跳过，可以重复运行。
set -uo pipefail
R=$(cd "$(dirname "$0")/.." && pwd); ROTO=${ROTO:-$HOME/roto_full_v2}; [ -d "$ROTO" ] || ROTO=$HOME/roto_full; OUT=${OUT:-$HOME/policy_runs}; ITERS=${ITERS:-12000}; SEED=${SEED:-0}; COMMIT=b883605
say() { echo "$(date '+%m-%d %H:%M:%S')  $*"; }
die() { say "!! $*"; exit 1; }
RUNS=("$@"); [ $# -gt 0 ] || RUNS=(T3 T4)
[ -n "${PARTY:-}" ] || PARTY=$(dirname "$(dirname "$(dirname "$(find "$HOME" -maxdepth 5 -path '*src/partymimic/train.py' -not -path '*/roto_full_work/*' 2>/dev/null | head -1)")")")
[ -f "$PARTY/src/partymimic/train.py" ] || die "找不到 PartyMimic 仓库，请写成 PARTY=仓库目录"; PY=${PYTHON:-$PARTY/.venv/bin/python}; [ -x "$PY" ] || die "没有 $PY（PartyMimic 的环境）"
H=$(git -C "$PARTY" log -1 --format=%h 2>/dev/null | cut -c1-7); [ "$H" = $COMMIT ] || die "$PARTY 的版本是 $H，方案按 $COMMIT 写的：先别训，把这行发给我"
[ -z "$(git -C "$PARTY" status --porcelain -- src scripts)" ] || die "$PARTY 里的代码被改过：用没改过的一份，写成 PARTY=目录"
say "PartyMimic：$PARTY（$H）"; mkdir -p "$OUT/upload"

lib() {  # 每一版的动作库
    case $1 in
        T1|T2) echo "${G1MIX:-$PARTY/data/motions/g1_mix}";;
        T3) echo "$OUT/lib_t3";;
        T4|T6|T7|T8) echo "$ROTO/lib_t4";;
        T9) echo "$OUT/lib_t9";;
        T10|T10b|T11|T11b|T12|T12b|T13|T13b) echo "$OUT/lib_t10";;
        T14|T14b|T15|T16|T17|T17b|T18|T18b|T19|T19b|T20|T20b|T22b|T22|T22c) echo "$OUT/lib_t14";;
        T21) echo "$OUT/motion_set/policy";;
        *) die "不认识 $1（可用 T1 T2 T3 T4 T6 T7 T8 T9 T10 T10b T11 T11b T12 T12b T13 T13b T14 T14b T15 T16 T17 T17b T18 T18b T19 T19b T20 T20b T22b T22 T22c T21）" >&2; exit 1;;
    esac
}
for r in "${RUNS[@]}"; do case $r in T3|T4|T6|T7|T8|T9|T10|T10b|T11|T11b|T12|T12b|T13|T13b|T14|T14b|T15|T16|T17|T17b|T18|T18b|T19|T19b|T20|T20b|T22b|T22|T22c|T21)
    [ -d "$ROTO/lib_t4" ] && [ -f "$ROTO/lists/t3.txt" ] || die "没有 $ROTO/lib_t4 和 lists：先从下载服务器拷过来"
    n=$(find "$ROTO/lib_t4/" -name '*.npz' | wc -l); [ "$n" = "$(wc -l < "$ROTO/lists/t4.txt")" ] && [ -z "$(find "$ROTO/lib_t4/" -xtype l -print -quit)" ] || die "$ROTO/lib_t4 有 $n 段，清单是 $(wc -l < "$ROTO/lists/t4.txt") 段，或有断掉的链接：没拷完"
    if [ ! -d "$OUT/lib_t3" ]; then mkdir -p "$OUT/lib_t3.part" && sed "s#^#$ROTO/lib_t4/#; s#\$#.npz#" "$ROTO/lists/t3.txt" | tr '\n' '\0' | xargs -0 -r ln -sf -t "$OUT/lib_t3.part" && mv "$OUT/lib_t3.part" "$OUT/lib_t3" || die "做 lib_t3 出错"; fi
    [ "$(find -L "$OUT/lib_t3" -name '*.npz' -type f | wc -l)" = "$(wc -l < "$ROTO/lists/t3.txt")" ] || die "$OUT/lib_t3 的段数和清单不同";; esac; done

PX=$PARTY; X=$OUT/partymimic_x2
case " ${RUNS[*]} " in *" T6 "*|*" T7 "*|*" T8 "*|*" T9 "*|*" T10 "*|*" T10b "*|*" T11 "*|*" T11b "*|*" T12 "*|*" T12b "*|*" T13 "*|*" T13b "*|*" T14 "*|*" T14b "*|*" T15 "*|*" T16 "*|*" T17 "*|*" T17b "*|*" T18 "*|*" T18b "*|*" T19 "*|*" T19b "*|*" T20 "*|*" T20b "*|*" T22b "*|*" T22 "*|*" T22c "*|*" T21 "*) 
    [ -d "$X" ] || { git clone -q "$PARTY" "$X.part" && git -C "$X.part" checkout -q $COMMIT && mv "$X.part" "$X"; } || die "拷贝 PartyMimic 出错"
    "$PY" "$R/integration/partymimic/improve.py" "$X" || die "打改动出错";; esac
[ -f "$X/.improved" ] && PX=$X                                                         # 考试用打过改动的那份：不开开关时和原版逐位相同
X3=$OUT/partymimic_x3
case " ${RUNS[*]} " in *" T9 "*)
    [ ! -e "$X3.part" ] || mv "$X3.part" "$X3.part_old_$(date +%m%d_%H%M%S)"; [ -d "$X3" ] || { git clone -q "$PARTY" "$X3.part" && git -C "$X3.part" checkout -q $COMMIT && "$PY" "$R/integration/partymimic/improve.py" "$X3.part" && "$PY" "$R/integration/partymimic/lag_aware.py" "$X3.part" && mv "$X3.part" "$X3"; } || die "拷贝 PartyMimic、打改动出错"
    [ -f "$X3/.lag_aware" ] || die "$X3 没有打上滞后的改动"
    [ -d "$OUT/lib_t9" ] || "$PY" "$R/integration/partymimic/arms_mix.py" --lib "$ROTO/lib_t4" --out "$OUT/lib_t9" 2>&1 | tee "$OUT/lib_t9.txt"; [ -d "$OUT/lib_t9" ] || die "做 lib_t9 出错";; esac
X4=$OUT/partymimic_x4
case " ${RUNS[*]} " in *" T10 "*|*" T10b "*)
    [ ! -e "$X4.part" ] || mv "$X4.part" "$X4.part_old_$(date +%m%d_%H%M%S)"; [ -d "$X4" ] || { git clone -q "$PARTY" "$X4.part" && git -C "$X4.part" checkout -q $COMMIT && "$PY" "$R/integration/partymimic/improve.py" "$X4.part" && "$PY" "$R/integration/partymimic/lag_aware.py" "$X4.part" && "$PY" "$R/integration/partymimic/leg_clear.py" "$X4.part" && mv "$X4.part" "$X4"; } || die "拷贝 PartyMimic、打改动出错"
    [ -f "$X4/.leg_clear" ] || die "$X4 没有打上两腿距离的改动"; [ -d "$OUT/lib_t9" ] || die "没有 $OUT/lib_t9：T9 没在这台机器上训过"
    [ -d "$OUT/lib_t10" ] || "$PY" "$R/integration/partymimic/cross_mix.py" --lib "$OUT/lib_t9" --out "$OUT/lib_t10" ${MIX_ARGS:-} 2>&1 | tee "$OUT/lib_t10.txt"; [ -d "$OUT/lib_t10" ] || die "做 lib_t10 出错";; esac
X5=$OUT/partymimic_x5
case " ${RUNS[*]} " in *" T11 "*|*" T11b "*)
    [ ! -e "$X5.part" ] || mv "$X5.part" "$X5.part_old_$(date +%m%d_%H%M%S)"; [ -d "$X5" ] || { git clone -q "$PARTY" "$X5.part" && git -C "$X5.part" checkout -q $COMMIT && "$PY" "$R/integration/partymimic/improve.py" "$X5.part" && "$PY" "$R/integration/partymimic/lag_aware.py" "$X5.part" && "$PY" "$R/integration/partymimic/leg_clear.py" "$X5.part" && "$PY" "$R/integration/partymimic/motor_model.py" "$X5.part" && mv "$X5.part" "$X5"; } || die "拷贝 PartyMimic、打改动出错"
    [ -f "$X5/.motor_model" ] || die "$X5 没有打上电机模型的改动"; [ -d "$OUT/lib_t10" ] || die "没有 $OUT/lib_t10：T10 没在这台机器上训过";; esac
X6=$OUT/partymimic_x6
case " ${RUNS[*]} " in *" T12 "*|*" T12b "*)
    [ ! -e "$X6.part" ] || mv "$X6.part" "$X6.part_old_$(date +%m%d_%H%M%S)"; [ -d "$X6" ] || { git clone -q "$PARTY" "$X6.part" && git -C "$X6.part" checkout -q $COMMIT && for f in improve lag_aware leg_clear motor_model real_motor; do "$PY" "$R/integration/partymimic/$f.py" "$X6.part" || exit 1; done && mv "$X6.part" "$X6"; } || die "拷贝 PartyMimic、打改动出错"
    [ -f "$X6/.real_motor" ] || die "$X6 没有打上真机电机的改动"; [ -d "$OUT/lib_t10" ] || die "没有 $OUT/lib_t10：T10 没在这台机器上训过";; esac
X7=$OUT/partymimic_x7
case " ${RUNS[*]} " in *" T13 "*|*" T13b "*)
    [ ! -e "$X7.part" ] || mv "$X7.part" "$X7.part_old_$(date +%m%d_%H%M%S)"; [ -d "$X7" ] || { git clone -q "$PARTY" "$X7.part" && git -C "$X7.part" checkout -q $COMMIT && for f in improve lag_aware leg_clear motor_model foot_work; do "$PY" "$R/integration/partymimic/$f.py" "$X7.part" || exit 1; done && mv "$X7.part" "$X7"; } || die "拷贝 PartyMimic、打改动出错"
    [ -f "$X7/.foot_work" ] || die "$X7 没有打上抬脚、落脚的改动"; [ -d "$OUT/lib_t10" ] || die "没有 $OUT/lib_t10：T10 没在这台机器上训过";; esac
X8=$OUT/partymimic_x8; FILE=$R/robot/g1.json; CARD=$R/robot/card.json; T11PT=${T11PT:-$OUT/upload/T11.pt}; X9=$OUT/partymimic_x9; REF=$OUT/card_ref_$(cat "$FILE" "$CARD" 2>/dev/null | sha256sum | cut -c1-8).json; REF9=${REF%.json}_t15.json; X10=$OUT/partymimic_x10; REF10=${REF%.json}_t16.json; X12=$OUT/partymimic_x12; X13=$OUT/partymimic_x13; X14=$OUT/partymimic_x14; X15=$OUT/partymimic_x15
case " ${RUNS[*]} " in *" T14 "*|*" T14b "*|*" T15 "*|*" T16 "*|*" T17 "*|*" T17b "*|*" T18 "*|*" T18b "*|*" T19 "*|*" T19b "*|*" T20 "*|*" T20b "*|*" T22b "*|*" T22 "*|*" T22c "*|*" T21 "*)
    [ -f "$FILE" ] && [ -f "$CARD" ] && [ -s "$T11PT" ] || die "没有 $FILE、$CARD 或 $T11PT"
    [ ! -d "$X8" ] || grep -q "v2" "$X8/.whole" 2>/dev/null || mv "$X8" "$X8.old_$(date +%m%d_%H%M%S)" || die "挪走旧的 $X8 出错"
    [ ! -e "$X8.part" ] || mv "$X8.part" "$X8.part_old_$(date +%m%d_%H%M%S)"; [ -d "$X8" ] || { git clone -q "$PARTY" "$X8.part" && git -C "$X8.part" checkout -q $COMMIT && for f in improve lag_aware leg_clear motor_model foot_work whole; do "$PY" "$R/integration/partymimic/$f.py" "$X8.part" || exit 1; done && mv "$X8.part" "$X8"; } || die "拷贝 PartyMimic、打改动出错"
    [ -f "$X8/.whole" ] || die "$X8 没有打上整体版的改动"; [ -d "$OUT/lib_t10" ] || die "没有 $OUT/lib_t10：T10 没在这台机器上训过"
    [ -d "$OUT/lib_t14" ] || "$PY" "$R/integration/partymimic/stall_mix.py" --lib "$OUT/lib_t10" --out "$OUT/lib_t14" --robot "$FILE" ${STALL_ARGS:-} 2>&1 | tee "$OUT/lib_t14.txt"; [ -d "$OUT/lib_t14" ] || die "做 lib_t14 出错"
    case " ${RUNS[*]} " in *" T15 "*|*" T16 "*|*" T17 "*|*" T17b "*)
        [ ! -e "$X9.part" ] || mv "$X9.part" "$X9.part_old_$(date +%m%d_%H%M%S)"; [ -d "$X9" ] || { cp -r "$X8" "$X9.part" && "$PY" "$R/integration/partymimic/balance.py" "$X9.part" && mv "$X9.part" "$X9"; } || die "拷贝 PartyMimic、打 T15 的改动出错"; [ -f "$X9/.balance" ] || die "$X9 没有打上 T15 的改动";; esac
    case " ${RUNS[*]} " in *" T16 "*|*" T17 "*|*" T17b "*)
        [ ! -e "$X10.part" ] || mv "$X10.part" "$X10.part_old_$(date +%m%d_%H%M%S)"; [ -d "$X10" ] || { cp -r "$X9" "$X10.part" && "$PY" "$R/integration/partymimic/calm.py" "$X10.part" && mv "$X10.part" "$X10"; } || die "拷贝 PartyMimic、打 T16 的改动出错"; [ -f "$X10/.calm" ] || die "$X10 没有打上 T16 的改动";; esac
    case " ${RUNS[*]} " in *" T18 "*|*" T18b "*|*" T19 "*|*" T19b "*|*" T20 "*|*" T20b "*|*" T22b "*|*" T22 "*|*" T22c "*|*" T21 "*)
        [ ! -e "$X12.part" ] || mv "$X12.part" "$X12.part_old_$(date +%m%d_%H%M%S)"; [ -d "$X12" ] || { cp -r "$X8" "$X12.part" && "$PY" "$R/integration/partymimic/human_scale.py" "$X12.part" && mv "$X12.part" "$X12"; } || die "拷贝 PartyMimic、打 T18 的改动出错"; [ -f "$X12/.human" ] || die "$X12 没有打上 T18 的改动";; esac
    case " ${RUNS[*]} " in *" T19 "*|*" T19b "*|*" T20 "*|*" T20b "*|*" T22b "*|*" T22 "*|*" T22c "*|*" T21 "*)
        [ ! -e "$X13.part" ] || mv "$X13.part" "$X13.part_old_$(date +%m%d_%H%M%S)"; [ -d "$X13" ] || { cp -r "$X12" "$X13.part" && "$PY" "$R/integration/partymimic/flat_foot.py" "$X13.part" && mv "$X13.part" "$X13"; } || die "拷贝 PartyMimic、打 T19 的改动出错"; [ -f "$X13/.flat" ] || die "$X13 没有打上 T19 的改动";; esac
    case " ${RUNS[*]} " in *" T20 "*|*" T20b "*|*" T22b "*|*" T22 "*|*" T22c "*|*" T21 "*)
        [ ! -e "$X14.part" ] || mv "$X14.part" "$X14.part_old_$(date +%m%d_%H%M%S)"; [ -d "$X14" ] || { cp -r "$X13" "$X14.part" && "$PY" "$R/integration/partymimic/how_much.py" "$X14.part" && mv "$X14.part" "$X14"; } || die "拷贝 PartyMimic、打 T20 的改动出错"; [ -f "$X14/.much" ] || die "$X14 没有打上 T20 的改动";; esac
    case " ${RUNS[*]} " in *" T22b "*|*" T22 "*|*" T22c "*)
        [ ! -e "$X15.part" ] || mv "$X15.part" "$X15.part_old_$(date +%m%d_%H%M%S)"; [ -d "$X15" ] || { cp -r "$X14" "$X15.part" && "$PY" "$R/integration/partymimic/go_turn.py" "$X15.part" && mv "$X15.part" "$X15"; } || die "拷贝 PartyMimic、打 T22 的改动出错"; [ -f "$X15/.go" ] || die "$X15 没有打上 T22 的改动";; esac;; esac
T9ARGS="--ankle_kernel ${ANKLE:-0.5} --known_future ${KNOWN:-4:0.5,3:0.2,2:0.2,1:0.1} --act_lag_env ${LAG:-1,6}"
T11ARGS="$T9ARGS --leg_clear 1.0 --leg_margin 0.05"
T12ARGS="${T11ARGS/--act_lag_env ${LAG:-1,6}/--act_lag_env ${LAG12:-0,6}} --motor_strength 0.9,1 --motor_tau 0,8 --act_lag_jit 1 --dr_links 0.85,1.15 --real_kd 1"
T14ARGS="--ankle_kernel ${ANKLE:-0.5} --known_future ${KNOWN:-4:0.5,3:0.2,2:0.2,1:0.1} --leg_clear 1.0 --leg_margin 0.05 --act_lag_jit 1 --dr_links 0.85,1.15 --robot_file $FILE --card $CARD"
T18ARGS="--known_future ${KNOWN:-4:0.5,3:0.2,2:0.2,1:0.1} --leg_clear 1.0 --leg_margin 0.05 --act_lag_jit 1 --dr_links 0.85,1.15 --robot_file $FILE"
extra() { case $1 in
    T14) echo "$T14ARGS --card_ref $REF --card_auto 1";;
    T14b) echo "$T14ARGS --card_ref $REF --card_auto 0";;
    T15) echo "$T14ARGS --card_ref $REF9 --card_auto 1";;
    T16) echo "$T14ARGS --card_ref $REF10 --card_auto 1";;
    T18) echo "$T18ARGS --human ${HUMAN18:-2}";; T18b) echo "$T18ARGS --human ${HUMAN18B:-5}";;
    T19) echo "$T18ARGS --human ${HUMAN18:-2} --flat_land 1";; T19b) echo "$T18ARGS --human ${HUMAN18B:-5} --flat_land 1";;
    T20) echo "$T18ARGS --human ${HUMAN20:-2} --human_fast ${FAST20:-2} --flat_land 1";; T20b) echo "$T18ARGS --human ${HUMAN20:-2} --human_fast ${FAST20B:-1} --flat_land 1";;
    T22b) echo "$T18ARGS --human ${HUMAN22B:-5} --human_fast ${FAST20B:-1} --flat_land 1";;
    T22) echo "$T18ARGS --human ${HUMAN22:-6.25} --human_fast ${FAST20B:-1} --human_go 1 --flat_land 1";;
    T22c) echo "$T18ARGS --human ${HUMAN22:-6.25} --human_fast ${FAST20B:-1} --human_go 1 --flat_land 1 --lr_decay_iters $(( $(iters T22c) * 5 / 4 ))";;
    T21) echo "$T18ARGS --human ${HUMAN20:-2} --human_fast ${FAST21:-2} --flat_land 1 --lr_decay_iters $(( $(iters T21) * 5 / 4 ))";;
    T17) echo "${T14ARGS/--known_future ${KNOWN:-4:0.5,3:0.2,2:0.2,1:0.1}/--known_future ${KNOWN17:-6:0.5,5:0.2,4:0.2,3:0.1}} --arm_lead ${LEAD17:-2:0.7,0:0.3} --card_ref $REF10 --card_auto 1";;
    T17b) echo "${T14ARGS/--known_future ${KNOWN:-4:0.5,3:0.2,2:0.2,1:0.1}/--known_future ${KNOWN17:-6:0.5,5:0.2,4:0.2,3:0.1}} --card_ref $REF10 --card_auto 1";;
    T13) echo "$(extra T11) ${FEET:---foot_lift 0.5 --lift_extra 0.01 --foot_steady 0.4}";;
    T13b) echo "$(extra T11) ${FEETB:---foot_lift 0.25 --lift_extra 0.01 --foot_steady 0.2}";;
    T12) echo "$T12ARGS ${MOTOR12:---dr_kp 0.92,1.08 --dr_kd 0.75,1.25 --real_weak 0.7,1 --real_other 0.85,1 --real_dry 1}";;
    T12b) echo "$T12ARGS ${MOTOR12B:---dr_kp 0.96,1.04 --dr_kd 0.9,1.1 --real_weak 0.77,0.92 --real_other 0.92,1 --real_dry 0.6}";;
    T11) echo "$T11ARGS ${MOTOR:---dr_kp 0.8,1.2 --dr_kd 0.6,1.4 --motor_strength 0.8,1 --motor_dry 0,0.02 --motor_tau 0,8 --act_lag_jit 1 --dr_links 0.85,1.15}";;
    T11b) echo "$T11ARGS ${MOTORB:---dr_kp 0.9,1.1 --dr_kd 0.8,1.2 --motor_strength 0.9,1 --motor_dry 0,0.01 --motor_tau 0,4 --act_lag_jit 0.5 --dr_links 0.92,1.08}";;
    T10) echo "$T9ARGS --leg_clear ${CLEAR:-1.0} --leg_margin 0.05";; T10b) echo "$T9ARGS --leg_clear ${CLEARB:-0.3} --leg_margin 0.05";; T6) echo "--ankle_kernel ${ANKLE:-0.5}";; T7) echo "--ankle_kernel ${ANKLE:-0.5} --known_future ${KNOWN:-4:0.5,3:0.2,2:0.2,1:0.1}";; T9) echo "--ankle_kernel ${ANKLE:-0.5} --known_future ${KNOWN:-4:0.5,3:0.2,2:0.2,1:0.1} --act_lag_env ${LAG:-1,6}";; T8) echo "--ankle_kernel ${ANKLE:-0.5} --known_future ${KNOWN8:-4:0.7,3:0.15,2:0.15} --arm_lead ${LEAD:-0:0.3,2:0.25,3:0.25,4:0.2}";; esac; }

iters() { case $1 in T22c) echo "${ITERS22C:-40000}";; T21) echo "${ITERS21:-60000}";; *) echo "$ITERS";; esac; }                # T21 的动作多三四倍，训练步数加到五倍；学习率按同样的比例走完
finished() { [ -f "$OUT/$1/last.pt" ] && [ "$("$PY" -c "import torch,sys; print(torch.load(sys.argv[1], map_location='cpu', weights_only=False)['iteration'])" "$OUT/$1/last.pt" 2>/dev/null)" = "$(iters "$1")" ]; }
train() {  # 版本 显卡
    local r=$1 g=$2 k=3 l p=$PARTY; l=$(lib "$r"); [ "$r" = T1 ] && k=10; case $r in T17|T17b) k=5;; esac; case $r in T6|T7|T8) p=$X;; T9) p=$X3;; T10|T10b) p=$X4;; T11|T11b) p=$X5;; T12|T12b) p=$X6;; T13|T13b) p=$X7;; T14|T14b) p=$X8;; T15) p=$X9;; T16|T17|T17b) p=$X10;; T18|T18b) p=$X12;; T19|T19b) p=$X13;; T20|T20b|T21) p=$X14;; T22b|T22|T22c) p=$X15;; esac
    [ -n "$(find -L "$l" -maxdepth 1 -name '*.npz' -print -quit 2>/dev/null)" ] || { say "!! $r：动作库 $l 是空的"; return 1; }
    [ -d "$OUT/$r" ] && mv "$OUT/$r" "$OUT/${r}_old_$(date +%m%d_%H%M%S)"
    say "$r 开始训练：显卡 $g，动作库 $l（$(find -L "$l" -maxdepth 1 -name '*.npz' | wc -l) 段），前瞻 $k 帧；进度看 $OUT/$r/stdout.log"
    [ "$r" != T21 ] || export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True                  # 作者训全量 BONES-SEED 时也这样设
    CUDA_VISIBLE_DEVICES=$g PYTHON=$PY UV_NO_SYNC=1 bash "$p/scripts/train.sh" "$OUT/$r" --robot g1mj --motion_dir "$l" --goal_frames $k --iterations "$(iters "$r")" --seed "$SEED" $(extra "$r") ${EXTRA_ARGS:-} > "$OUT/$r.out" 2>&1
    finished "$r" && say "$r 训完" || { say "!! $r 没训完，看 $OUT/$r.out 的末尾"; return 1; }
}
free_gpus() { [ -n "${GPUS:-}" ] && { tr ' ' '\n' <<< "$GPUS"; return; }; nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', *' '$2 < 3000 {print $1}'; }

TODO=(); for r in "${RUNS[@]}"; do lib "$r" > /dev/null || exit 1; finished "$r" && say "$r 已经训完" || TODO+=("$r"); done
if [ ${#TODO[@]} -gt 0 ]; then
    mapfile -t G < <(free_gpus); [ ${#G[@]} -gt 0 ] || die "没有空闲的显卡（每张占用都超过 3 GB）：等空出来再运行"
    say "空闲显卡：${G[*]}；要训：${TODO[*]}"
    ref() {   # $1 代码拷贝  $2 成绩存哪  $3 日志名
        [ -s "$2" ] || { say "先量 T11 在新训练场里的成绩，定评分的目标（几分钟）"; CUDA_VISIBLE_DEVICES=${G[0]} PYTHON=$PY UV_NO_SYNC=1 bash "$1/scripts/train.sh" "$OUT/$3" --robot g1mj --motion_dir "$OUT/lib_t14" --goal_frames 3 --iterations "$ITERS" --seed "$SEED" $T14ARGS --card_only "$2.part" --card_ckpt "$T11PT" ${EXTRA_REF:-${EXTRA_ARGS:-}} > "$OUT/$3.out" 2>&1
            [ -s "$2.part" ] && mv "$2.part" "$2" || die "量 T11 出错，看 $OUT/$3.out 的末尾"; }; say "T11 的成绩：$(tr -d '\n ' < "$2" | cut -c1-420)"; }
    case " ${TODO[*]} " in *" T14 "*|*" T14b "*) ref "$X8" "$REF" card_ref;; esac
    case " ${TODO[*]} " in *" T15 "*) ref "$X9" "$REF9" card_ref_t15;; esac
    case " ${TODO[*]} " in *" T16 "*|*" T17 "*|*" T17b "*) ref "$X10" "$REF10" card_ref_t16;; esac
    for j in "${!G[@]}"; do (for i in "${!TODO[@]}"; do [ $((i % ${#G[@]})) = "$j" ] && train "${TODO[$i]}" "${G[$j]}"; done; true) & done; wait
fi

say "考试（和官方策略一起）"
C=("官方=$PARTY/checkpoints/g1_mlp.pt"); DONE=()
for r in ${EXAM:-T1 T2 T3 T4 T6 T7 T8 T9 T10 T10b T11 T11b T12 T12b T13 T13b T14 T14b T15 T16 T17 T17b T18 T18b T19 T19b T20 T20b T22b T22 T22c T21}; do finished "$r" || continue; DONE+=("$r"); C+=("$r=$OUT/$r/last.pt")
    [ -f "$OUT/upload/$r.pt" ] && [ "$OUT/upload/$r.pt" -nt "$OUT/$r/last.pt" ] || "$PY" - "$OUT/$r/last.pt" "$OUT/upload/$r.pt" <<'P'
import sys, torch
c = torch.load(sys.argv[1], map_location="cpu", weights_only=False)                    # 只留策略：上传用，几十 MB
torch.save({k: c[k] for k in ("pi", "args", "iteration", "human") if k in c}, sys.argv[2])
P
done
[ ${#DONE[@]} -gt 0 ] || die "没有训完的策略"
if [ -n "${EXAM_DEVICE:-}" ]; then DEV=$EXAM_DEVICE; g=""; else DEV=cuda:0; g=$(free_gpus | head -1); [ -n "$g" ] || die "考试要一张空闲的显卡：等空出来再运行，训好的不会重训"; fi
(cd "$PX" && CUDA_VISIBLE_DEVICES=$g PYTHONPATH=src "$PY" "$R/integration/partymimic/exam.py" --out "$OUT/exam.json" --roto "$ROTO" --device "$DEV" ${EXAM_LEVELS:+--levels $EXAM_LEVELS} --ckpt "${C[@]}") 2>&1 | tee "$OUT/exam.txt" || die "考试出错"
[ -n "${MORE:-}" ] || say "全部结束。把 $OUT/exam.txt 的内容贴出来，并上传 $OUT/upload/ 里的文件"
