#!/usr/bin/env bash
# 在下载服务器上：所有来源从头用 roto 重新解一遍（同一个机器人、左右对称的绑定、同一套质检），做成一个统一的动作集，策略和动作转换网络共用。
#   nohup bash tools/retarget_all.sh > ~/retarget_all.log 2>&1 &
# 先用每个来源十来段把整条流程走一遍（几分钟），没问题才开始全量。不用显卡、不联网；原来的数据只读，不改不删；中断后重跑会接着做。
#
# 有真人数据的：BONES-SEED、LAFAN1、100STYLE，直接从真人骨架动作解（只解原版；镜像不解，训练时左右翻转就是，绑定对称后翻转是精确的）
# 只有机器人动作的（没有真人数据）：武术、跪爬、地面、PICO、AMASS、极限、高动态、Xtreme，从没修过的原始动作出发，用同一套约束重解
# 结果：$FULL/clips（全部片段）、$SET（统一动作集：策略和转换网络的名单、总表）、$TAR（传到 A 的包）、$PAIRS（转换网络的新配对）
set -uo pipefail
R=$(cd "$(dirname "$0")/.." && pwd); ROTO=${ROTO:-$HOME/roto_T800pro}; B=${BONES_SEED:-$HOME/bones_seed}; HS=${HS:-$HOME/human_soma_v2}; DS=${DS:-$HOME/mimiclite_g1_roto/datasets}; OLD=${OLD:-$HOME/roto_full_v2}; FW=${FW:-$HOME/roto_full_work}; EXTRA=${EXTRA:-$HOME/party_extra}
W=${W:-$HOME/retarget_v3_work}; FULL=${FULL:-$HOME/roto_full_v3}; SET=${SET:-$HOME/motion_set}; TAR=${TAR:-$HOME/motion_set_v1.tar}; PAIRS=${PAIRS:-$HOME/roto_pairs_v8}; LIMIT=${LIMIT:-0}; PY=$ROTO/.venv/bin/python; BVH=$B/soma_uniform/bvh; RIG=${RIG:-$HOME/.cache/roto/soma_rig.npz}; T=$R/tools; EVERY=${EVERY:-1800}
CORES=$(env -u OMP_NUM_THREADS nproc); GB=$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo); WORKERS=${WORKERS:-$(( CORES * 2 / 3 + 1 ))}; [ "$WORKERS" -le $(( GB * 3 / 4 + 1 )) ] || WORKERS=$(( GB * 3 / 4 + 1 ))      # 一段最多用 0.7 GB 左右
say() { echo "$(date '+%m-%d %H:%M:%S')  $*"; }
die() { say "!! $*"; exit 1; }
aside() { [ ! -e "$1" ] || mv "$1" "$1_old_$(date +%m%d_%H%M%S)"; }                          # 上次没做完的：改名留着，不删
lines() { [ -f "$1" ] && wc -l < "$1" || echo 0; }
watched() {  # 日志 命令...：在后台跑，每半小时报一次进度；返回命令的返回值
    local log=$1 p k=0; shift; nice -n 10 "$@" > "$log" 2>&1 & p=$!
    while kill -0 "$p" 2> /dev/null; do sleep 5; k=$((k + 5)); [ $((k % EVERY)) -ne 0 ] || say "    $(tail -c 2000 "$log" | tr '\r' '\n' | grep -v '^$' | tail -1 | cut -c1-200)"; done; wait "$p"
}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1; unset PYTHONPATH

say "1 检查（$([ "$LIMIT" -gt 0 ] && echo "试走：每个来源最多 $LIMIT 段" || echo 全量)）"
OTHER=$(ps -eo pid=,ppid=,args= | awk -v me=$$ -v up=$PPID '$1!=me && $2!=me && $1!=up && $3 ~ /bash$/ && $4 ~ /retarget_all[.]sh$/ {print $1}' | head -1); [ -z "$OTHER" ] || die "已经有一个在跑（进程号 $OTHER）。看进度：tail -5 ~/retarget_all.log"
[ -x "$PY" ] && (cd "$ROTO" && "$PY" -c "import roto, roto._core, numpy, scipy, mujoco" 2> /dev/null) || die "$ROTO 里的 roto 不能用：在 $ROTO 里运行一次 uv sync，再重跑"
for t in select_stems resolve_stopped summarize_run ground_clips contact_check support_check pose_check train_stems; do [ -f "$ROTO/tools/$t.py" ] || die "$ROTO/tools 里没有 $t.py：roto 仓库版本太旧"; done
no=0; for d in "$BVH" "$HS/lafan1" "$HS/100style" "$RIG" "$OLD/clips" "$DS/ground-motions" "$DS/real-pico" "$DS/extreme-demo" "$DS/extreme-motions" "$DS/high-dynamic-sequences" "$DS/amass-hard"; do [ -e "$d" ] || { echo "   没有 $d"; no=1; }; done
[ $no = 0 ] || { [ "${PARTIAL:-0}" = 1 ] && say "缺的来源跳过（PARTIAL=1）" || { ls -d "$HOME"/*/ 2> /dev/null | tr '\n' ' '; echo; die "缺上面这些。把这几行发给我（或者加 PARTIAL=1，缺的就跳过）"; }; }
for d in "$DS"/*/; do n=$(basename "$d"); case $n in roto_*|ground-motions|real-pico|extreme-demo|extreme-motions|high-dynamic-sequences|amass-hard) ;; lafan|100style) echo "   $n（只有机器人动作的旧版）不用：同一批动作从真人数据解";; *) [ ! -f "$d/manifest.json" ] || echo "   注意：还有一个数据集 $n 没有放进来，把这行发给我";; esac; done
TPY=""; for p in "${TORCH_PY:-}" python3 "$PY" python; do [ -n "$p" ] && "$p" -c "import torch, mujoco, numpy" 2> /dev/null && { TPY=$p; break; }; done; echo "   反推人体点用的 Python：${TPY:-没找到带 torch 的（只有机器人动作的来源会先不给转换网络，其余照做）}"
FREE=$(df -Pk "$HOME" | tail -1 | awk '{print int($4/1048576)}'); echo "roto：$ROTO（$(git -C "$ROTO" rev-parse --short HEAD 2> /dev/null || echo 没有版本号)）；$CORES 核，可用内存 $GB GB，用 $WORKERS 个进程；剩余空间 $FREE GB（要 30 GB 左右）"; [ "$LIMIT" -gt 0 ] || [ "$FREE" -ge "${MIN_GB:-40}" ] || die "空间不够"
if [ "$LIMIT" = 0 ] && [ "${TRIAL:-1}" = 1 ] && [ ! -f "$W/trial.done" ]; then
    X=$HOME/retarget_v3_trial; mkdir -p "$W" "$X"                                                    # 上次试走做过的接着用
    LIMIT=${TRIAL_N:-12} W=$X/work FULL=$X/full SET=$X/set TAR=$X/set.tar PAIRS=$X/pairs PASTE=0 INV_STEPS=300 WORKERS=$WORKERS bash "$0" 2>&1 | tee "$X/trial.log" | grep --line-buffered -E '^[0-9-]+ [0-9:]+  [0-9]|!!|通过' | sed -u 's/^/   试走 | /'; [ "${PIPESTATUS[0]}" = 0 ] || { tail -30 "$X/trial.log" | cut -c1-300; die "试走没有走通，全量没有开始。把上面这些发给我"; }; touch "$W/trial.done"; say "试走通过（细节在 $X/trial.log），开始全量"
fi
L=$W/logs; mkdir -p "$W" "$L" "$W/lists" "$W/reports"; cd "$ROTO" || exit 1

say "2 机器人：橡胶手 + 左右对称的绑定"
G=$W/g1_final; if [ ! -f "$G/.done" ]; then aside "$G"; cp -r "$ROTO/assets/unitree_g1" "$G" && cp "$R"/assets/g1_final/* "$G/" && touch "$G/.done" || die "做机器人出错"; fi
"$PY" - "$G" <<'P' || die "机器人不对"
import collections, sys, roto
c = collections.Counter(str(b) for b in roto.load_robot(sys.argv[1]).slots["body_names"]); assert all(c[b.replace("left", "right")] == n for b, n in c.items() if b.startswith("left")); print("   左右每个部位的对应点一样多")
P

say "3 列出要解的动作"
few() { if [ "$LIMIT" -gt 0 ]; then awk -v n="$LIMIT" '{a[NR]=$0} END {s=NR/n; if (s<1) s=1; for (i=0; i<n && int(i*s)+1<=NR; i++) print a[int(i*s)+1]}'; else cat; fi; }
if [ ! -s "$W/lists/bones_main.txt" ]; then
    D=$W/lists/bones; mkdir -p "$D"; (cd "$BVH" && find . -mindepth 2 -maxdepth 2 -name '*.bvh' ! -name '*_M.bvh' | sed 's#^\./##; s#/#__#; s#\.bvh$##' | sort) > "$D/all.txt"; META=$(ls "$B"/metadata/*.csv 2> /dev/null | sort | tail -1)
    [ -n "$META" ] || die "没有 $B/metadata/*.csv（挑动作要用）"; "$PY" tools/select_stems.py "$D/all.txt" --metadata "$META" --rules assets/t800pro/bones_seed --out-dir "$D" > "$W/reports/bones_select.txt" || die "挑 BONES 出错"
    few < "$D/stems_floor.txt" > "$W/lists/bones_floor.txt"; few < "$D/stems_main.txt" > "$W/lists/bones_main.txt"; echo "   BONES-SEED 原版 $(lines "$D/all.txt") 段：站着的 $(lines "$D/stems_main.txt")，地面的 $(lines "$D/stems_floor.txt")，踩着、坐着、靠着东西不解的 $(lines "$D/stems_excluded.txt")"
fi
for n in lafan1 100style; do [ -s "$W/lists/$n.txt" ] || [ ! -d "$HS/$n" ] || { (cd "$HS/$n" && find . -name '*.bvh' | sed "s#^\./#${n}__#; s#\.bvh\$##" | sort) > "$W/lists/${n}_all.txt"; grep -q / "$W/lists/${n}_all.txt" && die "$HS/$n 里有子目录，和以前的格式不同：把 ls $HS/$n | head 的结果发给我"; few < "$W/lists/${n}_all.txt" > "$W/lists/$n.txt"; echo "   $n：$(lines "$W/lists/$n.txt") 段"; }; done

say "4 只有机器人动作的来源：从原始动作重解"
if [ ! -f "$W/robot.ready" ]; then
    aside "$W/robot_in"; mkdir -p "$W/robot_in"
    for n in kungfu xtreme kneel_crawl; do                                                     # PartyMimic 格式的，先换成同一种格式
        if [ -f "$FW/in/roto_$n/manifest.json" ]; then ln -s "$FW/in/roto_$n" "$W/robot_in/raw_$n"; continue; fi
        s=$EXTRA/$n; [ "$n" = kneel_crawl ] && s=$FW/partymimic/assets/motions/kneel_crawl/g1; [ -d "$s" ] || { say "   没有 $n（$s），跳过"; continue; }
        "$PY" "$T/party_to_any4hdmi.py" "$s" --out "$W/robot_in/raw_$n" | sed 's/^/   /' || die "转换 $n 出错"
    done
    "$PY" "$T/retarget_robot_only.py" --datasets "$DS" --raw "$W/robot_in" --old "$OLD/clips" --bvh "$BVH" --out "$W/robot_in" --limit "$LIMIT" || die "准备机器人动作出错"; touch "$W/robot.ready"
fi
for d in "$W"/robot_in/roto_*/; do
    n=$(basename "$d"); [ -f "$W/robot_$n.done2" ] && continue
    PYTHONPATH=$R watched "$L/robot_$n.log" "$PY" -u -m pico2g1.roto_clean "$d" "$W/robot_solved" --robot "$G" --workers "$WORKERS" --warm-input || die "$n 重解出错，看 $L/robot_$n.log 的末尾"
    (cd "$d/motions" && ls | sed 's/\.npz$//') > "$W/lists/$n.txt"
    PYTHONPATH=$R:tools "$PY" -u "$T/retarget_finish.py" --robot "$G" --solved "$W/robot_solved/$n" --stems "$W/lists/$n.txt" --prefix "$n" --out "$W/clips" --log "$W/reports/$n.jsonl" --old "$OLD/clips" --real-time --workers "$WORKERS" | sed 's/^/   /' || die "$n 收尾出错"; touch "$W/robot_$n.done2"
done

one_set() {  # 名字 BVH根目录 成品前缀 [站着的=1]
    local n=$1 root=$2 pre=$3 stand=${4:-0} S=$W/lists/$1.txt O=$W/solved/$1 D=$W/grounded/$1 P=$W/reports/$1 c=() f=${1%%_*}
    [ -f "$W/$n.done2" ] && { echo "   $n 已经做好"; return 0; }; [ -s "$S" ] || { say "   $n 没有要解的"; return 0; }
    say "5 [$n] roto 解 $(lines "$S") 段"; mkdir -p "$W/solved" "$W/grounded"
    watched "$L/solve_$n.log" "$PY" -u -m roto.cli run --stems "$S" --bvh-root "$root" --out "$O" --workers "$WORKERS" --robot "$G" --soma-rig "$RIG"; tail -1 "$L/solve_$n.log" | cut -c1-200 | sed 's/^/   /'
    [ "$(find "$O" -name '*.npz' | wc -l)" -ge $(( $(lines "$S") * 95 / 100 )) ] || die "$n 解出来的不到 95%，看 $L/solve_$n.log 和 $O/logs"
    watched "$L/more_$n.log" "$PY" -u tools/resolve_stopped.py "$O" --bvh-root "$root" --workers "$WORKERS" --robot "$G" --soma-rig "$RIG" || die "$n 加大迭代次数出错，看 $L/more_$n.log"
    "$PY" tools/summarize_run.py "$O" --robot "$G" --bvh-root "$root" --csv "$O/summary.csv" --workers "$WORKERS" --soma-rig "$RIG" > "${P}_summary.txt" 2>&1 || die "$n 汇总出错，看 ${P}_summary.txt"
    "$PY" tools/train_stems.py "$S" "$O" > "${P}_solved.txt" 2> "${P}_solved.log" || die "$n 列解好的出错"
    "$PY" tools/ground_clips.py "$O" "$D" "${P}_solved.txt" --robot "$G" --workers "$WORKERS" > "${P}_ground.txt" 2>&1 || die "$n 落地处理出错，看 ${P}_ground.txt"
    "$PY" tools/pose_check.py "$D" "${P}_solved.txt" "$G/pose_limits.txt" --csv "${P}_pose.csv" --workers "$WORKERS" > "${P}_pose.txt" 2>&1 || die "$n 姿势检查出错，看 ${P}_pose.txt"; [ -s "${P}_pose.csv" ] && c+=(--pose "${P}_pose.csv")
    if [ "$n" != bones_floor ]; then "$PY" tools/contact_check.py "$D" "${P}_solved.txt" --robot "$G" --csv "${P}_contact.csv" --workers "$WORKERS" > "${P}_contact.txt" 2>&1 || die "$n 悬空检查出错，看 ${P}_contact.txt"; c+=(--contact "${P}_contact.csv" --max-other 1e9); fi
    if [ "$stand" = 1 ]; then "$PY" tools/support_check.py "$D" "${P}_solved.txt" --robot "$G" --csv "${P}_support.csv" --workers "$WORKERS" > "${P}_support.txt" 2>&1 || die "$n 站得住检查出错，看 ${P}_support.txt"; c+=(--support "${P}_support.csv"); fi
    "$PY" tools/train_stems.py "$S" "$O" "${c[@]}" > "$W/lists/${n}_use.txt" 2> "${P}_use.log" || die "$n 挑能用的出错，看 ${P}_use.log"; sed 's/^/   /' "${P}_use.log" | tail -12
    PYTHONPATH=$R:tools "$PY" -u "$T/retarget_finish.py" --robot "$G" --solved "$D" --stems "$W/lists/${n}_use.txt" --prefix "$pre" --out "$W/clips" --final "$W/final/$f" --log "${P}.jsonl" --bvh-root "$root" --old "$OLD/clips" --retry "$W/retry/$n" --workers "$WORKERS" | sed 's/^/   /' || die "$n 收尾出错"
    touch "$W/$n.done2"
}
[ -d "$HS/lafan1" ] && one_set lafan1 "$HS" roto_lafan1; [ -d "$HS/100style" ] && one_set 100style "$HS" roto_100style; one_set bones_floor "$BVH" roto_bones_seed_sym; one_set bones_main "$BVH" roto_bones_seed_sym 1

"$PY" - "$W/reports" <<'P' || die "没过质检的太多，不正常：把上面几行发给我"
import collections, glob, json, os, sys
R = {}
for f in glob.glob(os.path.join(sys.argv[1], "*.jsonl")):
    for x in open(f, encoding="utf-8"):
        try:
            r = json.loads(x); R[r["name"]] = r
        except ValueError:
            pass
bad = [r for r in R.values() if r["why"]]; c = collections.Counter(r["name"].split("__")[0] for r in bad); n = collections.Counter(k.split("__")[0] for k in R)
print(f"   所有来源合计：{len(R)} 段过了 roto，通过质检 {len(R) - len(bad)} 段（{100 * (1 - len(bad) / max(len(R), 1)):.1f}%）" + ("；没过的：" + "，".join(f"{k} {v}/{n[k]}" for k, v in c.most_common()) if bad else "")); sys.exit(0 if len(R) and len(bad) <= 0.15 * len(R) + 2 else 1)
P
if [ -d "$SET" ] && [ "$(cat "$W/set.version" 2> /dev/null)" != 2 ]; then say "   挑选的规则更新过：以前的名单和包改名留着，重新挑"; aside "$SET"; aside "$TAR"; aside "$PAIRS"; fi; echo 2 > "$W/set.version"
say "6 合成一份：$FULL"
if [ ! -f "$FULL/.done" ]; then
    mkdir -p "$FULL/lists"; [ -e "$FULL/clips" ] || ln -s "$W/clips" "$FULL/clips"; (cd "$W/clips" && ls | grep '\.npz$' | grep -v '\.part\.npz$' | sed 's/\.npz$//') > "$FULL/lists/all.txt"
    for x in t4 holdout; do sed 's/\t.*//' "$OLD/lists/$x.txt" | grep -Fxf "$FULL/lists/all.txt" > "$FULL/lists/$x.txt"; done; touch "$FULL/.done"
fi
echo "   共 $(lines "$FULL/lists/all.txt") 段（以前 $(lines "$OLD/lists/all.txt") 段，里面一半左右是镜像）"

say "7 拼接的片段、挑选、总表"
FULL=$FULL SET=$SET W=$W/set_work PAIRS=$HOME/roto_pairs_v7 ROTO=$ROTO WORKERS=$WORKERS TAR=$TAR ROBOT_OVERLAY=$R/assets/g1_final PASTE=${PASTE:-1} WHOLE=1 bash "$T/build_motion_set.sh" 2>&1 | grep -v "^$" | sed 's/^/   /'; [ "${PIPESTATUS[0]}" = 0 ] || die "做统一动作集出错（上面几行）"

say "8 动作转换网络的新配对（真人动作 ↔ 新解的结果）"
pair() {  # 来源 BVH目录 输出名
    [ -d "$W/final/$1" ] || return 0; [ -f "$W/pairs_$1.done" ] && return 0
    watched "$L/pairs_$1.log" "$PY" -u "$T/make_roto_pairs.py" --bvh-root "$2" --roto-root "$W/final/$1" --out "$W/pairs/$3" --rig "$RIG" --mjcf "$G/g1_retarget.xml" --robot-dir "$G" --workers "$WORKERS" ${4:+--group "$4"} || die "$1 配对出错，看 $L/pairs_$1.log"; tail -1 "$L/pairs_$1.log" | sed 's/^/   /'; touch "$W/pairs_$1.done"
}
pair lafan1 "$HS/lafan1" roto_lafan1 roto_lafan1; pair 100style "$HS/100style" roto_100style roto_100style; pair bones "$BVH" bones
if [ ! -d "$PAIRS" ] || { [ -n "$TPY" ] && [ ! -d "$PAIRS/small" ]; }; then
    aside "$PAIRS"
    [ -d "$PAIRS.part" ] && aside "$PAIRS.part"
    "$PY" - "$SET/lists/retarget.txt" "$W/pairs" "$PAIRS.part" "$W/reports" "$T" <<'P' || die "整理配对出错"
import glob, json, os, sys
L, src, out, rep = sys.argv[1:5]; want = {}; cut = {}; sys.path.insert(0, sys.argv[5]); from retarget_finish import crop_pair, made
for f in glob.glob(os.path.join(rep, "*.jsonl")):
    for x in open(f, encoding="utf-8"):
        r = json.loads(x)
        cut.update({n.partition("__")[2]: (r["name"].partition("__")[2], i / 50, (j - 1) / 50) for n, (i, j) in zip(made(r), r.get("cut") or [])})
for k in (x.strip() for x in open(L, encoding="utf-8")):
    a, _, b = k.partition("__"); want.setdefault({"roto_bones_seed_sym": "bones"}.get(a, a), set()).add(b)
for d in sorted(os.listdir(src)):
    os.makedirs(os.path.join(out, d)); n = 0; h = {f[:-4] for f in os.listdir(os.path.join(src, d)) if f.endswith(".npz")}
    for k in sorted(want.get(d, set())):
        b, *t = cut.get(k, (k,))
        if b in h:
            f = os.path.join(out, d, k + ".npz"); crop_pair(os.path.join(src, d, b + ".npz"), f, *t) if t else os.symlink(os.path.join(src, d, k + ".npz"), f); n += 1
    print(f"   {d}：{n} 段（做了 {len(h)}，考题和坏的不放进来）")
P
    if [ -n "$TPY" ]; then                                                                     # 没有真人数据的来源：用新的 BONES 配对学一个“机器人姿态 → 人体点”的小网络，再给它们补上人体点（在 CPU 上，不占显卡）
        I=$W/inverse; [ -d "$I" ] && aside "$I"; mkdir -p "$I/sets"; N=$((WORKERS < 16 ? WORKERS : 16)); inv() { local log=$1; shift; (cd "$R" && CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=$N OPENBLAS_NUM_THREADS=$N watched "$log" "$TPY" -u -m pico2g1.inverse "$@"); }
        X=$("$PY" "$T/pairs_for_robot_only.py" --list "$SET/lists/retarget.txt" --clips "$FULL/clips" --out "$I/sets") || die "整理只有机器人动作的来源出错"
        inv "$L/inverse_train.log" train --pairs "$PAIRS.part/bones" --mjcf "$G/g1_retarget.xml" --out "$I/inverse.pt" --device cpu --max-check-mm 35 --steps "${INV_STEPS:-20000}" || die "反推网络出错，看 $L/inverse_train.log"; grep "反推精度" "$L/inverse_train.log" | cut -c1-300 | sed 's/^/   /'
        c=(); for n in $X; do c+=(--dataset "$I/sets/$n"); done; [ ${#c[@]} = 0 ] || inv "$L/inverse_apply.log" apply --model "$I/inverse.pt" --out "$PAIRS.part/small" --device cpu "${c[@]}" || die "反推人体点出错，看 $L/inverse_apply.log"; [ ${#c[@]} = 0 ] || grep "段，" "$L/inverse_apply.log" | sed 's/^/   /'
    fi
    mv "$PAIRS.part" "$PAIRS"; fi
[ -d "$PAIRS/small" ] || say "!! 转换网络的配对里还缺只有机器人动作的来源（没有找到带 torch 的 Python）。用 TORCH_PY=带torch的python 再运行一次就会补上，别的不会重做"
[ "$LIMIT" = 0 ] || { say "9 试走走完了"; exit 0; }
S=$(sha256sum "$TAR" | cut -c1-64); say "全部结束。要传到 A 的包：$TAR（$(du -h "$TAR" | cut -f1)）"; echo "校验值：$S"
