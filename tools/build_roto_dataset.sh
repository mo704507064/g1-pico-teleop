#!/usr/bin/env bash
# 把所有动作做成一份完整、自包含、全部经过 roto 的 G1 动作集 $FULL（PartyMimic 格式，50 Hz），带训练清单。
#   nohup bash tools/build_roto_dataset.sh > ~/roto_full.log 2>&1 &
# 需要：tools/arm_label_fix.sh 已经做完（$ARM 里九个 roto_* 数据集）。
# 步骤：1 检查  2 补修上次“对不上”的 BONES 手臂  3 跪爬、武术、极限动作过 roto  4 合并、转 50 Hz  5 体检、分清单、写说明
# 武术和极限动作会自动下载（tools/fetch_extra_motions.sh）；下不来就跳过并写明，以后重跑会补进去，已经做好的不用重来。FETCH=0 不下载。
# 原数据只读，不删除任何文件；中断后重跑会接着做。
set -uo pipefail
R=$(cd "$(dirname "$0")/.." && pwd); cd "$R"
PY=${PY:-python3}; WORKERS=${WORKERS:-48}; ROTO=${ROTO:-$HOME/roto_T800pro}; M=${M:-$ROTO/assets/unitree_g1/g1_retarget.xml}; RB=${RB:-$HOME/roto_rubber/g1_rubber}
ARM=${ARM:-$HOME/mimiclite_g1_roto/datasets_arm}; ARMW=${ARMW:-$HOME/roto_arm}; V3=${V3:-$HOME/roto_pairs_v3}; EXTRA=${EXTRA:-$HOME/party_extra}; WORK=${WORK:-$HOME/roto_full_work}; FULL=${FULL:-$HOME/roto_full}; PM=${PM:-$HOME/roto_full_work/partymimic}; COMMIT=b883605
B=roto_bones_seed_sym; ALL=(roto_lafan1 roto_100style roto_ground_motions roto_real_pico roto_extreme_demo roto_extreme_motions roto_high_dynamic_sequences roto_amass_hard $B)
say() { echo "$(date '+%m-%d %H:%M:%S')  $*"; }
die() { say "!! $*"; exit 1; }
clean() { (cd "$ROTO" && PYTHONPATH=$R ${RPY:-uv run python} -u -m pico2g1.roto_clean "$@"); }
OTHER=$(ps -eo pid=,ppid=,args= | awk -v me=$$ -v up=$PPID '$1!=me && $2!=me && $1!=up && $3 ~ /bash$/ && $4 ~ /build_roto_dataset[.]sh$/ {print $1}' | head -1); [ -z "$OTHER" ] || die "已经有一个在跑（进程号 $OTHER）"

say "1 检查"
[ -f "$M" ] || die "没有 $M"; [ -f "$RB/.done" ] || die "没有橡胶手机器人 $RB"; [ -f "$ARMW/map.npz" ] || die "没有 $ARMW/map.npz：先跑完 tools/arm_label_fix.sh"
for N in "${ALL[@]}"; do [ -f "$ARM/$N/manifest.json" ] && [ -f "$ARMW/$N.done" ] || die "$ARM/$N 没有做完：先跑完 tools/arm_label_fix.sh"; done
mkdir -p "$WORK/in" "$WORK/solved" "$WORK/merged" "$FULL"
FREE=$(df -Pk "$FULL" | tail -1 | awk '{print int($4/1048576)}'); echo "剩余空间 $FREE GB（大约要 15 GB）"; [ "$FREE" -ge "${MIN_GB:-20}" ] || die "空间不够"
if [ ! -f "$PM/manifests/bones_seed_div10k.txt" ]; then
    git clone -q https://github.com/Roboparty/PartyMimic.git "$PM" && git -C "$PM" checkout -q $COMMIT || die "取 PartyMimic 仓库失败（网络）：重跑会再试；如果留下了 $PM，先把它改名"
fi

say "2 补修 BONES 里上次对不上的手臂"
if [ -f "$WORK/bones.done" ]; then echo "已经做好"; else
    grep -P "\t对不上" "$ARMW/in/${B}_notfixed.txt" > "$WORK/bones_left.txt" || true; echo "上次对不上的 $(wc -l < "$WORK/bones_left.txt") 段"
    if [ -s "$WORK/bones_left.txt" ]; then
        if [ ! -f "$WORK/bones.fixed" ]; then
            [ -e "$WORK/in/$B" ] && die "$WORK/in/$B 是上次没做完的：把它改名后重跑"
            $PY -u tools/arm_label_fix.py fix --dataset "$ARM/$B" --pairs "$V3/bones" --map "$ARMW/map.npz" --mjcf "$M" --out "$WORK/in/$B" --only-list "$WORK/bones_left.txt" --arms-may-differ --workers "$WORKERS" || die "修手臂出错"
            touch "$WORK/bones.fixed"
        fi
        if [ -s "$WORK/in/${B}_list.txt" ]; then
            clean "$WORK/in/$B" "$WORK/solved" --robot "$RB" --workers "$WORKERS" --only-list "$WORK/in/${B}_list.txt" --warm-input > "$WORK/${B}_solve.log" 2>&1 || die "重解出错，看 $WORK/${B}_solve.log 的末尾"
        fi
        [ -e "$WORK/merged/$B" ] && die "$WORK/merged/$B 是上次没写完的：把它改名后重跑"
        $PY -u tools/arm_label_fix.py merge --dataset "$ARM/$B" --solved "$WORK/solved" --list "$WORK/in/${B}_list.txt" --dest "$WORK/merged/$B" --mjcf "$M" || die "合并出错"
    fi
    touch "$WORK/bones.done"
fi

say "3 还没过 roto 的动作"
extra() {  # 名字 目录 [不要的片段名里含的字...]
    local n=roto_$1 d=$2; shift 2
    [ -f "$WORK/$n.done" ] && { echo "$n 已经做好"; return; }
    [ -n "$(ls "$d" 2>/dev/null | grep '\.npz$' | head -1)" ] || { echo "没有 $d，跳过 $n"; return; }
    if [ ! -f "$WORK/in/$n/manifest.json" ]; then
        [ -e "$WORK/in/$n" ] && die "$WORK/in/$n 是上次没写完的：把它改名后重跑"
        $PY tools/party_to_any4hdmi.py "$d" --out "$WORK/in/$n" ${1:+--skip "$@"} || die "转换 $d 出错"
    fi
    say "  [$n] 过 roto，进度看 $WORK/${n}_solve.log"
    clean "$WORK/in/$n" "$WORK/solved" --robot "$RB" --workers "$WORKERS" > "$WORK/${n}_solve.log" 2>&1 || die "$n 重解出错，看 $WORK/${n}_solve.log 的末尾"; tail -1 "$WORK/${n}_solve.log"
    (cd "$WORK/in/$n/motions" && ls | sed 's/\.npz$//') > "$WORK/in/${n}_all.txt"
    [ -e "$WORK/merged/$n" ] && die "$WORK/merged/$n 是上次没写完的：把它改名后重跑"
    $PY - "$WORK/in/$n" "$WORK/solved" "$WORK/in/${n}_all.txt" "$WORK/merged/$n" <<'PY' || die "$n 写数据集出错"
import sys
sys.path.insert(0, "tools"); import rubber_hand_fix as RB
RB.merge(*sys.argv[1:5], reasons=("stationary", "trust_region_collapsed", "max_iter"))
PY
    touch "$WORK/$n.done"
}
extra kneel_crawl "$PM/assets/motions/kneel_crawl/g1" 爬行__03_SK00_043 爬行__04_SK00_044_p0 爬行_03_SK00_043 爬行_04_SK00_044_p0
[ "${FETCH:-1}" = 1 ] && { EXTRA=$EXTRA PM=$PM WORKERS=$WORKERS PY=$PY bash tools/fetch_extra_motions.sh > "$WORK/fetch.log" 2>&1; grep -v "^  \|%|\|Fetching" "$WORK/fetch.log" | tail -12; }
extra kungfu "$EXTRA/kungfu"; extra xtreme "$EXTRA/xtreme"

say "4 合并、转 50 Hz"
D=(); for N in "${ALL[@]}"; do [ -d "$WORK/merged/$N" ] && D+=("$WORK/merged/$N") || D+=("$ARM/$N"); done
for N in roto_kneel_crawl roto_kungfu roto_xtreme; do [ -f "$WORK/$N.done" ] && D+=("$WORK/merged/$N"); done
mkdir -p "$FULL/clips" "$WORK/part"; NEWD=0                                               # 一个数据集一个数据集地加，加过的跳过
if [ -f "$WORK/clips.done" ]; then for d in "${D[@]}"; do n=$(basename "$d"); [ -n "$(find "$FULL/clips" -maxdepth 1 -name "${n}__*" -print -quit)" ] && touch "$WORK/clips_$n.done"; done; mv "$WORK/clips.done" "$WORK/clips_v1.done"; fi
for d in "${D[@]}"; do
    n=$(basename "$d"); [ -f "$WORK/clips_$n.done" ] && continue
    [ -f "$FULL/.done" ] && mv "$FULL/.done" "$FULL/.done_before_$n"                      # 有新动作：清单要重做
    if [ ! -f "$WORK/part/$n.ok" ]; then
        [ -e "$WORK/part/$n" ] && die "$WORK/part/$n 是上次没转完的：把它改名后重跑"
        $PY -u tools/to_partymimic.py --out "$WORK/part/$n" --workers "$WORKERS" "$d" | grep -v "^合计" || die "转换 $n 出错"; touch "$WORK/part/$n.ok"
    fi
    find "$WORK/part/$n" -name "*.npz" -print0 | xargs -0 -r mv -t "$FULL/clips" || die "搬动 $n 出错"; touch "$WORK/clips_$n.done"; NEWD=1
done
: > "$WORK/unsolved.txt"; for d in "${D[@]}"; do case $(basename "$d") in roto_kneel_crawl|roto_kungfu|roto_xtreme) sed "s#/#__#g; s#^#$(basename "$d")__#" "$d/rubber_hand_unfixed.txt" >> "$WORK/unsolved.txt";; esac; done
[ "$NEWD" = 0 ] && [ -f "$FULL/.done" ] && { say "没有新的动作要加，已经做好：$FULL"; exit 0; }

say "5 体检、分清单、写说明"
$PY -u tools/roto_dataset_finish.py --out "$FULL" --bones-list "$PM/manifests/bones_seed_div10k.txt" --holdout integration/partymimic/holdout.txt --unsolved "$WORK/unsolved.txt" --workers "$WORKERS" --commit "$(git log -1 --format=%h)" || die "收尾出错"
for T in t3 t4; do mkdir -p "$FULL/lib_$T"; (cd "$FULL/lib_$T" && sed 's#^#../clips/#; s#$#.npz#' "$FULL/lists/$T.txt" | tr '\n' '\0' | xargs -0 -r ln -sf -t .) || die "做 lib_$T 出错"
    [ "$(ls "$FULL/lib_$T" | wc -l)" = "$(wc -l < "$FULL/lists/$T.txt")" ] || die "lib_$T 的段数和清单不同：把 $FULL/lib_$T 改名后重跑"; echo "lib_$T：$(ls "$FULL/lib_$T" | wc -l) 段"; done
touch "$FULL/.done"; du -sh "$FULL" | cut -f1 | sed 's/^/大小：/'
say "全部结束：$FULL（说明在 README.md）"
