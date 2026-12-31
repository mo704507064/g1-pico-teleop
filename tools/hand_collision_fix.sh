#!/usr/bin/env bash
# 把 $OLDFULL 里手穿进身体或陷地超过 5 mm 的片段按橡胶手重解，得到新的完整动作集 $NEWFULL。旧的那份不动；没改的片段是硬链接，不多占空间。
#   nohup bash tools/hand_collision_fix.sh > ~/hand_fix.log 2>&1 &
# 需要先跑完 tools/check_roto_full.sh（用它的 ~/roto_check.csv）。中断后重跑会接着做；不删除任何文件。
set -uo pipefail
R=$(cd "$(dirname "$0")/.." && pwd); cd "$R"
PY=${PY:-python3}; WORKERS=${WORKERS:-48}; ROTO=${ROTO:-$HOME/roto_T800pro}; RB=${RB:-$HOME/roto_rubber/g1_rubber}; ARM=${ARM:-$HOME/mimiclite_g1_roto/datasets_arm}; FW=${FW:-$HOME/roto_full_work}
PM=${PM:-$FW/partymimic}; OLDFULL=${OLDFULL:-$HOME/roto_full}; NEWFULL=${NEWFULL:-$HOME/roto_full_v2}; WORK=${WORK:-$HOME/roto_full_v2_work}; CSV=${CSV:-$HOME/roto_check.csv}
say() { echo "$(date '+%m-%d %H:%M:%S')  $*"; }
die() { say "!! $*"; exit 1; }
OTHER=$(ps -eo pid=,ppid=,args= | awk -v me=$$ -v up=$PPID '$1!=me && $2!=me && $1!=up && $3 ~ /bash$/ && $4 ~ /hand_collision_fix[.]sh$/ {print $1}' | head -1); [ -z "$OTHER" ] || die "已经有一个在跑（进程号 $OTHER）"

say "1 检查，列清单"
[ -f "$OLDFULL/.done" ] || die "$OLDFULL 没做完"; [ -f "$CSV" ] || die "没有 $CSV：先跑完 tools/check_roto_full.sh"; [ -f "$RB/.done" ] || die "没有橡胶手机器人 $RB"
D=(); for d in "$FW"/clips_roto_*.done; do n=$(basename "$d" .done); n=${n#clips_}; [ -d "$FW/merged/$n" ] && D+=("$FW/merged/$n") || D+=("$ARM/$n"); done
[ ${#D[@]} -gt 0 ] || die "$FW 里没有记录"
mkdir -p "$WORK/solved" "$WORK/fixed"
[ -f "$WORK/lists.done" ] || { $PY tools/hand_collision_fix.py list "${D[@]}" --csv "$CSV" --out "$WORK/lists" || die "列清单出错"; touch "$WORK/lists.done"; }

say "2 按橡胶手重解"
for d in "${D[@]}"; do
    n=$(basename "$d"); [ -s "$WORK/lists/$n.txt" ] || continue
    if [ ! -f "$WORK/$n.solved" ]; then
        say "  [$n] $(wc -l < "$WORK/lists/$n.txt") 段，进度看 $WORK/${n}_solve.log"
        (cd "$ROTO" && PYTHONPATH=$R ${RPY:-uv run python} -u -m pico2g1.roto_clean "$d" "$WORK/solved" --robot "$RB" --workers "$WORKERS" --only-list "$WORK/lists/$n.txt" --warm-input) > "$WORK/${n}_solve.log" 2>&1 || die "[$n] 重解出错，看 $WORK/${n}_solve.log 的末尾"
        touch "$WORK/$n.solved"
    fi
    if [ ! -f "$WORK/$n.picked" ]; then $PY tools/hand_collision_fix.py pick "$d" "$WORK/solved" "$WORK/lists/$n.txt" --out "$WORK/fixed" || die "[$n] 验收出错"; touch "$WORK/$n.picked"; fi
done

say "3 组成新的动作集"
if [ ! -f "$WORK/clips.done" ]; then
    F=(); for d in "$WORK"/fixed/*/; do [ -n "$(find "$d" -name '*.npz' -print -quit)" ] && F+=("${d%/}"); done; [ ${#F[@]} -gt 0 ] || die "没有合格的片段"
    [ -e "$WORK/part" ] && die "$WORK/part 是上次没转完的：把它改名后重跑"; [ -e "$NEWFULL" ] && die "$NEWFULL 已经存在：把它改名后重跑"
    $PY -u tools/to_partymimic.py --out "$WORK/part" --workers "$WORKERS" "${F[@]}" || die "转换出错"
    (cd "$WORK/part" && find . -name "*.npz" | sed 's#.*/##; s#\.npz$##' | sort) > "$WORK/changed.txt"
    [ "$(comm -23 "$WORK/changed.txt" <(ls "$OLDFULL/clips" | sed 's/\.npz$//' | sort) | wc -l)" = 0 ] || die "有片段名和 $OLDFULL 对不上"
    mkdir -p "$NEWFULL" && cp -al "$OLDFULL/clips" "$NEWFULL/clips" || die "做硬链接出错"
    find "$WORK/part" -name "*.npz" -print0 | xargs -0 -r mv -f -t "$NEWFULL/clips" || die "搬动出错"                          # mv 换的是目录项，旧动作集的文件不受影响
    touch "$WORK/clips.done"
fi
[ "$(ls "$NEWFULL/clips" | wc -l)" = "$(ls "$OLDFULL/clips" | wc -l)" ] || die "新旧段数不同"
echo "换掉 $(wc -l < "$WORK/changed.txt") 段，其余和旧的一样"

say "4 体检、分清单"
$PY -u tools/roto_dataset_finish.py --out "$NEWFULL" --bones-list "$PM/manifests/bones_seed_div10k.txt" --holdout integration/partymimic/holdout.txt --unsolved "$FW/unsolved.txt" --workers "$WORKERS" --commit "$(git log -1 --format=%h)" || die "收尾出错"
for T in t3 t4; do mkdir -p "$NEWFULL/lib_$T"; (cd "$NEWFULL/lib_$T" && sed 's#^#../clips/#; s#$#.npz#' "$NEWFULL/lists/$T.txt" | tr '\n' '\0' | xargs -0 -r ln -sf -t .) || die "做 lib_$T 出错"
    [ "$(ls "$NEWFULL/lib_$T" | wc -l)" = "$(wc -l < "$NEWFULL/lists/$T.txt")" ] || die "lib_$T 的段数和清单不同：把它改名后重跑"; done

say "5 用 roto 的质检函数再查改过的片段"
F=(); for d in "$WORK"/fixed/*/; do F+=("${d%/}"); done
(cd "$ROTO" && ${RPY:-uv run python} -u "$R/tools/check_roto_full.py" --full "$NEWFULL" --src "${F[@]}" --only "$WORK/changed.txt" --robot "$RB" --workers "$WORKERS" --out "$WORK/check.csv") || die "核对出错"
cat "$WORK"/fixed/*_rejected.txt > "$WORK/rejected.txt"; echo "没修成、保持原样的 $(wc -l < "$WORK/rejected.txt") 段："; head -20 "$WORK/rejected.txt"
touch "$NEWFULL/.done"; say "全部结束：$NEWFULL"
