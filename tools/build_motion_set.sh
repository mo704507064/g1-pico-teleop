#!/usr/bin/env bash
# 在下载服务器上做“统一动作集”：所有来源同一份 roto 结果、同一套规则挑选，策略和动作转换网络（v7 的后续）共用一张总表。由 build_motion_set 包调用，也可以单独跑：
#   nohup bash tools/build_motion_set.sh > ~/motion_set.log 2>&1 &
# 用到（只读）：~/roto_full_v2（全部来源过完 roto 的动作）、~/roto_T800pro（roto）；有 ~/roto_pairs_v7 就顺便对一下。不用显卡、不联网，原文件不改不删。中断后重跑会接着做。
# 做完：~/motion_set/{policy,lists,table.csv,README.md}，和要传到 A 的小包 ~/motion_set_v1.tar（名单、总表、新做的拼接片段；其余动作 A 上本来就有）。
set -uo pipefail
R=$(cd "$(dirname "$0")/.." && pwd); ROTO=${ROTO:-$HOME/roto_T800pro}; FULL=${FULL:-}; SET=${SET:-$HOME/motion_set}; W=${W:-$HOME/motion_set_work}; PAIRS=${PAIRS:-$HOME/roto_pairs_v7}; WORKERS=${WORKERS:-$(( $(nproc) * 2 / 3 + 1 ))}; TAR=${TAR:-$HOME/motion_set_v1.tar}
say() { echo "$(date '+%m-%d %H:%M:%S')  $*"; }
die() { say "!! $*"; exit 1; }
aside() { [ ! -e "$1" ] || mv "$1" "$1_old_$(date +%m%d_%H%M%S)"; }                          # 上次没做完的：改名留着，不删
say "1 检查这台机器上的数据"
for d in "$FULL" "$HOME/roto_full_v2" "$HOME/roto_full"; do [ -n "$d" ] && [ -f "$d/lists/all.txt" ] && [ -f "$d/lists/t4.txt" ] && [ -d "$d/clips" ] && { FULL=$d; break; }; done
[ -n "$FULL" ] && [ -d "$FULL/clips" ] || { ls -d "$HOME"/roto* "$HOME"/mimiclite* 2> /dev/null; die "没有找到 roto_full_v2（全部过完 roto 的动作）。把上面列出的目录发给我"; }
PY=$ROTO/.venv/bin/python; [ -x "$PY" ] && (cd "$ROTO" && "$PY" -c "import roto, roto._core, numpy, scipy, mujoco" 2> /dev/null) || die "$ROTO 里的 roto 不能用（没有 .venv 或缺包）：在 $ROTO 里运行一次 uv sync，再重跑"
echo "动作：$FULL（清单 $(wc -l < "$FULL/lists/all.txt") 段）；roto：$ROTO；$WORKERS 个进程；剩余空间 $(df -Pk "$HOME" | tail -1 | awk '{print int($4/1048576)}') GB（要 3 GB 左右）"
mkdir -p "$W"; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1; P=$R/integration/partymimic; cd "$W" || exit 1
if [ "${PASTE:-1}" = 0 ]; then say "2 试走：不做拼接的片段"; mkdir -p "$W/lib_all"; while IFS= read -r n; do ln -sf "$FULL/clips/$n.npz" "$W/lib_all/"; done < "$FULL/lists/t4.txt"; fi
[ "${PASTE:-1}" = 0 ] || say "2 做拼接的片段：举手走、换手臂、一字步、交叉步、断流（腿和手臂都取自过完 roto 的动作）"
if [ ! -d "$W/lib_t4" ] && [ "${PASTE:-1}" = 1 ]; then aside "$W/lib_t4.part"; mkdir -p "$W/lib_t4.part"; sed "s#\t.*##; s#^#$FULL/clips/#; s#\$#.npz#" "$FULL/lists/t4.txt" | tr '\n' '\0' | xargs -0 -r ln -sf -t "$W/lib_t4.part" && mv "$W/lib_t4.part" "$W/lib_t4" || die "做 lib_t4 出错"; fi
[ "${PASTE:-1}" = 0 ] || [ -d "$W/lib_arms" ] || { aside "$W/lib_arms.part"; nice -n 10 "$PY" "$P/arms_mix.py" --lib "$W/lib_t4" --out "$W/lib_arms" ${ARMS_ARGS:-}; } || die "换手臂出错"
[ "${PASTE:-1}" = 0 ] || [ -d "$W/lib_cross" ] || { aside "$W/lib_cross.part"; nice -n 10 "$PY" "$P/cross_mix.py" --lib "$W/lib_arms" --out "$W/lib_cross" --near 0 --run 0 --jobs "$WORKERS" ${CROSS_ARGS:-}; } || die "一字步、交叉步出错"
[ -d "$W/lib_all" ] || { aside "$W/lib_all.part"; nice -n 10 "$PY" "$P/stall_mix.py" --lib "$W/lib_cross" --out "$W/lib_all" --robot "$R/robot/g1.json" ${STALL_ARGS:-}; } || die "断流出错"
say "3 拼接的片段再过一遍 roto"
if [ "${PASTE:-1}" = 1 ]; then PY=$PY ROTO_REPO=$ROTO WORKERS=$WORKERS bash "$R/tools/roto_mix.sh" "$W/lib_all" "$W/fixed" || die "过 roto 出错"; else mkdir -p "$W/fixed"; fi
say "4 所有来源放在一起，同一套规则挑选"
if [ -d "$SET" ]; then echo "$SET 已经做好（要重做先把它改名）"; else
    aside "$SET.part"; nice -n 10 "$PY" -u "$P/motion_set.py" --roto "$FULL" --base "$W/lib_all" --fixed "$W/fixed" --pairs "$PAIRS" --workers "$WORKERS" --out "$SET" || die "挑选出错"; fi
say "5 打包要传到 A 的部分"
if [ ! -f "$TAR" ]; then
    if [ "${WHOLE:-0}" = 1 ]; then grep . "$SET/lists/policy.txt" > "$W/pack.txt"; else grep -vE '^roto_' "$SET/lists/policy.txt" > "$W/pack.txt"; fi       # WHOLE=1：全部动作都是新解的，都要传
    { (cd "$SET" && find lists -type f); echo table.csv; echo README.md; sed 's#^#policy/#; s#$#.npz#' "$W/pack.txt"; } > "$W/pack_files.txt"
    tar --owner=0 --group=0 --mode=u+rw,go+r -h --hard-dereference --verbatim-files-from --transform 's#^policy/#extra/#' --transform 's#^#motion_set/#' -cf "$TAR.part" -C "$SET" -T "$W/pack_files.txt" && mv "$TAR.part" "$TAR" || die "打包出错"; fi
[ "${WHOLE:-0}" = 0 ] || exit 0                                              # 由 retarget_all.sh 调用：后面还有一步，它自己报结果
S=$(sha256sum "$TAR" | cut -c1-64); say "全部结束。要传到 A 的包：$TAR（$(du -h "$TAR" | cut -f1)）"; echo "校验值：$S"
