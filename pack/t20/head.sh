#!/usr/bin/env bash
# 在 A 上断网排队训练 T20（T19 的内容 + 打分改对：少动不再占便宜，抖占 2 份）和 T20b（抖占 1 份），训完自动考试，和 T11、T16、T18 比，最后打印“过没过”的表。75 ms 缓冲。
# 前面的版本还在跑时自动排在后面。用法：bash policy_t20.sh
set -u
R=${R:-$HOME/teleop-lead}; PARTY=${PARTY:-$HOME/partymimic}; ROTO=${ROTO:-$HOME/roto_full_v2}; OUT=${OUT:-$HOME/policy_runs}; PY=${PY:-$PARTY/.venv/bin/python}; REP=${REP:-16}; LOG=${LOG:-$HOME/policy_t20.log}; RUNS=${RUNS:-T20 T20b}
[ -d "$R/integration/partymimic/exam_real" ] && [ -f "$ROTO/.done" ] && [ -x "$PY" ] || { echo "!! 这台不是 A，或 policy_start.sh 还没运行过"; exit 1; }
[ -s "$OUT/upload/T11.pt" ] && [ -s "$OUT/upload/T16.pt" ] && [ -d "$OUT/lib_t10" ] || { echo "!! 没有 $OUT/upload/T11.pt、T16.pt：T11、T16 没在这台训完"; exit 1; }
if [ "${1:-}" != queue ]; then
    pgrep -f "policy_t20[.]sh queue" > /dev/null && { echo "已经在跑，不用再运行。看进度：cat ~/policy_t20.log"; exit 0; }
    S=$(readlink -f "$0"); nohup bash "$S" queue > "$LOG" 2>&1 < /dev/null &
    sleep 20; cat "$LOG"; echo "（后台继续跑，可以关掉这个窗口。看进度：cat ~/policy_t20.log）"; exit 0
fi
say() { echo "$(date '+%m-%d %H:%M:%S')  $*"; }
say "开始"
W="^bash tools/train_policy[.]sh|policy_next[.]sh queue|policy_t([89]|1[0-9])[.]sh queue"; pgrep -f "$W" > /dev/null && say "前一版还在训或在考：排在它后面，自动开始"
while pgrep -f "$W" > /dev/null; do sleep 30; done
[ -f "$OUT/exam.txt" ] && [ ! -f "$OUT/exam_before_T20.txt" ] && cp "$OUT/exam.txt" "$OUT/exam_before_T20.txt"
T=$(mktemp) || exit 1
base64 -d > "$T" <<'PS_FILE_END'
