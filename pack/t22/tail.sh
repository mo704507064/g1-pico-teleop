PS_FILE_END
[ "$(sha256sum < "$T" | cut -c1-64)" = @SHA@ ] || { echo "!! 文件没传完整，重新下载一次"; exit 1; }
tar xzf "$T" -C "$R" || { echo "!! 解包出错"; exit 1; }
cd "$R" || exit 1
free() { [ -n "${GPUS:-}" ] || nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 < 3000 {f=1} END {exit !f}'; }
free || say "显卡有人在用（占用超过 3 GB）：等空出来自动开始，不动别人的程序"
n=0; until free; do sleep 60; n=$((n + 1)); [ $n -lt 1440 ] || { say "!! 等了 24 小时显卡都没空出来，先停了；空了再运行一次"; exit 1; }; done
export PARTY ROTO OUT; X=$OUT/partymimic_x2; g=${GPUS:-0}; DEV=${EXAM_DEVICE:-cuda:0}; CLIPS=$OUT/exam_run
fail() { say "!! $1没考成：把 ~/policy_t22.log 发给我"; exit 1; }
stress() { (cd "$X" && CUDA_VISIBLE_DEVICES=${g%% *} PYTHONPATH=src "$PY" "$R/integration/partymimic/stress.py" --repeats "$2" --device "$DEV" --out "$OUT/$3.json" --set "$1" $([ "$1" = run ] && echo --clips "$CLIPS") --ckpt "${@:4}") 2>&1 | tee "$OUT/$3.txt"; [ "${PIPESTATUS[0]}" = 0 ]; }
have() { B=(); for r in "$@"; do [ -s "$OUT/upload/$r.pt" ] && B+=("$r=$OUT/upload/$r.pt"); done; }
say "第一步：真走真跑的考试（动作取自 BONES-SEED，这些策略都没练过），先考已经训好的"
"$PY" "$R/integration/partymimic/run_exam_clips.py" --roto "$ROTO" --out "$CLIPS" || fail "挑动作这一步出错，"
if [ -s "$OUT/stress_run_old.done" ]; then cat "$OUT/stress_run_old.txt"; else have T11 T14b T16 T18 T20 T20b; stress run "${RREP:-8}" stress_run_old "${B[@]}" || fail "真走真跑"; echo ok > "$OUT/stress_run_old.done"; fi
"$PY" -m pico2g1.score_card T11 "$OUT/stress_run_old.json" || fail "评分表"; say "第一步做完：上面这几张表可以先发给我。接着训练 $RUNS"
MORE=1 EXAM_LEVELS="4" EXAM="T11 T16 T20b T22b T22 T22c" bash tools/train_policy.sh $RUNS || { say "!! 没有训完或没考成：把 ~/policy_t22.log 的内容发给我"; exit 1; }
BAD=""; OK=0; for r in $RUNS; do [ -s "$OUT/upload/$r.pt" ] && OK=1 || BAD="$BAD $r"; done; [ $OK = 1 ] || { say "!! 三版都没训完：把 ~/policy_t22.log 和 $OUT/T22b.out 的末尾发给我"; exit 1; }
[ -z "$BAD" ] || say "!! 没训完的：$BAD（看 $OUT 里同名 .out 的末尾）。先考训完的"
have T11 T16 T20b T22b T22 T22c
say "真走真跑的考试"
stress run "${RREP:-8}" stress_run_T22 "${B[@]}" || fail "真走真跑"
say "这台真机的考试（按真机参数表 robot/g1.json）"
stress robot "$REP" stress_robot_T22 "${B[@]}" || fail "真机考试"
say "不理想电机的考试"
stress motor "$REP" stress_motor_T22 "${B[@]}" || fail "不理想电机的考试"
say "走、跑、跳、踢的考试"
stress move "${MREP:-24}" stress_move_T22 "${B[@]}" || fail "走跑跳考试"
say "评分表：和 T11 比，过没过"
"$PY" -m pico2g1.score_card T11 "$OUT/stress_run_T22.json" "$OUT/stress_robot_T22.json" "$OUT/stress_motor_T22.json" "$OUT/stress_move_T22.json" || fail "评分表"
for r in T20 T20b T22b T22 T22c; do grep -a "^it " "$OUT/$r/stdout.log" > "$OUT/upload/$r.train.txt" 2>/dev/null; done
[ -z "$BAD" ] || say "!! 注意：没训完的：$BAD，把 $OUT 里同名 .out 的末尾也发给我"
say "全部结束。请发 ~/policy_t22.log，和 $OUT/upload/ 里的 T22b.pt、T22.pt、T22c.pt、*.train.txt"
