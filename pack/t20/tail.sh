PS_FILE_END
[ "$(sha256sum < "$T" | cut -c1-64)" = @SHA@ ] || { echo "!! 文件没传完整，重新下载一次"; exit 1; }
tar xzf "$T" -C "$R" || { echo "!! 解包出错"; exit 1; }
cd "$R" || exit 1
free() { [ -n "${GPUS:-}" ] || nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 < 3000 {f=1} END {exit !f}'; }
free || say "显卡有人在用（占用超过 3 GB）：等空出来自动开始，不动别人的程序"
n=0; until free; do sleep 60; n=$((n + 1)); [ $n -lt 1440 ] || { say "!! 等了 24 小时显卡都没空出来，先停了；空了再运行一次"; exit 1; }; done
export PARTY ROTO OUT
MORE=1 EXAM_LEVELS="4" EXAM="T11 T16 T18 T20 T20b" bash tools/train_policy.sh $RUNS || { say "!! 没有训完或没考成：把 ~/policy_t20.log 的内容发给我"; exit 1; }
N=(); for r in T20b T20; do [ -s "$OUT/upload/$r.pt" ] && N+=("$r=$OUT/upload/$r.pt"); done
[ ${#N[@]} -gt 0 ] || { say "!! T20 没训完：把 ~/policy_t20.log 的内容发给我"; exit 1; }
for r in T18; do [ -s "$OUT/upload/$r.pt" ] && N=("$r=$OUT/upload/$r.pt" "${N[@]}"); done
[ -s "$OUT/upload/T16.pt" ] && N=("T16=$OUT/upload/T16.pt" "${N[@]}"); B=("T11=$OUT/upload/T11.pt" "${N[@]}")
X=$OUT/partymimic_x2; g=${GPUS:-0}; DEV=${EXAM_DEVICE:-cuda:0}
stress() { (cd "$X" && CUDA_VISIBLE_DEVICES=${g%% *} PYTHONPATH=src "$PY" "$R/integration/partymimic/stress.py" --repeats "$2" --device "$DEV" --out "$OUT/$3.json" --set "$1" --ckpt "${@:4}") 2>&1 | tee "$OUT/$3.txt"; [ "${PIPESTATUS[0]}" = 0 ]; }
fail() { say "!! $1没考成：把 ~/policy_t20.log 发给我"; exit 1; }
say "这台真机的考试（按真机参数表 robot/g1.json）"
stress robot "$REP" stress_robot_T20 "${B[@]}" || fail "真机考试"
say "不理想电机的考试"
stress motor "$REP" stress_motor_T20 "${B[@]}" || fail "不理想电机的考试"
say "两脚很近的考试"
stress cross "$REP" stress_cross_T20 "${N[@]}" || fail "两脚很近的考试"
say "走、跑、跳、踢的考试"
stress move "${MREP:-24}" stress_move_T20 "${B[@]}" || fail "走跑跳考试"
say "换人考试：12-27 的动作"
stress new "$REP" stress_new_T20 "${N[@]}" || fail "换人考试"
say "评分表：和 T11 比，过没过"
"$PY" -m pico2g1.score_card T11 "$OUT/stress_robot_T20.json" "$OUT/stress_motor_T20.json" "$OUT/stress_move_T20.json" || fail "评分表"
for r in T20 T20b; do grep -a "^it " "$OUT/$r/stdout.log" > "$OUT/upload/$r.train.txt" 2>/dev/null; done
say "全部结束。请发 ~/policy_t20.log，和 $OUT/upload/ 里的 T20.pt、T20b.pt、T20.train.txt、T20b.train.txt"
