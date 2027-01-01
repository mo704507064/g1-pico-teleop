#!/usr/bin/env bash
# 一键启动。每个窗口只开一个：
#   bash start.sh sim            全部用仿真：重放录制，不接 PICO、不接机器人
#   bash start.sh pico           真的 PICO + 仿真的机器人
#   bash start.sh real [网口]    真的 PICO + 真机（默认网口 enP8p1s0，会要求确认已经吊好）
# 可选：BUFFER=35 bash start.sh real        缓冲 35 ms（默认 75）；LEAD=8 控制比动作晚 8 ms 开始（默认 5，要大过动作进程 99% 的耗时）
#       LIKE=1 bash start.sh sim           仿真的电机按真机参数表 robot/g1.json 来（默认理想电机）
#       CROSS=1 bash start.sh real         关掉最小步宽保护，脚可以交叉（只配策略 T10 及以后；L1–L6 过了再用）
set -u
. "$(cd "$(dirname "$0")" && pwd)/env.sh"; cd "$D" || exit 1; MODE=${1:-}; IFACE=${2:-enP8p1s0}; BUFFER=${BUFFER:-75}; LEAD=${LEAD:-5}
case $MODE in sim|pico|real) ;; *) sed -n '2,9p' "$0"; exit 1;; esac
models_ok || exit 1; PB=$(find_py $BASE) || { echo "!! 没有装齐 $BASE 的 Python：先运行 test_speed.sh"; exit 1; }; PP=$PB; PC=$PB
[ "$MODE" = sim ] || PP=$(find_py numpy zmq xrobotoolkit_sdk) || { echo "!! 没有带 xrobotoolkit_sdk 的 Python"; exit 1; }
[ "$MODE" = real ] && { PC=$(find_py $BASE unitree_interface unitree_sdk2py) || { echo "!! 没有同时装齐 $BASE 和 unitree_interface、unitree_sdk2py 的 Python"; exit 1; }; }
export G1LIVE_IPC=/tmp/g1_live_$MODE; rm -rf "$G1LIVE_IPC"; mkdir -p logs; N=logs/$(date +%m%d_%H%M%S)_$MODE; P=()
"$PB" -m g1_live.record --out "$N.npz" --buffer "$BUFFER" > "$N.report.txt" 2>&1 & P+=($!)
"$PB" -m g1_live.run_motion --models models $([ "$MODE" = sim ] && echo --auto 4) $([ "${CROSS:-0}" = 1 ] && echo --cross) $([ "${HOLD:-1}" = 0 ] && echo --no-hold) $(core 6) > >(tee "$N.motion.txt" | sed -u 's/^/[动作] /') 2>&1 & P+=($!)
[ "$MODE" = real ] || { "$PB" -m g1_live.run_sim --models models --like "${LIKE:-0}" $(core 4) > "$N.sim.txt" 2>&1 & P+=($!); }
sleep 3; { if [ "$MODE" = sim ]; then "$PP" -m g1_live.run_pico --replay rec.npz $(core 7); else "$PP" -m g1_live.run_pico $(core 7); fi; } > "$N.pico.txt" 2>&1 & P+=($!)
trap '' INT
( trap - INT; if [ "$MODE" = real ]; then exec "$PC" -m g1_live.run_control --models models --robot g1 --iface "$IFACE" --buffer "$BUFFER" --lead-ms "$LEAD" $(core 5); else exec "$PC" -m g1_live.run_control --models models --robot sim --buffer "$BUFFER" --lead-ms "$LEAD" $([ "$MODE" = sim ] && echo --auto) ${SECONDS_MAX:+--seconds $SECONDS_MAX} $(core 5); fi )
for p in "${P[@]}"; do pkill -TERM -P "$p" 2>/dev/null; kill -TERM "$p" 2>/dev/null; done
for i in $(seq 1 60); do kill -0 "${P[0]}" 2>/dev/null || break; sleep 0.5; done; for p in "${P[@]}"; do kill -KILL "$p" 2>/dev/null; done; wait 2>/dev/null
echo; echo "== 小结（$N）"; cat "$N.report.txt"
