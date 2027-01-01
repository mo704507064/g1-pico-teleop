#!/usr/bin/env bash
# 下载服务器：训练 v8（PICO → 机器人动作的转换网络，从 v7 接着训）。用法：bash start_v8.sh      （后台跑；数据还没重新解完的话会一直等，做完自动开始）
# 要一张空闲的显卡（自动挑；指定用 GPU=编号 bash start_v8.sh），不联网；不动别人的进程，不改不删旧文件。
set -u
C=${CODE:-$HOME/rotonet_v8_code}; LOG=${LOG:-$HOME/v8.log}
pgrep -u "$(id -u)" -f "tools/train_v8[.]sh" > /dev/null && { echo "已经在跑，不用再运行。看进度：tail -5 $LOG"; exit 0; }
T=$(mktemp) || exit 1
base64 -d > "$T" <<'PS_FILE_END'
