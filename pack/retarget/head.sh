#!/usr/bin/env bash
# 下载服务器：所有动作从头用 roto 重新解，做成策略和动作转换网络共用的统一动作集。用法：bash start_retarget.sh   （后台跑；中断了再运行一次，会接着做）
# 不用显卡、不联网；原来的数据只读，不改不删；不动别人的进程。
set -u
C=${CODE:-$HOME/retarget_v3_code}; LOG=${LOG:-$HOME/retarget_all.log}
pgrep -u "$(id -u)" -f "tools/retarget_all[.]sh" > /dev/null && { echo "已经在跑，不用再运行。看进度：tail -5 $LOG"; exit 0; }
T=$(mktemp) || exit 1
base64 -d > "$T" <<'PS_FILE_END'
