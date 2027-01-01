#!/usr/bin/env bash
# 把脚本和它要的文件打成一个能单独上传、直接运行的 .sh（服务器连不上 GitHub 时用）。
#   bash pack/make.sh retarget [输出文件]     下载服务器：全部动作重新解（start_retarget.sh）
#   bash pack/make.sh v8 [输出文件]           下载服务器：训练转换网络 v8（start_v8.sh）
#   bash pack/make.sh t22 [输出文件]          训练机 A：训练 T22b、T22、T22c（policy_t22.sh）
set -euo pipefail
cd "$(dirname "$0")/.."; N=${1:?用法：bash pack/make.sh retarget、v8 或 t22}; case $N in retarget) O=start_retarget.sh;; v8) O=start_v8.sh;; t22) O=policy_t22.sh;; *) echo "没有 $N"; exit 1;; esac; O=${2:-$O}; T=$(mktemp)
while IFS= read -r f; do [ -e "$f" ] || { echo "缺 $f：考试片段不在公开仓库里，见 README“没有放进来的”"; exit 1; }; done < "pack/$N/files.txt"
tar --owner=0 --group=0 --mtime=@0 --sort=name --exclude=__pycache__ -cf - -T "pack/$N/files.txt" | gzip -n9 > "$T"; S=$(sha256sum < "$T" | cut -c1-64)
{ cat "pack/$N/head.sh"; base64 -w 120 "$T"; sed "s/@SHA@/$S/g" "pack/$N/tail.sh"; } > "$O"; rm -f "$T"; bash -n "$O"; echo "$O（$(du -h "$O" | cut -f1)）"
