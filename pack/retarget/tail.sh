PS_FILE_END
[ "$(sha256sum < "$T" | cut -c1-64)" = @SHA@ ] || { echo "!! 文件没传完整：重新下载一次"; exit 1; }
if [ "$(cat "$C/.version" 2> /dev/null)" != @SHA@ ]; then [ ! -e "$C" ] || mv "$C" "${C}_old_$(date +%m%d_%H%M%S)"; mkdir -p "$C" && tar -xzf "$T" -C "$C" && echo @SHA@ > "$C/.version" || { echo "!! 解开出错"; exit 1; }; fi
rm -f "$T"; [ ! -f "$LOG" ] || cat "$LOG" >> "$LOG.before"
nohup bash "$C/tools/retarget_all.sh" > "$LOG" 2>&1 < /dev/null &
sleep "${WAIT:-45}"; cat "$LOG"; echo; echo "（后台继续跑，可以关掉这个窗口。看进度：tail -5 $LOG）"
