#!/usr/bin/env bash
# 在 G1 自带的电脑上只测速度：不连接机器人、不发任何电机指令，也不改已有的 sim2real、teleop-lead。用法：bash ~/g1_live/test_speed.sh
set -u
. "$(cd "$(dirname "$0")" && pwd)/env.sh"; cd "$D" || exit 1; export G1LIVE_IPC=/tmp/g1_live_test; models_ok || exit 1
echo "== 环境"; for p in "$D/.venv/bin/python" ~/sim2real/.venv/bin/python ~/sim2real_party/.venv/bin/python ~/teleop-lead/.venv/bin/python ~/sim2real/venv/pico/.venv/bin/python ~/sim2real_party/venv/pico/.venv/bin/python "$(command -v python3)"; do
    [ -x "$p" ] && { m=$(lacks "$p" $BASE); x=$(lacks "$p" unitree_interface unitree_sdk2py xrobotoolkit_sdk); echo "$p  缺基础包：${m:-无}  缺机器人/PICO 接口：${x:-无}"; }
done
if ! PY=$(find_py $BASE); then
    echo "没有现成可用的环境，在 $D/.venv 里装一个（只装在这个文件夹里，要联网）"; W="numpy scipy mujoco onnxruntime pyzmq"; { python3 -m venv "$D/.venv" && "$D/.venv/bin/python" -m pip install -q $W; } || { U=$(command -v uv || echo ~/.local/bin/uv); rm -rf "$D/.venv"; "$U" venv -p 3.10 "$D/.venv" && "$U" pip install -q -p "$D/.venv/bin/python" $W; }
    PY=$(find_py $BASE) || { echo "!! 没装上：把上面的内容贴出来"; exit 1; }
fi
echo "用 $PY"; "$PY" -c 'import mujoco,onnxruntime,numpy; print("mujoco",mujoco.__version__," onnxruntime",onnxruntime.__version__," numpy",numpy.__version__)'
for g in sim2real sim2real_party teleop-lead; do [ -d ~/$g/.git ] && echo "$g：$(git -C ~/$g log -1 --format='%h %ad' --date=short 2>/dev/null)，改过 $(git -C ~/$g status --porcelain 2>/dev/null | wc -l) 个文件"; done
echo "CPU 当前频率 MHz：$(cat /sys/devices/system/cpu/cpu*/cpufreq/scaling_cur_freq 2>/dev/null | awk '{printf "%d ",$1/1000}')  $(nvpmodel -q 2>/dev/null | head -1)"
echo; echo "== 单独测（约 1 分钟）"; "$PY" -m g1_live.bench --models models --rec rec.npz || { echo "!! 出错：把上面的内容贴出来"; exit 1; }
echo; echo "== 四个进程一起跑 60 秒，机器人是仿真的"; rm -rf "$G1LIVE_IPC"; S=60
"$PY" -m g1_live.run_sim --models models --seconds $S $(core 4) & "$PY" -m g1_live.run_control --models models --robot sim --auto --seconds $S $(core 5) < /dev/null & "$PY" -m g1_live.run_motion --models models --auto 4 --seconds $S $(core 6) & sleep 3
timeout $((S - 2)) "$PY" -m g1_live.run_pico --replay rec.npz $(core 7) & wait
echo; echo "测完了：把从“== 环境”开始的内容整段贴出来"
