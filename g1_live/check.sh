#!/usr/bin/env bash
# 单项检查：
#   bash check.sh sensors [网口]     只读 10 秒传感器：不发指令、不改变机器人的模式
#   bash check.sh delay [网口]       实测延时：机器人必须吊着、脚离地，会要求确认
#   bash check.sh delay-sim          不接机器人，检查延时测试程序自己
#   bash check.sh motor [网口]       量电机模型（阶跃响应、刚度、阻尼、干摩擦）：机器人必须吊着、脚离地，动 6 分钟左右；之后的计算不用等
#   bash check.sh motor-sim          不接机器人，走一遍上面的流程（只测 2 个关节）
set -u
. "$(cd "$(dirname "$0")" && pwd)/env.sh"; cd "$D" || exit 1; IFACE=${2:-enP8p1s0}; mkdir -p logs; N=logs/$(date +%m%d_%H%M%S)
case ${1:-} in
    sensors) P=$(find_py numpy unitree_sdk2py) || { echo "!! 没有带 unitree_sdk2py 的 Python"; exit 1; }; "$P" -m g1_live.check_robot --iface "$IFACE" --out ${N}_sensors.npz;;
    delay) models_ok && P=$(find_py $BASE unitree_interface unitree_sdk2py) || { echo "!! 没有同时装齐 $BASE 和 unitree_interface、unitree_sdk2py 的 Python"; exit 1; }; "$P" -m g1_live.measure_delay --models models --robot g1 --iface "$IFACE" --out ${N}_delay.npz;;
    delay-sim) models_ok && P=$(find_py $BASE) || exit 1; export G1LIVE_IPC=/tmp/g1_live_delay; rm -rf "$G1LIVE_IPC"; "$P" -m g1_live.run_sim --models models --motor-ms 15 --seconds 50 > /dev/null & sleep 3; "$P" -m g1_live.measure_delay --models models --robot sim --out ${N}_delay_sim.npz; echo "（仿真里设的是 15 ms）"; kill %1 2>/dev/null; wait 2>/dev/null;;
    motor) models_ok && P=$(find_py $BASE unitree_interface unitree_sdk2py) || { echo "!! 没有同时装齐 $BASE 和 unitree_interface、unitree_sdk2py 的 Python"; exit 1; }; "$P" -m g1_live.measure_motor --models models --robot g1 --iface "$IFACE" --out ${N}_motor.npz | tee ${N}_motor.txt;;
    motor-sim) models_ok && P=$(find_py $BASE) || exit 1; export G1LIVE_IPC=/tmp/g1_live_motor; rm -rf "$G1LIVE_IPC"; "$P" -m g1_live.run_sim --models models --motor-ms 15 --seconds 60 > /dev/null & sleep 3; "$P" -m g1_live.measure_motor --models models --robot sim --joints 3,4 --out ${N}_motor_sim.npz; echo "（仿真里设的是：延时 15 ms、响应 0、刚度 1、阻尼 1、干摩擦 0）"; kill %1 2>/dev/null; wait 2>/dev/null;;
    *) sed -n '2,8p' "$0"; exit 1;;
esac
