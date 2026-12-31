# 找能用的 Python：每个程序需要的包不一样。被 start.sh 等引用，不单独运行
D=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); export PYTHONPATH="$D" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
lacks() { "$1" -c 'import importlib.util as u,sys; print(" ".join(n for n in sys.argv[1:] if u.find_spec(n) is None))' "${@:2}" 2>/dev/null || echo 打不开; }
find_py() {  # 参数是需要的包；打印第一个都有的 Python
    local p; for p in ${G1LIVE_PY:-} "$D/.venv/bin/python" ~/sim2real/.venv/bin/python ~/sim2real_party/.venv/bin/python ~/teleop-lead/.venv/bin/python ~/sim2real/venv/pico/.venv/bin/python ~/sim2real_party/venv/pico/.venv/bin/python "$(command -v python3)"; do
        [ -x "$p" ] && [ -z "$(lacks "$p" "$@")" ] && { echo "$p"; return 0; }; done; return 1; }
BASE="numpy scipy mujoco onnxruntime zmq"
core() { [ "$(nproc)" -ge 8 ] && echo "--core $1"; }
models_ok() { for f in policy.onnx policy.json retarget.onnx retarget.json; do [ -s "$D/models/$f" ] || { echo "!! 缺模型文件 $D/models/$f：重新解压 G1遥操作代码和方案.zip，模型在里面"; return 1; }; done; }
