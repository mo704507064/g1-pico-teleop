#!/usr/bin/env bash
# 下载并整理 PartyMimic 官方库里另外两类公开动作，放到 $EXTRA/kungfu、$EXTRA/xtreme（PartyMimic 格式，50 Hz）。由 tools/build_roto_dataset.sh 调用，也可以单独跑。
#   KungfuAthlete  Hugging Face 的 LuluCao/KungfuAthleteBot，用 PartyMimic 自己的脚本做检查、地面修正，只取它的训练部分（考试部分不放进来）
#   XtremeMotion   OmniXtreme 的 14 段，从作者给的 Google Drive 下载，按 PartyMimic 记录的 SHA-256 核对
# 哪个下不来就报出来、跳过，不影响另一个。不用装 PartyMimic 的环境：它的脚本只要一个 G1 碰撞模型，这里用本仓库 assets/ 里去掉网格的同一份。
set -u
R=$(cd "$(dirname "$0")/.." && pwd); PY=${PY:-python3}; EXTRA=${EXTRA:-$HOME/party_extra}; PM=${PM:?PM=PartyMimic 仓库目录}; WORKERS=${WORKERS:-48}; RAW=$EXTRA/raw; T=$PM/tools/data
mkdir -p "$RAW"; SHIM=$RAW/shim; G=$SHIM/mjlab/asset_zoo/robots/unitree_g1; mkdir -p "$G"; for d in mjlab mjlab/asset_zoo mjlab/asset_zoo/robots mjlab/asset_zoo/robots/unitree_g1; do : > "$SHIM/$d/__init__.py"; done
echo "G1_XML = '$R/assets/g1_train_collision.xml'" > "$G/g1_constants.py"; export PYTHONPATH=$SHIM${PYTHONPATH:+:$PYTHONPATH}
hf_get() {  # 数据集 目录 要的文件...：先用当前设置的站点，不行再用 hf-mirror.com（第三方镜像）
    local repo=$1 dir=$2 ep; shift 2
    for ep in "${HF_ENDPOINT:-https://huggingface.co}" https://hf-mirror.com; do
        echo "从 $ep 下载 $repo"
        if [ -n "${HF_GET:-}" ]; then "$HF_GET" "$repo" "$dir" "$@" && return 0
        elif $PY -c "import huggingface_hub" 2>/dev/null; then
            HF_ENDPOINT=$ep $PY - "$repo" "$dir" "$@" <<'P' && return 0
import sys
from huggingface_hub import snapshot_download
snapshot_download(sys.argv[1], repo_type="dataset", local_dir=sys.argv[2], allow_patterns=sys.argv[3:], max_workers=8)
P
        elif command -v uvx > /dev/null; then HF_ENDPOINT=$ep uvx --from huggingface_hub hf download --repo-type dataset "$repo" --local-dir "$dir" $(printf -- '--include\n%s\n' "$@" | sed 's/ /?/g') && return 0
        else echo "没有 huggingface_hub，也没有 uvx"; return 1; fi
    done
    return 1
}
have() { [ -n "$(ls "$1" 2>/dev/null | grep '\.npz$' | head -1)" ]; }
kungfu() {
    have "$EXTRA/kungfu" && { echo "kungfu 已经有了：$(ls "$EXTRA/kungfu" | grep -c '\.npz$') 段"; return 0; }
    local K=$RAW/kungfu/kungfu_athlete_for_g1_29dof/datasets/org_smooth C="$RAW/kungfu/Action File Title.csv" W=$RAW/kungfu_work n
    hf_get LuluCao/KungfuAthleteBot "$RAW/kungfu" "kungfu_athlete_for_g1_29dof/datasets/org_smooth/*" "Action File Title.csv" || return 1
    [ -d "$K" ] && [ -f "$C" ] || { echo "下载的内容不全：$K 或标题表不在"; return 1; }
    mkdir -p "$W"; $PY "$T/kungfu.py" qa "$K" "$C" "$W/qa.json" --workers "$WORKERS" && $PY "$T/kungfu.py" write "$W/qa.json" "$PM/manifests/kungfu_split.json" "$W/clean" || return 1
    n=$EXTRA/kungfu.part$$; $PY "$T/prep_motions.py" --src "$W/clean/train_q50" --fps-in 50 --lean --workers "$WORKERS" --out "$n" && mv "$n" "$EXTRA/kungfu" && echo "kungfu 整理好：$(ls "$EXTRA/kungfu" | grep -c '\.npz$') 段"
}
xtreme() {
    have "$EXTRA/xtreme" && { echo "xtreme 已经有了：$(ls "$EXTRA/xtreme" | grep -c '\.npz$') 段"; return 0; }
    local F=$EXTRA/xtreme_motion.npz SUM=${XTREME_SUM:-efc8f7fa86df93f00c371d3e9d7d4183d4c72e8dfd08056bd4ddea69fd6d4155} n U="https://drive.usercontent.google.com/download?id=1-LXEmUfW80BXYQ0tAZx341PzY8u14Z9Q&export=download&confirm=t"
    ok() { [ -f "$1" ] && echo "$SUM  $1" | sha256sum -c --status; }
    if ! ok "$F"; then
        [ -f "$F" ] && echo "已有的 $F 校验不对，重新下载到旁边"
        echo "从 Google Drive 下载 XtremeMotion（13 MB）"; curl -fsSL --connect-timeout 15 --max-time 900 --retry 2 -o "$F.new" "$U"
        ok "$F.new" && mv "$F.new" "$F" || { echo "没下成（服务器多半连不上 Google）。用能上 Google 的电脑打开下面的链接，把文件放到 $F，再重跑："; echo "  $U"; return 1; }
    fi
    n=$EXTRA/xtreme.part$$; (cd "$T" && $PY xtreme.py "$F" "$n") && mv "$n" "$EXTRA/xtreme"
}
bad=0; kungfu || { echo "!! KungfuAthlete 没有弄好，这次先跳过（重跑会接着下）"; bad=1; }; xtreme || { echo "!! XtremeMotion 没有弄好，这次先跳过"; bad=1; }
exit $bad
