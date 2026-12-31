#!/usr/bin/env bash
# PartyMimic 第一次训练前的全部准备：装代码和环境 → 把（橡胶手修正过的）roto 数据转成动作库 → 加上仓库自带的跪爬 54 段 → 检查 → 试跑几步。
# 可以重跑，做完的步骤会跳过；不删除任何文件，不改原数据集。
#   bash tools/party_prepare.sh 2>&1 | tee ~/party_prepare.log
# 环境变量：PM（代码目录）、OUT（动作库目录）、DS（数据集目录）、PY（现成的 Python，给了就不装环境）、WORKERS、SMOKE=0（不试跑）
set -euo pipefail
R=$(cd "$(dirname "$0")/.." && pwd)
PM=${PM:-$HOME/partymimic}; DS=${DS:-$HOME/mimiclite_g1_roto/datasets_rubber}; OUT=${OUT:-$HOME/party_motions/roto_rubber_10k}; WORKERS=${WORKERS:-32}; COMMIT=b883605
say() { printf '\n== %s  %s\n' "$(date '+%m-%d %H:%M:%S')" "$*"; }
die() { echo "!! $*"; exit 1; }

say "1 代码和环境"
if [ ! -d "$PM/src/partymimic" ]; then
    [ -e "$PM" ] && die "$PM 存在但不是 PartyMimic：换个位置，PM=路径"
    git clone -q https://github.com/Roboparty/PartyMimic.git "$PM" || die "克隆失败（网络），稍后重跑"
    git -C "$PM" checkout -q $COMMIT
fi
echo "代码版本：$(git -C "$PM" log --oneline -1 2>/dev/null || echo 未知)"
if [ -z "${PY:-}" ]; then
    command -v uv > /dev/null || die "没有 uv"
    (cd "$PM" && uv sync 2>&1 | tail -3) || die "uv sync 没成功，多半是下载中断，重跑会接着下"
    PY=$PM/.venv/bin/python
fi
"$PY" - <<'PY'
import torch
print("torch", torch.__version__, "| 能用显卡：", torch.cuda.is_available(), "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "没有")
PY

say "2 转成动作库 → $OUT"
if [ -f "$OUT.done" ]; then echo "已经转好，跳过"; else
    [ -d "$OUT" ] && [ -n "$(ls -A "$OUT")" ] && die "$OUT 里有没转完的内容：换个目录名，OUT=路径"
    D=(); for d in "$DS"/roto_*; do [ -f "$d/manifest.json" ] && D+=("$d"); done
    [ ${#D[@]} -gt 0 ] || die "$DS 里没有数据集"
    mkdir -p "$(dirname "$OUT")"; cat "${D[@]/%//rubber_hand_unfixed.txt}" > "$OUT.drop.txt" 2>/dev/null || true
    echo "橡胶手没解好、不用的：$(wc -l < "$OUT.drop.txt") 段"
    "$PY" -u "$R/tools/to_partymimic.py" --out "$OUT" --list "$PM/manifests/bones_seed_div10k.txt" --drop "$OUT.drop.txt" --workers "$WORKERS" "${D[@]}"
    n=0; for f in "$PM"/assets/motions/kneel_crawl/g1/*.npz; do
        case "$f" in *爬行__03_SK00_043.npz|*爬行__04_SK00_044_p0.npz) continue;; esac                # 这两段脚贴地滑得很快
        ln -s "$f" "$OUT/kneel_crawl__$(basename "$f")"; n=$((n + 1)); done
    echo "加上跪爬 $n 段"; touch "$OUT.done"
fi

say "3 用训练的碰撞模型检查"
"$PY" "$R/tools/check_party_motions.py" "$OUT" --workers "$WORKERS" --worst 10

if [ "${SMOKE:-1}" = 1 ]; then
    say "4 试跑 20 步（第一次要编译，前几分钟可能没有输出）"
    L=$PM/logs/smoke_$(date +%m%d_%H%M%S)
    (cd "$PM" && PYTHON=$PY bash scripts/train.sh "$L" --robot g1mj --motion_dir "$OUT" --iterations 20 2>&1 | tail -25) || die "试跑出错：$L/stdout.log"
    [ -f "$L/last.pt" ] || die "试跑没有存下模型：$L/stdout.log"
fi
nvidia-smi --query-gpu=name,driver_version,memory.used,memory.total --format=csv,noheader 2>/dev/null || true
say "准备好了：动作库 $OUT，共 $(ls "$OUT" | wc -l) 段"
