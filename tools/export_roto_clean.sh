#!/usr/bin/env bash
# 把 roto_clean 重解过的小数据集（~/g1_roto_clean/<数据集>/*.npz）导出成训练格式（any4hdmi），再统一检查。
#
#   bash tools/export_roto_clean.sh [数据集名 ...]        不给名字就是六个小数据集
#
# 每个数据集：1 去掉没解到收敛的片段；2 原数据集有“训练用清单”的（VIEW_<名字>，默认只有 amass-hard 的
# views/train_dynamic.txt）只留清单里的；3 写到 $DS/roto_<名字>（连字符换成下划线；已有的先删掉重写）。
# 这些数据是机器人动作重解的，时间就是实际时间（30 帧/秒），不做时间轴重排。原数据集不动。
# 环境变量：ROTO CLEAN DS ROBOT，ROTO_PY / MINE_PY（跑 roto 的工具、本仓库工具用的解释器，默认 uv run python）。
set -euo pipefail
R=$(cd "$(dirname "$0")/.." && pwd)
ROTO=${ROTO:-$HOME/roto_T800pro}; CLEAN=${CLEAN:-$HOME/g1_roto_clean}; DS=${DS:-$HOME/mimiclite_g1_roto/datasets}
ROBOT=${ROBOT:-assets/g1_lower}; M=$ROTO/assets/unitree_g1/g1_retarget.xml
XML=$(find "$HOME/mimiclite_g1_roto" -name "g1-mode_13_15.xml" -print -quit 2>/dev/null || true); XML=${XML:-$M}
MJREF=${MJREF:-hf://elijahgalahad/g1_xmls@main/g1-mode_13_15.xml}
VIEW_amass_hard=${VIEW_amass_hard:-views/train_dynamic.txt}
rpy() { ${ROTO_PY:-uv run python} "$@"; }
mine() { PYTHONPATH=$R ${MINE_PY:-uv run python} "$@"; }
say() { printf '\n== %s  %s\n' "$(date +%H:%M:%S)" "$*"; }
[ $# -gt 0 ] && NAMES=("$@") || NAMES=(amass-hard extreme-demo extreme-motions ground-motions high-dynamic-sequences real-pico)
cd "$ROTO"; TMP=$CLEAN/_export; mkdir -p "$TMP"

say "1 列出解算正常结束的片段"
mine "$R/tools/roto_solved_stems.py" "$CLEAN" > "$TMP/solved_all.txt"
DESTS=()
for NAME in "${NAMES[@]}"; do
    [ -d "$CLEAN/$NAME" ] || { echo "!! 没有 $CLEAN/$NAME，跳过"; continue; }
    KEY=${NAME//-/_}; DEST=$DS/roto_$KEY; STEMS=$TMP/${NAME}_stems.txt
    grep "^${NAME}__" "$TMP/solved_all.txt" > "$STEMS" || true
    if [ -f "$CLEAN/${NAME}_clean.jsonl" ]; then      # 第二道：重解时记下的结束原因（同一段多次记录时以最后一次为准）
        python3 - "$CLEAN/${NAME}_clean.jsonl" "$STEMS" <<'PY'
import json, sys
log, stems = sys.argv[1:]
reason = {}
for ln in open(log, encoding="utf-8"):
    try:
        r = json.loads(ln)
    except ValueError:
        continue
    reason[r.get("name")] = r.get("reason") if r.get("status") == "ok" else r.get("status")
have = [s.strip() for s in open(stems, encoding="utf-8") if s.strip()]
left = [s for s in have if reason.get(s, "stationary") == "stationary"]
open(stems, "w", encoding="utf-8").write("".join(s + "\n" for s in left))
PY
    fi
    total=$(find "$CLEAN/$NAME" -name "*.npz" | wc -l); solved=$(wc -l < "$STEMS")
    say "2 [$NAME] 解出 $total 段，正常结束 $solved 段"
    if [ "$solved" -lt "$total" ]; then
        echo "   没收敛、不导出的："; ls "$CLEAN/$NAME" | sed 's/\.npz$//' | sed "s/^/${NAME}__/" | grep -vxFf "$STEMS" | sed 's/^/     /' || true
    fi
    VAR=VIEW_$KEY; VIEW=${!VAR:-}
    if [ -n "$VIEW" ]; then
        [ -f "$DS/$NAME/$VIEW" ] || { echo "!! 找不到训练清单 $DS/$NAME/$VIEW，停下"; exit 1; }
        python3 - "$DS/$NAME/$VIEW" "$NAME" "$STEMS" <<'PY'
import sys
view, name, stems = sys.argv[1:]
keep = set()
for ln in open(view, encoding="utf-8"):
    ln = ln.strip()
    if ln:
        ln = ln[len("motions/"):] if ln.startswith("motions/") else ln
        keep.add(name + "__" + (ln[:-4] if ln.endswith(".npz") else ln).replace("/", "__"))
have = [s.strip() for s in open(stems, encoding="utf-8") if s.strip()]
left = [s for s in have if s in keep]
print(f"   训练清单 {view.split('/')[-1]}：{len(keep)} 段，其中已解出并收敛 {len(left)} 段；清单外不导出 {len(have) - len(left)} 段；"
      f"清单里但没有解出的 {len(keep - set(have))} 段")
open(stems, "w", encoding="utf-8").write("".join(s + "\n" for s in left))
PY
    fi
    [ -d "$DS/$NAME/views" ] && echo "   原数据集带的清单：$(ls "$DS/$NAME/views" | tr '\n' ' ')" || true
    [ -s "$STEMS" ] || { echo "!! $NAME 没有可导出的片段，跳过"; continue; }
    say "3 [$NAME] 导出到 $DEST（$(wc -l < "$STEMS") 段）"
    rm -rf "$DEST"
    rpy tools/to_any4hdmi.py "$CLEAN" "$DEST" "$STEMS" --name "roto_$KEY" --mjcf "$MJREF" --robot "$ROBOT" --target-mjcf "$XML" --workers 16 | tail -4
    DESTS+=("$DEST")
done

say "4 检查导出的数据集"
[ ${#DESTS[@]} -gt 0 ] && mine "$R/tools/check_feet_any4hdmi.py" "${DESTS[@]}" --mjcf "$M" --sample 400
for d in "${DESTS[@]}"; do python3 -c "
import json, sys; m = json.load(open(sys.argv[1] + '/manifest.json'))
print(f\"{sys.argv[1].split('/')[-1]:<30} {m.get('num_motions')} 段  {float(m.get('total_hours', 0)):.3f} 小时  每帧 {1000 * float(m['timestep']):.3f} ms\")" "$d"; done
say "完成"
