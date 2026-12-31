#!/usr/bin/env python3
"""把训练时记录的曲线读出来，判断训练有没有收敛。在训练服务器上运行，不联网。

    cd ~/active-adaptation
    uv run --project venv/mjlab python training_curves.py .             # 最近 3 次记录（三个阶段各一次）
    uv run --project venv/mjlab python training_curves.py . --runs 6    # 多看几次
    uv run --project venv/mjlab python training_curves.py . --list      # 只列出记录了哪些量

训练程序每一轮把指标交给 wandb。wandb 不管是在线还是离线模式，都会在本地留一份 run-*.wandb 文件；
wandb.mode=disabled 时训练程序改写 metrics.jsonl。这个脚本两种都读，所以要在装了 wandb 的那个环境里运行
（只用到 wandb 里的记录格式定义，文件本身是脚本自己解析的，和 wandb 的版本关系不大）。

对每一次记录打印一张表：每个指标在训练前段、中段、后段的平均值，以及最后一段相对前一段的变化。
变化接近 0 说明这个指标已经走平；还在明显变化说明轮数不够。同时把曲线存成 csv（每次记录一个文件，最多 400 行）。
"""
import argparse
import csv
import json
import os
import re
import time

DEFAULT_KEYS = r"tracking_metrics|termination|episode|return|survival|loco_metrics|env_frames"
WINDOWS = ((0.00, 0.05), (0.20, 0.30), (0.45, 0.55), (0.70, 0.80), (0.90, 1.00))


def find_sources(root):
    out = []
    for d, dirs, files in os.walk(root, followlinks=False):
        dirs[:] = [x for x in dirs if x not in (".git", ".venv", "node_modules", "__pycache__")]
        for f in files:
            if (f.startswith("run-") and f.endswith(".wandb")) or f == "metrics.jsonl":
                p = os.path.join(d, f)
                out.append((os.path.getmtime(p), p))
    return [p for _, p in sorted(out)]


def scan_records(path):
    """逐条读出 .wandb 文件里的记录（字节串）。

    文件是 LevelDB 的日志格式：开头 7 个字节的文件头（":W&B" + 魔数 + 版本），之后按 32768 字节分块，
    每条记录前有 7 个字节（校验 4 + 长度 2 + 类型 1），类型 1 = 完整，2/3/4 = 一条长记录的首段/中段/末段。
    这里自己解析而不用 wandb 的内部类，是因为那个类在新版本的 wandb 里已经没有了。不校验校验和；文件末尾写了一半时到此为止。
    """
    block = 32768
    with open(path, "rb") as f:
        buf = f.read()
    if buf[:4] != b":W&B":
        raise ValueError(f"{path} 不是 wandb 的记录文件")
    pos, part = 7, b""
    while pos + 7 <= len(buf):
        left = block - pos % block
        if left < 7:                                  # 块尾不够放一个记录头，是填充
            pos += left
            continue
        length, kind = int.from_bytes(buf[pos + 4:pos + 6], "little"), buf[pos + 6]
        data = buf[pos + 7:pos + 7 + length]
        if kind == 0 and length == 0:                 # 预分配的空白
            pos += left
            continue
        if len(data) < length or kind not in (1, 2, 3, 4):
            break
        pos += 7 + length
        if kind == 1:
            part = b""
            yield data
        elif kind == 2:
            part = data
        elif kind == 3:
            part += data
        else:
            yield part + data
            part = b""


def read_wandb(path):
    """返回 (说明, {指标名: {轮数: 值}})。"""
    from wandb.proto import wandb_internal_pb2 as pb
    series, label, kinds = {}, os.path.basename(path), {}
    records = scan_records(path)

    def take(step, items):
        vals = {}
        for it in items:
            key = it.key or "/".join(it.nested_key)
            try:
                v = json.loads(it.value_json)
            except ValueError:
                continue
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                continue
            vals[key] = float(v)
        if step is None:
            step = int(vals.get("_step", len(series.get("_step", {}))))
        for k, v in vals.items():
            series.setdefault(k, {})[int(step)] = v

    for data in records:
        rec = pb.Record()
        try:
            rec.ParseFromString(data)
        except Exception:
            continue
        kind = rec.WhichOneof("record_type")
        kinds[kind] = kinds.get(kind, 0) + 1
        if kind == "run":
            label = f"{rec.run.run_id}  {rec.run.display_name}".strip()
        elif kind == "history":
            take(rec.history.step.num if rec.history.HasField("step") else None, rec.history.item)
        elif kind == "request" and rec.request.WhichOneof("request_type") == "partial_history":
            ph = rec.request.partial_history
            take(ph.step.num if ph.HasField("step") else None, ph.item)
    if not series:
        label += f"（没有读到指标；文件里的记录类型：{kinds}）"
    return label, series


def read_jsonl(path):
    series = {}
    for n, line in enumerate(open(path, encoding="utf-8")):
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        step = int(rec.get("iteration", n))
        for k, v in rec.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                series.setdefault(k, {})[step] = float(v)
    return os.path.relpath(path), series


def window_means(points, n_steps):
    """points: {轮数: 值}；按训练进度（轮数 / 总轮数）取几段的平均值。"""
    out = []
    for lo, hi in WINDOWS:
        v = [x for s, x in points.items() if lo * n_steps <= s <= hi * n_steps and x == x]
        out.append(sum(v) / len(v) if v else float("nan"))
    return out


def summarize(label, series, keys_re, printer, max_keys=40):
    steps = sorted({s for k, p in series.items() if not k.startswith("_") for s in p})
    if not steps:
        printer(f"  {label}\n  没有可用的指标。")
        return []
    n = steps[-1]
    printer(f"  {label}\n  共 {len(steps)} 轮有记录，最后一轮是第 {n} 轮")
    keys = sorted(k for k in series if not k.startswith("_") and re.search(keys_re, k) and len(series[k]) >= 10)
    if len(keys) > max_keys:
        printer(f"  匹配到 {len(keys)} 个指标，只打印前 {max_keys} 个；用 --keys 缩小范围，--list 看全部。")
        keys = keys[:max_keys]
    w = max([len(k) for k in keys] + [10])
    printer(f"  {'指标'.ljust(w)}  {'0-5%':>10} {'20-30%':>10} {'45-55%':>10} {'70-80%':>10} {'90-100%':>10}   最后一段相对 70-80% 的变化")
    for k in keys:
        m = window_means(series[k], n)
        ref = m[3]
        chg = "" if ref != ref or m[4] != m[4] or abs(ref) < 1e-12 else f"{100 * (m[4] - ref) / abs(ref):+.1f}%"
        printer(f"  {k.ljust(w)}  " + " ".join(f"{x:10.4g}" for x in m) + f"   {chg}")
    return keys


def write_csv(path, series, keys, rows=400):
    steps = sorted({s for k in keys for s in series[k]})
    if not steps:
        return None
    block = max(1, -(-len(steps) // rows))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["iteration"] + keys)
        for i in range(0, len(steps), block):
            chunk = steps[i:i + block]
            row = [chunk[len(chunk) // 2]]
            for k in keys:
                v = [series[k][s] for s in chunk if s in series[k] and series[k][s] == series[k][s]]
                row.append(f"{sum(v) / len(v):.6g}" if v else "")
            w.writerow(row)
    return path


def main(argv=None, printer=print):
    ap = argparse.ArgumentParser()
    ap.add_argument("root", help="在哪个目录下面找训练记录（例如 ~/active-adaptation）")
    ap.add_argument("--runs", type=int, default=3, help="看最近几次记录（三个训练阶段各是一次）")
    ap.add_argument("--keys", default=DEFAULT_KEYS, help="打印哪些指标（正则表达式）")
    ap.add_argument("--list", action="store_true", help="只列出每次记录里有哪些指标")
    ap.add_argument("--out", default="training_curves", help="csv 存到哪个目录")
    a = ap.parse_args(argv)
    root = os.path.abspath(os.path.expanduser(a.root))
    sources = find_sources(root)
    if not sources:
        printer(f"在 {root} 下面没有找到训练记录（run-*.wandb 或 metrics.jsonl）。")
        return []
    printer(f"在 {root} 下面找到 {len(sources)} 份训练记录，看最近的 {min(a.runs, len(sources))} 份（按时间从早到晚）：")
    done = []
    for path in sources[-a.runs:]:
        when = time.strftime("%m-%d %H:%M", time.localtime(os.path.getmtime(path)))
        printer("=" * 100)
        printer(f"{os.path.relpath(path, root)}   最后写入 {when}   {os.path.getsize(path) / 1e6:.1f} MB")
        label, series = read_jsonl(path) if path.endswith(".jsonl") else read_wandb(path)
        if a.list:
            printer(f"  {label}")
            for k in sorted(series):
                printer(f"    {k}  ({len(series[k])} 轮)")
            continue
        keys = summarize(label, series, a.keys, printer)
        if keys:
            os.makedirs(a.out, exist_ok=True)
            name = re.sub(r"[^A-Za-z0-9._-]+", "_", os.path.basename(os.path.dirname(path)) or "run") + ".csv"
            out = write_csv(os.path.join(a.out, name), series, keys)
            printer(f"  曲线已存到 {out}")
            done.append((path, keys, out))
    return done


if __name__ == "__main__":
    main()
