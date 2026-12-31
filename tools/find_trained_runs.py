#!/usr/bin/env python3
"""找出 train_sequential.py 训练完的结果，并给出评估它们的命令。只依赖 Python 标准库，在训练服务器上运行。

    python find_trained_runs.py ~/active-adaptation            # 在这个目录下面找所有训练结果
    python find_trained_runs.py ~/active-adaptation --motion g1/lafan_hf    # 换一个动作集评估（这个名字的配置文件必须在服务器上能读到数据）

不加 --motion 时，评估用的动作集和训练时相同，这是最稳妥的：训练能读到的数据，评估一定也能读到。

对每一次训练打印：三个阶段各自有没有训练完（有没有 checkpoint_latest.pt）、学生用的是哪个窗口配置，以及一条可以直接运行的评估命令。
评估命令是从最后一个阶段保存的启动参数（.hydra/overrides.yaml）拼出来的，所以观测配置和训练时一致。
"""
import argparse
import os
import time

DROP = ("total_iters", "algo.train_every", "hydra.", "wandb.", "checkpoint_path", "checkpoint_interval", "upload_interval", "task.num_envs", "export_policy")


def read_overrides(stage_dir):
    path = os.path.join(stage_dir, ".hydra", "overrides.yaml")
    if not os.path.exists(path):
        return None
    out = []
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if line.startswith("- "):
            v = line[2:].strip()
            if len(v) >= 2 and v[0] == v[-1] and v[0] in "'\"":
                v = v[1:-1]
            out.append(v)
    return out


def student_window(overrides):
    """从 +task/patches=[...] 里看学生用的是哪个窗口配置。"""
    for o in overrides or []:
        if o.replace("+", "").startswith("task/patches="):
            names = o.split("=", 1)[1].strip("[]").split(",")
            tag = [n for n in names if n.startswith(("student_", "lead_"))]
            return ",".join(tag) if tag else "原版窗口（80 ms）"
    return "?"


def eval_command(stage_dir, overrides, motion, num_envs, steps):
    keep = [o for o in overrides if not o.lstrip("+").startswith(DROP)]
    if motion:
        keep = [o for o in keep if not o.startswith("task/motion=")] + [f"task/motion={motion}"]
    ckpt = os.path.join(stage_dir, "checkpoint_latest.pt")
    out_json = os.path.join(os.path.dirname(os.path.dirname(stage_dir)), "eval_summary.json")
    parts = ["uv run --project venv/mjlab projects/mimic-lite/scripts/eval.py"] + [f"'{o}'" if any(c in o for c in "[],") else o for o in keep]
    parts += [f"task.num_envs={num_envs}", f"eval_steps={steps}", f"checkpoint_path={ckpt}", f"eval_summary_output={out_json}"]
    return " \\\n    ".join(parts), out_json


def main(argv=None, printer=print):
    ap = argparse.ArgumentParser()
    ap.add_argument("root", help="在哪个目录下面找（例如 ~/active-adaptation）")
    ap.add_argument("--motion", default=None, help="评估用的动作集，例如 g1/lafan；不给就用训练时的")
    ap.add_argument("--num_envs", type=int, default=512)
    ap.add_argument("--steps", type=int, default=1000)
    a = ap.parse_args(argv)
    root = os.path.abspath(os.path.expanduser(a.root))
    runs = []
    skip = {".git", "venv", ".venv", "node_modules", "wandb", "site-packages", "__pycache__", "hub", "datasets"}
    for d, sub, _ in os.walk(root):
        if os.path.basename(d) == "stages" and any(s[:2].isdigit() for s in sub):
            runs.append(d)
            sub[:] = []
        else:
            sub[:] = [x for x in sub if x not in skip]     # 这些目录里不会有训练结果，跳过以免找得很慢
    if not runs:
        printer(f"在 {root} 下面没有找到 train_sequential 的输出（找的是名为 stages 的目录，里面有 01-…、02-…、03-…）。\n"
                "训练是在哪个目录下启动的，就在那个目录的 outputs/<日期>/<时间>-train-sequential/ 里。")
        return []
    found = []
    for d in sorted(runs, key=os.path.getmtime):
        stages = sorted(s for s in os.listdir(d) if s[:2].isdigit())
        printer("=" * 100)
        printer(f"训练目录：{os.path.dirname(d)}")
        last_done = None
        for s in stages:
            sd = os.path.join(d, s)
            ck = os.path.join(sd, "checkpoint_latest.pt")
            done = os.path.exists(ck)
            when = time.strftime("%m-%d %H:%M", time.localtime(os.path.getmtime(ck))) if done else "—"
            printer(f"  {s:16s} {'已有检查点 ' + when if done else '没有检查点（没训练完，或者没跑到）'}")
            if done:
                last_done = sd
        ov = read_overrides(os.path.join(d, stages[-1]))
        printer(f"  学生的窗口配置：{student_window(ov)}")
        trained_on = next((o.split("=", 1)[1] for o in (ov or []) if o.lstrip("+").startswith("task/motion=")), None)
        printer(f"  训练用的动作集：{trained_on or '启动参数里没有指定（用的是 cfg/task/motion/<机器人>/default.yaml）'}")
        if a.motion and a.motion != trained_on:
            printer(f"  注意：评估命令里的动作集按 --motion 换成了 {a.motion}，和训练时不同；这个配置指向的数据如果不在服务器上，评估会报找不到文件。")
        # 阶段目录是跑到哪个阶段才建到哪个，所以“最后一个目录有检查点”不等于训练跑完了：要有 finetune 阶段才算。
        has_final = any("finetune" in s for s in stages)
        complete = last_done is not None and os.path.basename(last_done) == stages[-1] and has_final
        if not complete and last_done is not None and not has_final:
            printer(f"  只跑到 {stages[-1]} 这个阶段，没有 finetune 阶段：多半是试跑或中途停了，不能当成训练完的模型评估。")
        elif not complete:
            printer("  最后一个阶段没有检查点，这次训练没有跑完，不能评估。")
        elif ov is None:
            printer("  找不到最后一个阶段的启动参数（.hydra/overrides.yaml），需要手工写评估命令。")
        else:
            cmd, out_json = eval_command(last_done, ov, a.motion, a.num_envs, a.steps)
            printer("  评估命令（在启动训练的那个目录下运行）：\n")
            printer("    " + cmd + "\n")
            printer(f"  跑完后结果在：{out_json}")
            found.append((os.path.dirname(d), cmd, out_json))
    return found


if __name__ == "__main__":
    main()
