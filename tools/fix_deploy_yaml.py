"""导出部署配置之后跑一次：让 sim2real 的缓冲区只等学生真正用到的那几帧。

    python tools/fix_deploy_yaml.py policy-xxxx.yaml            # 写出 policy-xxxx-deploy.yaml，原文件不动

为什么需要：MimicLite 的 play.py 导出时把 motion.future_steps 写成“教师的窗口”（训练配置里带 teacher_future_t16 时
最远到 +16 步）。sim2real 的缓冲区延迟 = motion.future_steps 里最大的一步 × 20 ms + 容错，于是学生明明只看到 +3，
部署时却要等 320 ms。本工具做两件事：
  1. motion.future_steps 改成“各观测项实际用到的步”的并集（学生是 [-8,-4,-2,0,1,2,3] 时延迟就是 60 ms + 容错）；
  2. 训练时“模拟迟到”的观测项（late_ 前缀）改回 sim2real 认识的原名——部署时迟到是真实发生的，观测项本身不变。
策略网络和其余配置一概不动。
"""
import argparse
import sys
from pathlib import Path

import yaml

LATE = {"late_ref_joint_pos_future": "ref_joint_pos_future", "late_ref_root_ori_future_b": "ref_root_ori_future_b",
        "late_ref_body_pos_future_local": "ref_body_pos_future_local"}


def fix(cfg: dict, dt_s: float = 0.02):
    """返回 (新配置, 说明文字的列表)。输入不被修改。"""
    cfg = yaml.safe_load(yaml.safe_dump(cfg, sort_keys=False))          # 深拷贝
    notes, used = [], set()
    for group, items in (cfg.get("observation") or {}).items():
        if not isinstance(items, dict):
            continue
        for name, term in items.items():
            if not isinstance(term, dict):
                continue
            target = str(term.get("_target_", name))
            head, _, tail = target.rpartition(".")
            if tail in LATE:
                term["_target_"] = (head + "." if head else "") + LATE[tail]
                notes.append(f"observation.{group}.{name}: {target} -> {term['_target_']}")
            steps = term.get("future_steps")
            if isinstance(steps, int):
                steps = [steps]
            if isinstance(steps, list):
                used.update(int(s) for s in steps)
    motion = cfg.get("motion")
    if not isinstance(motion, dict) or "future_steps" not in motion:
        raise ValueError("配置里没有 motion.future_steps：这不是 MimicLite 导出的跟踪策略配置")
    old = [int(s) for s in motion["future_steps"]]
    if not used:
        raise ValueError("观测项里没有任何 future_steps，无法确定学生用到哪些步")
    used.add(0)                                                          # 当前帧总是需要
    missing = sorted(used - set(old))
    if missing:
        raise ValueError(f"观测项用到的步 {missing} 不在 motion.future_steps={old} 里")
    new = sorted(used)
    motion["future_steps"] = new
    notes.append(f"motion.future_steps: {old} -> {new}")
    notes.append(f"lookahead: {max(old) * dt_s * 1000:.0f} ms -> {max(new) * dt_s * 1000:.0f} ms (buffer delay = this + tolerance)")
    return cfg, notes


def main(argv=None, printer=print):
    ap = argparse.ArgumentParser()
    ap.add_argument("yaml_path"); ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    src = Path(a.yaml_path)
    out = Path(a.out) if a.out else src.with_name(src.stem + "-deploy" + src.suffix)
    if out.resolve() == src.resolve():
        sys.exit("输出不能覆盖原文件")
    cfg, notes = fix(yaml.safe_load(src.read_text(encoding="utf-8")))
    out.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    for n in notes:
        printer(n)
    printer(f"written: {out}")
    return out


if __name__ == "__main__":
    main()
