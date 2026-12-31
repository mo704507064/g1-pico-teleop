#!/usr/bin/env python3
"""电机滞后的训练方式改动，打在已经打过 improve.py v2 的 PartyMimic 拷贝上；不给 --act_lag_env 时行为和原来逐位相同。

    python3 integration/partymimic/lag_aware.py <打过 improve.py 的拷贝>

--act_lag_env 1,6：每个仿真机器人有自己固定的滞后，在 1–6 个物理小步（5–30 ms）里均匀抽；每拍再随机差不到 5 ms。
为什么要改：
1. 原版每一拍都重新抽 5–20 ms，而且学出来的动力学模型不知道这次抽到多少，只能学到平均值（约 12.5 ms）。策略是在这个模型里优化的，等于只为 12.5 ms 优化。
   真机的滞后基本固定。2026-12-28 在仿真里用固定滞后测 T7：举着双手快走，15 ms 以内 48 次摔 1 次，20 ms 时 36 次摔 20 次。
2. 现在滞后放进 xi（和摩擦、惯量一样，动力学模型和价值网络看得见，策略看不见，要从最近 10 拍的反应里自己判断）。
3. 原版最多只能晚一拍（20 ms）。超过 20 ms 时，这一拍的前几小步执行的是上上拍的指令，所以上上拍的动作也放进 xi，否则动力学模型猜不准。
"""
import os
import sys

NEW = '''"""--act_lag_env: a constant command lag per env, part of the sim context xi (seen by the world model and the critic, not
by the policy), together with a_{t-2}, which still drives the joints when the lag exceeds one control step."""

from __future__ import annotations

import torch

enabled = False
LO, HI = 1.0, 6.0  # physics substeps (5 ms)
LAG: slice | None = None
PREV2: slice | None = None


def substeps(xi: torch.Tensor, ep_step: torch.Tensor, dec: int) -> torch.Tensor:
    """(N, 1) whole substeps of lag of this control step: the env's lag, rounded up or down at random. An episode's first
    step has no earlier target, its second one only the previous target."""
    x = xi[:, LAG]
    n = torch.floor(x + torch.rand_like(x))
    e = ep_step.unsqueeze(-1)
    return torch.minimum(torch.where(e == 0, torch.zeros_like(n), n), torch.where(e == 1, dec, 2 * dec).to(n.dtype))


def with_prev2(xi: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
    return torch.cat((xi[..., : PREV2.start], a, xi[..., PREV2.stop :]), -1)
'''

DR = [("from . import grip, terrain\n", "from . import actlag, grip, terrain\n"),
      ('''        if terrain.enabled:  # raw boxes, last (terrain.with_scan replaces them by the height scan)
''', '''        if actlag.enabled:
            add("act_lag", [(actlag.LO + actlag.HI) / 2], [max((actlag.HI - actlag.LO) / 2, 1e-6)])
            add("a_prev2", [0.0] * J, [1.0] * J)
            actlag.LAG, actlag.PREV2 = self.slices["act_lag"], self.slices["a_prev2"]
        if terrain.enabled:  # raw boxes, last (terrain.with_scan replaces them by the height scan)
'''),
      ('''        if c.static and not self.eval_mode:
            self._params(xi, torch.arange(N, device=dev))
''', '''        if actlag.enabled and not self.eval_mode:
            xi[:, actlag.LAG] = torch.empty(N, 1, device=dev).uniform_(actlag.LO, actlag.HI)
        if c.static and not self.eval_mode:
            self._params(xi, torch.arange(N, device=dev))
'''),
      ('''        xi[:, sl] = torch.where(mask.unsqueeze(-1), new, xi[:, sl])
''', '''        xi[:, sl] = torch.where(mask.unsqueeze(-1), new, xi[:, sl])
        if actlag.enabled:
            xi[:, actlag.PREV2] = torch.where(mask.unsqueeze(-1), 0.0, xi[:, actlag.PREV2])
'''),
      ('''        if not c.static:
            self._params(xi, env_ids)
''', '''        if actlag.enabled:
            xi[env_ids, actlag.PREV2] = 0.0
        if not c.static:
            self._params(xi, env_ids)
''')]
ENV = [("from . import grip, terrain\n", "from . import actlag, grip, terrain\n"),
       ('''        self.prev_target = torch.zeros(self.N, self.J, device=dev)
''', '''        self.prev_target = torch.zeros(self.N, self.J, device=dev)
        self.prev2_target = torch.zeros(self.N, self.J, device=dev)  # --act_lag_env
'''),
       ('''        lagged = self.randomize and self.lag_hi > 0
        if lagged:
            lag = torch.randint''', '''        lagged = self.randomize and self.lag_hi > 0
        own = lagged and actlag.enabled
        if own:
            lag = actlag.substeps(xi, ep_step, DECIMATION)
        elif lagged:
            lag = torch.randint'''),
       ('''                self.robot.set_joint_position_target(torch.where(k < lag, self.prev_target, target))
''', '''                tgt = torch.where(k < lag, self.prev_target, target)
                self.robot.set_joint_position_target(torch.where(k < lag - DECIMATION, self.prev2_target, tgt) if own else tgt)
'''),
       ('''        if lagged:
            self.prev_target.copy_(target)
''', '''        if own:
            self.prev2_target.copy_(self.prev_target)
            self.xi[:, actlag.PREV2] = a_prev  # a_{t-2} of the next step (the reset of an ended episode clears it)
        if lagged:
            self.prev_target.copy_(target)
''')]
MIRROR = [('"grip", "terrain", "solref"', '"grip", "terrain", "act_lag", "a_prev2", "solref"'),
          ('''        if "payload" in self.xi_slices:  # left / right wrist
''', '''        if "a_prev2" in self.xi_slices:
            out[..., self.xi_slices["a_prev2"]] = self.joints(xi[..., self.xi_slices["a_prev2"]])
        if "payload" in self.xi_slices:  # left / right wrist
''')]
TRAIN = [('''parser.add_argument("--amp", type=str, default="bf16"''', '''parser.add_argument("--act_lag_env", type=str, default="",
                    help="lo,hi (physics substeps, up to 8): a constant command lag per env instead of --act_lag's draw per step; "
                         "the world model and the critic see it ('' = off)")
parser.add_argument("--amp", type=str, default="bf16"'''),
         ('''layout = XiLayout(robot, dev)
''', '''if args.act_lag_env:
    from partymimic import actlag

    actlag.LO, actlag.HI = (float(x) for x in args.act_lag_env.split(","))
    assert 0 <= actlag.LO <= actlag.HI <= 8 and not GRIP and args.act_lag != "0,0", args.act_lag_env
    actlag.enabled = True
    print(f"--act_lag_env {args.act_lag_env}: {5 * actlag.LO:.0f}-{5 * actlag.HI:.0f} ms, constant per env", flush=True)
layout = XiLayout(robot, dev)
'''),
         ('''    for t in range(HZ):
        Aps.append(a_prev)
        if GRIP:
''', '''    if args.act_lag_env:  # a_{t-2} follows the imagined actions
        ap2, XNs = xi[:, actlag.PREV2], []
    for t in range(HZ):
        Aps.append(a_prev)
        if args.act_lag_env:
            xi_n = normalize_xi(actlag.with_prev2(xi, ap2))
            XNs.append(xi_n)
            ap2 = a_prev
        if GRIP:
'''),
         ('''        xi_n = normalize_xi(grip_xi(xi, gst, gzh, gvz))
        XNs.append(xi_n)
    v_boot = V(''', '''        xi_n = normalize_xi(grip_xi(xi, gst, gzh, gvz))
        XNs.append(xi_n)
    if args.act_lag_env:
        xi_n = normalize_xi(actlag.with_prev2(xi, ap2))
        XNs.append(xi_n)
    v_boot = V('''),
         ('''    if GRIP:
        xi_n = torch.stack(XNs)  # (H + 1, B, D) for the critic fit; the start context for --sil
''', '''    if GRIP or args.act_lag_env:
        xi_n = torch.stack(XNs).detach()  # (H + 1, B, D) for the critic fit; the start context for --sil
''')]
MARK = "lag_aware.py v1"


def apply(root):
    src = os.path.join(root, "src", "partymimic"); mark = os.path.join(root, ".lag_aware"); base = os.path.join(root, ".improved")
    if os.path.exists(mark):
        if open(mark).read().strip() == MARK:
            return False
        raise SystemExit(f"!! {root} 打过另一版改动：换一份干净的拷贝")
    if not os.path.exists(base) or "v2" not in open(base).read():
        raise SystemExit(f"!! {root} 还没有打 improve.py v2")
    new = {"actlag.py": NEW}
    for name, L in (("dr.py", DR), ("env.py", ENV), ("mirror.py", MIRROR), ("train.py", TRAIN)):
        s = open(os.path.join(src, name), encoding="utf-8").read()
        for a, b in L:
            if s.count(a) != 1:
                raise SystemExit(f"!! {name} 和预期的版本不同（{a.strip()[:60]} 出现 {s.count(a)} 次）")
            s = s.replace(a, b)
        new[name] = s
    for name, s in new.items():
        compile(s, name, "exec"); open(os.path.join(src, name), "w", encoding="utf-8").write(s)
    open(mark, "w").write(MARK + "\n"); return True


if __name__ == "__main__":
    print("改好了" if apply(sys.argv[1]) else "已经改过")
