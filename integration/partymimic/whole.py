#!/usr/bin/env python3
"""整体版（T14，v2：取脚和手腕用显存里的下标，v1 用列表，显卡录制采集流程时会报错）：一份真机参数表 + 一张评分表，代替一项一项往上加。打在已经打过 improve.py v2、lag_aware.py v1、leg_clear.py v1、motor_model.py v1、foot_work.py v1 的 PartyMimic 拷贝上；不给新开关时行为和 T11 的代码逐位相同。

    python3 integration/partymimic/whole.py <打过前五个改动的拷贝>

    --robot_file robot/g1.json     电机、摩擦、滞后都从真机参数表抽（pico2g1/robot_file.py），代替 --dr_kp、--dr_kd、--motor_*、--act_lag_env 里手写的范围
    --card robot/card.json         十项评分，每项是“比参考差多少”；加权后按比例扣掉跟踪得分，合计最多扣八成，不会变负（为什么不直接减，见 foot_work.py）
    --card_ref ref.json            目标 = 上一版（T11）在同一个训练场里的成绩 × 几成。先用 --card_only ref.json --card_ckpt T11.pt 量一次
    --card_auto 1                  自动调权重：没达标的加大，达标的放松（拉格朗日乘子的做法）；0 = 权重一直不变，作对照
自动调权重的规矩（评分表里的“调权重”）：
    开头 10% 的迭代，扣分从一成慢慢加到全额：还不会走的时候不挑剔
    15% 到 75% 之间每 20 次迭代调一次，一次最多变 3%；之后不再动，让策略和价值网络收敛
    摔得比 T11 多 25% 以上时，这一次所有权重只减不加：先保不摔
    扣分平均超过跟踪得分的 35% 时，按比例全部缩小：跟得上始终是第一位
评测的分数不变（w_contact = 0 时不算）。踩地、抬脚两项的公式和 foot_work.py 相同。
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CARD = '''"""--card: one score card for walking quality, tracking and wear, as a share taken off the tracking reward (never negative),
with weights that follow the targets (a projected dual ascent on "metric <= target")."""

from __future__ import annotations

import json
import math

import torch

from . import footwork
from .rotations import mv3, yaw_mat

ITEMS = ("lift", "steady", "land", "sway", "width", "hand", "foot", "torque", "smooth", "legs")
CAP = 0.8


def sat(x):
    """0 at 0, slope 1, 2 at infinity: a large miss still has a gradient (a clamp has none)."""
    return 2 * (1 - torch.exp(-x / 2))


def parts(mdp, S, f, a, a_prev, B, M):
    """B, M: the robot's / the reference's tracked bodies (p, R, v, w). Costs (..., 9) with 1 = plainly bad, and each item's
    metric as (sum, count) over the feet / samples it is defined on, (..., 9) each."""
    m = mdp.motion
    p, R, _, _, q, qd = S
    bp, bR, bv, bw = B
    mbp, mbR, mbv, mbw = M
    # device indices, not lists: a list is copied to the GPU at every call, which a CUDA graph capture refuses
    at = lambda x, I, d=-2: x.index_select(d, I)  # noqa: E731
    F, W = mdp.card_feet, mdp.card_wrists
    fp, fv, fw, rfp, rfv, rfw = (at(x, F) for x in (bp, bv, bw, mbp, mbv, mbw))
    rp, rR = m.root_p[f], m.root_R[f]
    up = (rR[..., 2, 2] > 0.8).float()
    one = torch.ones_like(up)
    hz = footwork.height(fp, at(bR, F, -3), mdp.sole[0], mdp.sole[1])
    hr, down = m.sole_h[f], m.ref_contact[f]
    # lift: the sole below the reference's (+ up to 1 cm) while the reference foot is in the air, any height (kicks reach
    # 40 cm); 1 = 2 cm short on a step, a fifth short on a kick. Metric: % of the reference's height that is missing
    air = (hr > 0.008).float()
    lift = (air * sat(torch.relu(hr + 0.01 * ((hr - 0.01) / 0.02).clamp(0.0, 1.0) - hz) / (0.2 * hr).clamp(min=0.02))).mean(-1)
    lift_m = 100 * (air * torch.relu(hr - hz)).sum(-1)
    # steady: stance feet that rock or slip against the reference's
    k = 1 - torch.exp(-((fw - rfw) ** 2).sum(-1) - ((fv - rfv) ** 2).sum(-1) / 0.2**2)
    # land: a foot near the ground coming down faster than the reference's
    near = (1 - hz / 0.03).clamp(0.0, 1.0)
    hit = (torch.relu(-fv[..., 2]) - torch.relu(-rfv[..., 2]) - 0.1).clamp(min=0.0) / 0.3
    hit = near * sat(hit)
    # sway: angle between the robot's and the reference's gravity directions (heading does not count)
    g, gr = R[..., 2, :], rR[..., 2, :]
    ang = torch.atan2((torch.linalg.cross(g, gr) ** 2).sum(-1).add(1e-8).sqrt(), (g * gr).sum(-1)) * (180 / math.pi)
    sway = up * sat(torch.relu(ang - 1.0) / 4.0)
    # width: distance between the feet across the heading, narrower than the reference's
    lat = lambda x, H: ((x[..., 0, :] - x[..., 1, :]) * H[..., :, 1]).sum(-1)  # noqa: E731
    dw = lat(fp, yaw_mat(R)) - lat(rfp, yaw_mat(rR))
    width = up * sat(torch.relu(-dw - 0.01) / 0.03)
    # hand, foot: position errors in the pelvis frames
    Rt, rRt = R.transpose(-1, -2).unsqueeze(-3), rR.transpose(-1, -2).unsqueeze(-3)
    e = lambda I: (mv3(Rt, at(bp, I) - p.unsqueeze(-2)) - mv3(rRt, at(mbp, I) - rp.unsqueeze(-2))).pow(2).sum(-1).add(1e-10).sqrt()  # noqa: E731
    eh, ef = e(W), e(F)
    hand = sat(torch.relu(eh - 0.015) / 0.03).mean(-1)
    foot = sat(torch.relu(ef - 0.02) / 0.03).mean(-1)
    # torque: the joint drives near their limit (nominal gains)
    tau = mdp.card_kp * (mdp.default_q + mdp.alpha * a - q) - mdp.card_kd * qd
    torque = (torch.relu(tau.abs() / mdp.card_lim - 0.7) / 0.3).sum(-1)
    # smooth: setpoint change beyond the reference's motion, all joints
    x = mdp.alpha * (a - a_prev) - m.qd[f] * mdp.card_dt
    rate = (x**2).mean(-1).add(1e-10).sqrt()
    cost = torch.stack((lift, (down * k).mean(-1), hit.mean(-1), sway, width, hand, foot, sat(torque), sat(rate / 0.1)), -1)
    num = torch.stack((lift_m, (down * k).sum(-1), hit.sum(-1), up * ang, up * dw.abs() * 100, 1000 * eh.mean(-1), 1000 * ef.mean(-1),
                       torque, rate * (180 / math.pi)), -1)  # fmt: skip
    den = torch.stack(((air * hr).sum(-1), down.sum(-1), near.sum(-1), up, up, one, one, one, one), -1)
    return cost, num, den


class Card:
    """The weights (mdp.card_w, in place: the captured update graphs read that tensor), the running metrics and the targets."""

    def __init__(self, path, mdp, env, leg, args, dt):
        c = json.load(open(path, encoding="utf-8"))
        assert c["\\u683c\\u5f0f"] == 1
        self.cfg, self.rule = [c["\\u8bad\\u7ec3"][k] for k in ITEMS], c["\\u8c03\\u6743\\u91cd"]
        dev, J = env.device, mdp.num_j
        self.mdp, self.leg, self.auto, self.total = mdp, leg, bool(args.card_auto), args.iterations
        t = lambda k: torch.tensor([x[k] for x in self.cfg], dtype=torch.float32)  # noqa: E731
        self.w, self.lo, self.hi, self.goal, self.floor = t("w"), t("lo"), t("hi"), t("goal"), t("floor")
        mdp.card_w = self.w.to(dev).clone()
        mdp.card_on = torch.tensor(self.rule["ramp"], device=dev)
        mdp.card_dt = dt
        mdp.card_feet, mdp.card_wrists = (torch.tensor(i, dtype=torch.long, device=dev) for i in (mdp.feet, mdp.wrists))
        gain, bias, lim = (env.sim.get_default_field(k) for k in ("actuator_gainprm", "actuator_biasprm", "actuator_forcerange"))
        for k in ("card_kp", "card_kd", "card_lim"):
            setattr(mdp, k, torch.zeros(J, device=dev))
        for act in env.robot.actuators:
            u, j = act.global_ctrl_ids, act.target_ids
            mdp.card_kp[j], mdp.card_kd[j], mdp.card_lim[j] = gain[u, 0], -bias[u, 2], lim[u, 1]
        assert bool((mdp.card_kp > 0).all() and (mdp.card_kd > 0).all() and (mdp.card_lim > 0).all())
        self.acc = torch.zeros(2, len(ITEMS) + 3 + 9, device=dev)  # + falls, share taken off, share at its cap, mean costs
        self.ema = self.target = self.falls = None
        if args.card_ref:
            r = json.load(open(args.card_ref))
            self.target = torch.maximum(self.goal * torch.tensor([r["v"][k] for k in ITEMS]), self.floor)
            self.fall_ref = float(r["fall"])
        mdp.cfg.card = True

    def observe(self, S1, f1, a, a_prev, term):
        """One collection step (inside its captured graph): the states reached, against their reference frames."""
        mdp = self.mdp
        B, M = mdp.kin.forward(*S1), mdp.motion.bodies(f1)
        cost, num, den = parts(mdp, S1, f1, a, a_prev, B, M)
        share = mdp.card_on * (cost * mdp.card_w[:9]).sum(-1)
        n = torch.full((), float(len(share)), device=share.device)
        extra = torch.stack((100 * (self.leg.gap(S1[4]) < 0.003).float().sum(), 1000 * term.float().sum(), share.clamp(max=CAP).sum(),
                             (share > CAP).float().sum()))  # fmt: skip
        self.acc[0] += torch.cat((num.sum(0), extra, cost.sum(0)))
        self.acc[1] += torch.cat((den.sum(0), n.expand(4 + 9)))

    def read(self):
        v = (self.acc[0] / self.acc[1].clamp(min=1e-6)).cpu()
        self.acc.zero_()
        return v

    def tick(self, it):
        """Host side, every ``every`` iterations: running metrics, ramp, weights. Returns the row for card_log.csv or None."""
        u = self.rule
        if (it + 1) % u["every"]:
            return None
        v, x = self.read(), (it + 1) / self.total
        self.ema = v if self.ema is None else 0.8 * self.ema + 0.2 * v
        self.mdp.card_on.fill_(min(1.0, u["ramp"] + (1 - u["ramp"]) * x / u["ramp"]))
        m, fall, share = self.ema[: len(ITEMS)], float(self.ema[len(ITEMS)]), float(self.ema[len(ITEMS) + 1])
        if self.auto and self.target is not None and u["start"] <= x <= u["stop"]:
            d = u["rate"] * (m / self.target - 1).clamp(-1.0, 1.0)
            if fall > u["fall"] * self.fall_ref + 0.05:
                d = d.clamp(max=0.0) - 0.5 * u["rate"]
                d[-1] = 0.0
            w = self.w * torch.exp(d)
            if share > u["budget"]:
                w[:9] *= max(1 - u["rate"], u["budget"] / share)
            self.w = torch.minimum(torch.maximum(w, self.lo), self.hi)
            self.mdp.card_w.copy_(self.w.to(self.mdp.card_w.device))
        return [it + 1] + m.tolist() + [fall, share, float(self.ema[len(ITEMS) + 2])] + self.w.tolist()

    def line(self):
        t = self.target if self.target is not None else torch.full((len(ITEMS),), float("nan"))
        s = " ".join(f"{k} {a:.3g}/{b:.3g} w{w:.2f}" for k, a, b, w in zip(ITEMS, self.ema.tolist(), t.tolist(), self.w.tolist()))
        return f" | card {s} fall {float(self.ema[len(ITEMS)]):.3f} share {float(self.ema[len(ITEMS) + 1]):.3f}"


HEAD = ["iteration", *ITEMS, "fall_per_1000", "share", "capped", *("w_" + k for k in ITEMS)]
'''
BOT = '''

# --robot_file: every motor number from the robot's own file (partymimic.realbot = pico2g1/robot_file.py)
FILE = None


def use_file(args, names):
    """Set the ranges from the file; called right after the arguments are read, before the robot is built."""
    global FILE
    from . import realbot

    for k in ("dr_kp", "dr_kd", "motor_tau", "motor_dry", "motor_strength"):
        assert not getattr(args, k), f"--robot_file replaces --{k}"
    m = realbot.load(args.robot_file, names)
    p = realbot.plan(m)
    FILE = (m, p, realbot.bounds(m, p))
    r = lambda x, k=1.0: ",".join(f"{v / k:g}" for v in x)  # noqa: E731
    args.act_lag_env, args.dr_kp, args.dr_kd = r(p["lag"], 5.0), "1,1", "1,1"
    args.motor_tau, args.motor_strength = r(p["tau"]), "1,1"
    print(f"--robot_file {args.robot_file}: {m['walks']} walking / {m['hung']} hanging recordings; hips and knees give "
          f"{m['effort'][m['group'] == 0].mean():.2f} of the reported torque, lag {m['lag_ms']:g} ms; drawn from s = {p['s']}, "
          f"lag {p['lag']} ms, kp +-{p['kp']:g}, kd +-{p['kd']:g}", flush=True)


def gain_norm(kind, old):
    return old if FILE is None else tuple(x.tolist() for x in FILE[2][kind])


def from_file(sim, env, xi, layout, dof_ids):
    """After mjlab's terms (scale 1 here) and startup: the drawn robots, all envs at once; xi's kp, kd are read back later."""
    import numpy as np

    from . import realbot

    n, dev = env.num_envs, env.device
    seed = int(torch.randint(0, 2**31 - 1, (1,), device=dev))
    d = {k: torch.tensor(v, dtype=torch.float32, device=dev) for k, v in realbot.draw(FILE[0], n, np.random.default_rng(seed), FILE[1]).items()}
    for act in env.robot.actuators:
        i, j = act.global_ctrl_ids, act.target_ids
        sim.model.actuator_gainprm[:, i, 0] *= d["kp"][:, j]
        sim.model.actuator_biasprm[:, i, 1] *= d["kp"][:, j]
        sim.model.actuator_biasprm[:, i, 2] *= d["kd"][:, j]
        sim.model.actuator_forcerange[:, i] *= d["effort"][:, j].unsqueeze(-1)
    sim.model.dof_frictionloss[:, dof_ids] = d["dry"]
    xi[:, layout.slices["motor_dry"]] = d["dry"]
'''
SIM = [('    add("motor_dry", [mid(DRY)] * J, [half(DRY)] * J)\n', '''    if FILE is not None:
        add("motor_dry", *(x.tolist() for x in FILE[2]["dry"]))
    else:
        add("motor_dry", [mid(DRY)] * J, [half(DRY)] * J)
''')]
DR = [('            add("kp", [1.0] * J, [0.2] * J)\n            add("kd", [1.0] * J, [0.5] * J)\n', '''            add("kp", *motorsim.gain_norm("kp", ([1.0] * J, [0.2] * J)))
            add("kd", *motorsim.gain_norm("kd", ([1.0] * J, [0.5] * J)))
'''),
      ('''            func(env, env_ids, asset_cfg=cfg, **params)
        if self.recompute > RecomputeLevel.none:
''', '''            func(env, env_ids, asset_cfg=cfg, **params)
        if motorsim.FILE is not None:
            assert n == env.num_envs, "--robot_file is drawn once per env"
            motorsim.from_file(sim, env, xi, L, self.dof_ids)
        if self.recompute > RecomputeLevel.none:
''')]
MDP = [('''    contact_floor: bool = False
''', '''    card: bool = False
    """--card: scorecard.parts, weighted by card_w x card_on, as a share taken off the tracking reward (set by scorecard.Card)."""
    contact_floor: bool = False
'''),
       ('''                r = r - r_track * CONTROL_DT * share.clamp(max=0.8)
''', '''                r = r - r_track * CONTROL_DT * share.clamp(max=0.8)
            if c.card:
                cost, _, _ = scorecard.parts(self, S, f, a, a_prev, (bp, bR, bv, bw), (mbp, mbR, mbv, mbw))
                share = self.card_on * (cost * self.card_w[:9]).sum(-1)
                r = r - r_track * CONTROL_DT * share.clamp(max=scorecard.CAP)
''')]
TRAIN = [('''args = parser.parse_args()
''', '''parser.add_argument("--robot_file", type=str, default="", help="the robot's measured motors, friction and lag (robot/g1.json)")
parser.add_argument("--card", type=str, default="", help="score card (robot/card.json): the training costs and their weights")
parser.add_argument("--card_ref", type=str, default="", help="--card: metrics of the reference policy (from --card_only), for the targets")
parser.add_argument("--card_auto", type=int, default=1, help="--card: 1 = the weights follow the targets, 0 = fixed")
parser.add_argument("--card_only", type=str, default="", help="--card: only measure --card_ckpt in this training setup, write the metrics here")
parser.add_argument("--card_ckpt", type=str, default="", help="the policy --card_only measures")
args = parser.parse_args()
'''),
         ('''_dr = {}
if args.dr_kp:
''', '''if args.robot_file:  # sets --act_lag_env, --dr_kp, --dr_kd, --motor_*
    from partymimic import motorsim

    motorsim.use_file(args, robot.joint_names)
_dr = {}
if args.dr_kp:
'''),
         ('''if args.foot_lift > 0:
    from partymimic import footwork
''', '''if args.card and not args.foot_lift:
    from partymimic import footwork

    assert FEET and args.contact_reward > 0 and args.leg_clear > 0 and not args.terrain and not args.pipeline, "--card"
    mdp.sole = footwork.sole_points(robot, dev)
    footwork.set_floor(motion, FEET, *mdp.sole)
if args.foot_lift > 0:
    from partymimic import footwork
'''),
         ('''        return r - LEG.cost(S[4]), d
''', '''        return r - (LEG.cost(S[4]) if CARD is None else LEG.cost(S[4]) * mdp.card_w[9]), d
'''),
         ('''LEG = None
if args.leg_clear > 0:
''', '''LEG = None
CARD = None  # --card, once the simulator exists
if args.leg_clear > 0:
'''),
         ('''    if ALLOC is not None:
        ALLOC.observe(out["f"], out["r"], out["term"])
''', '''    if ALLOC is not None:
        ALLOC.observe(out["f"], out["r"], out["term"])
    if CARD is not None:
        CARD.observe(S1, out["f"] + 1, out["a"], out["a_prev"], out["term"])
'''),
         ('''stats = {"r": [], "ep_len": [], "ep_ret": [], "term": [], "done": []}
collect(args.warmup_steps, stats)''', '''stats = {"r": [], "ep_len": [], "ep_ret": [], "term": [], "done": []}
if args.card:
    from partymimic import scorecard

    CARD = scorecard.Card(args.card, mdp, env, LEG, args, CONTROL_DT)
    if args.card_only:  # the reference policy in this very setup: same library, same robots, same resets
        pi.load_state_dict(torch.load(args.card_ckpt, map_location=dev, weights_only=True)["pi"])
        mdp.card_on.fill_(1.0)
        collect(150, stats)
        CARD.read()
        collect(600, stats)
        _v = CARD.read().tolist()
        json.dump({"v": dict(zip(scorecard.ITEMS, _v)), "fall": _v[10], "share": _v[11], "capped": _v[12],
                   "cost": dict(zip(scorecard.ITEMS, _v[13:])), "ckpt": args.card_ckpt},
                  open(args.card_only, "w"), indent=1)  # fmt: skip
        print("--card_only: " + ", ".join(f"{k} {x:.4g}" for k, x in zip(scorecard.HEAD[1:14], _v)), flush=True)
        os._exit(0)
    assert CARD.target is not None or not args.card_auto, "--card_auto needs --card_ref"
    card_f = open(os.path.join(args.log_dir, "card_log.csv"), "a")
    if start_it == 0:
        card_f.write(",".join(scorecard.HEAD) + "\\n")
    elif RESUME_CTRL is not None and "card" in RESUME_CTRL:
        CARD.w = RESUME_CTRL["card"].cpu()
        mdp.card_w.copy_(CARD.w.to(dev))
    print(f"--card {args.card}: weights " + " ".join(f"{k} {w:g}" for k, w in zip(scorecard.ITEMS, CARD.w.tolist()))
          + (" | targets " + " ".join(f"{k} {t:.3g}" for k, t in zip(scorecard.ITEMS, CARD.target.tolist())) if CARD.target is not None else "")
          + (" | weights follow the targets" if args.card_auto else " | fixed weights"), flush=True)
collect(args.warmup_steps, stats)'''),
         ('''    agg["wm"].append(l), agg["wm8"].append(e8)
''', '''    agg["wm"].append(l), agg["wm8"].append(e8)
    if CARD is not None and (_row := CARD.tick(it)) is not None:
        card_f.write(",".join(f"{x:.6g}" for x in _row) + "\\n")
        card_f.flush()
'''),
         ('''              + (" | feet sim short {:.2f} cm steady {:.3f}".format(*foot_diag()) if args.foot_lift > 0 else "")
''', '''              + (" | feet sim short {:.2f} cm steady {:.3f}".format(*foot_diag()) if args.foot_lift > 0 else "")
              + (CARD.line() if CARD is not None and CARD.ema is not None else "")
'''),
         ('''        if ALLOC is not None:
            ck["ctrl"]["alloc"] = ALLOC.state_dict()
''', '''        if ALLOC is not None:
            ck["ctrl"]["alloc"] = ALLOC.state_dict()
        if CARD is not None:
            ck["ctrl"]["card"] = CARD.w.clone()
''')]
MARK = "whole.py v2"


def apply(root):
    src = os.path.join(root, "src", "partymimic"); mark = os.path.join(root, ".whole"); base = os.path.join(root, ".foot_work")
    if os.path.exists(mark):
        if open(mark).read().strip() == MARK:
            return False
        raise SystemExit(f"!! {root} 打过另一版改动：换一份干净的拷贝")
    if not os.path.exists(base) or "v1" not in open(base).read():
        raise SystemExit(f"!! {root} 还没有打 foot_work.py v1")
    done = {"scorecard.py": CARD, "realbot.py": open(os.path.join(HERE, "..", "..", "pico2g1", "robot_file.py"), encoding="utf-8").read()}
    for f, R in (("motorsim.py", SIM), ("dr.py", DR), ("mdp.py", MDP), ("train.py", TRAIN)):
        s = open(os.path.join(src, f), encoding="utf-8").read()
        for a, b in R:
            if s.count(a) != 1:
                raise SystemExit(f"!! {f} 和预期的版本不同（{a.strip()[:60]} 出现 {s.count(a)} 次）")
            s = s.replace(a, b)
        done[f] = s + (BOT if f == "motorsim.py" else "")
    s = done["mdp.py"]; a = re.findall(r"^from \. import (.*)$", s, re.M)
    if len(a) != 1:
        raise SystemExit("!! mdp.py 的 import 和预期的版本不同")
    done["mdp.py"] = s.replace(f"from . import {a[0]}\n", "from . import " + ", ".join(sorted([x.strip() for x in a[0].split(",")] + ["scorecard"])) + "\n")
    s = done["train.py"]
    if not re.search(r"^import json$", s, re.M):
        done["train.py"] = s.replace("import os\n", "import json\nimport os\n", 1) if re.search(r"^import os$", s, re.M) else sys.exit("!! train.py 没有 import os")
    for name, x in done.items():
        compile(x, name, "exec")
    for name, x in done.items():
        open(os.path.join(src, name), "w", encoding="utf-8").write(x)
    open(mark, "w").write(MARK + "\n"); return True


if __name__ == "__main__":
    print("改好了" if apply(sys.argv[1]) else "已经改过")
