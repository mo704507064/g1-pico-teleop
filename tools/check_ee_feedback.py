"""核对“误差反馈只进动作网络”的补丁（integration/mimiclite/ee_feedback.patch，打在 future_head.patch 之后）。

和 check_future_head.py 一样：用 MimicLite 自己的 PPOROA 类、合成的观测数据，不需要仿真环境和显卡。

    python tools/check_ee_feedback.py --mimiclite_dir <打过两个补丁的 mimic-lite> --aa_dir <active-adaptation> [--base_dir <只打了 future_head 的 mimic-lite>]

检查项：
  1. 开关关闭（actor_extra_in_keys 为空）：和只打 future_head 补丁的代码训练结果逐位相同（要给 --base_dir）；
  2. 打开后：教师、学生动作网络的输入多了 feedback 的维度；学生编码器、教师编码器的输入不含它；
  3. 学生的潜变量对 feedback 的梯度恒为零；动作对 feedback 的梯度不为零；
  4. feedback 被归一化；三个阶段都能训练；部署用的策略需要 feedback 这个输入；
  5. 写错组名时给出明确的报错。
"""
import argparse, json, subprocess, sys, warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_future_head as C

D_FB = 108


def harness(mimiclite_dir, aa_dir):
    H = C.Harness(mimiclite_dir, aa_dir)
    from torchrl.data import Composite, Unbounded
    H.spec = Composite({**{k: H.spec[k] for k in H.spec.keys()}, "feedback": Unbounded((D_FB,))})
    base_obs = H.observations
    def observations(n, t, gen):
        o = base_obs(n, t, gen); o["feedback"] = H.torch.randn(n, t, D_FB, generator=gen); return o
    H.observations = observations
    return H


def digests(mimiclite_dir, aa_dir):
    H = harness(mimiclite_dir, aa_dir); out = {}
    for phase in ("train", "adapt", "finetune"):
        m = H.make(phase, future_coef=0.5); H.train(m, 3); out[phase] = H.digest(m)
    return out


def first_linear(module, torch):
    return next(m for m in module.modules() if isinstance(m, torch.nn.Linear)).in_features


def run_checks(mimiclite_dir, aa_dir, base_dir=None, printer=print):
    H = harness(mimiclite_dir, aa_dir); torch = H.torch; P = H.P
    assert "actor_extra_in_keys" in P.PPOConfig.__dataclass_fields__, "PPOConfig 里没有 actor_extra_in_keys：补丁没有打上"
    if base_dir:
        mine = digests(mimiclite_dir, aa_dir)
        cmd = [sys.executable, __file__, "--digests", "--mimiclite_dir", str(base_dir)] + (["--aa_dir", str(aa_dir)] if aa_dir else [])
        ref = json.loads(subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip().splitlines()[-1])
        assert mine == ref, f"开关关闭时和基准代码不一致：{mine} vs {ref}"
        printer("1. actor_extra_in_keys empty: parameters after 3 iterations are bit-identical to the code without this patch (train, adapt, finetune)")
    else:
        printer("1. skipped (no --base_dir)")
    d_short, d_long, lat = H.d_short, H.d_long, 64
    for phase in ("train", "adapt", "finetune"):
        m = H.make(phase, future_coef=0.5, actor_extra_in_keys=("feedback",)); infos = H.train(m, 2)
        act = m.actor_teacher if phase == "train" else m.actor_student
        enc = m.encoder_teacher if phase == "train" else m.encoder_student
        a_in, e_in = first_linear(act, torch), first_linear(enc, torch)
        want_e = (C.D_PRIV + C.D_OBS + d_long) if phase == "train" else (C.D_OBS + d_short)
        assert a_in == C.D_OBS + lat + D_FB, (phase, a_in)
        assert e_in == want_e, (phase, e_in, want_e)
        assert "feedback" in m.vecnorms, "feedback 没有被归一化"
        printer(f"2. {phase}: actor input {a_in} = policy {C.D_OBS} + latent {lat} + feedback {D_FB}; encoder input {e_in} has no feedback; training runs")
    m = H.make("adapt", future_coef=0.5, actor_extra_in_keys=("feedback",)); H.train(m, 1)
    gen = torch.Generator().manual_seed(7); obs = H.observations(32, 1, gen)
    fb = obs["feedback"].clone().requires_grad_(True); obs["feedback"] = fb
    td = H.TensorDict(obs, [32, 1])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        td = m.vecnorm(td); td = m.encoder_student(td)
        g_lat = torch.autograd.grad(td[P.PRIV_STUDENT_KEY].sum(), fb, allow_unused=True, retain_graph=True)[0]
        td = m.actor_student.module[0](td) if hasattr(m.actor_student, "module") else m.actor_student(td)
        g_act = torch.autograd.grad(td["loc"].sum(), fb, allow_unused=True)[0]
    assert g_lat is None or float(g_lat.abs().max()) == 0.0, "学生的潜变量依赖 feedback"
    assert g_act is not None and float(g_act.abs().max()) > 0.0, "动作不依赖 feedback"
    printer("3. student latent has zero gradient w.r.t. feedback; the action depends on it")
    dep = m.get_rollout_policy("deploy")
    assert "feedback" in dep.in_keys, dep.in_keys
    names = [n for n, _ in dep.named_parameters()]
    assert not any("future_head" in n for n in names)
    printer(f"4. feedback is normalised; deploy policy inputs: {sorted(k for k in dep.in_keys if isinstance(k, str))}")
    try:
        H.make("adapt", actor_extra_in_keys=("feedbak",)); raise AssertionError("写错组名没有报错")
    except KeyError as e:
        printer("5. a wrong group name raises: " + str(e)[:90])
    printer("all checks passed")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mimiclite_dir", default=None); ap.add_argument("--aa_dir", default=None); ap.add_argument("--base_dir", default=None)
    ap.add_argument("--digests", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.digests:
        print(json.dumps(digests(a.mimiclite_dir, a.aa_dir)))
    else:
        run_checks(a.mimiclite_dir, a.aa_dir, a.base_dir)


if __name__ == "__main__":
    main()
