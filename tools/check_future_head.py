"""核对“训练时的未来预测头”补丁（integration/mimiclite/future_head.patch）：用 MimicLite 自己的 PPOROA 类跑几步训练。

不需要仿真环境：观测用合成数据代替，其中教师的长指令可以从学生的指令推出来，所以预测头的损失应当明显下降。

    # 在装好 MimicLite 的训练环境里（补丁已打）：
    python tools/check_future_head.py
    # 或者指明源码位置（没有安装成包时）：
    python tools/check_future_head.py --mimiclite_dir <打过补丁的 mimic-lite> --aa_dir <active-adaptation>
    # 加 --orig_dir <没打补丁的 mimic-lite> 时，额外核对“开关关闭时训练结果和原版逐位相同”

检查项：
  1. adapt 阶段：损失随训练下降；日志里有总损失和每个参考步的损失；
  2. 预测损失的梯度只进学生编码器和预测头，不进动作网络和教师；
  3. train、finetune 两个阶段能跑通并报告损失；
  4. 部署用的策略里没有预测头的参数；检查点能存能取，旧检查点（没有预测头）也能加载；
  5. 开关关闭（future_coef=0）时没有预测头，也不多存任何东西。
"""
import argparse
import hashlib
import json
import subprocess
import sys
import types
import warnings
from pathlib import Path

J = 29                                    # 关节数
STEPS_LONG = [-8, -4, -2, 0, 1, 2, 3, 4, 8, 12, 16]      # 教师指令的参考步
STEPS_SHORT = [-8, -4, -2, 0, 1, 2, 3]                    # 学生指令的参考步（前瞻 60 ms）
D_OBS, D_PRIV = 96, 48


def _import(mimiclite_dir=None, aa_dir=None):
    for d in (mimiclite_dir, aa_dir):
        if d:
            sys.path.insert(0, str(Path(d).expanduser()))
    import torch
    from tensordict import TensorDict
    from torchrl.data import Composite, Unbounded
    import mimic_lite_learning.ppo_roa as P
    return torch, TensorDict, Composite, Unbounded, P


class Harness:
    def __init__(self, mimiclite_dir=None, aa_dir=None, seed=0):
        self.torch, self.TensorDict, Composite, Unbounded, self.P = _import(mimiclite_dir, aa_dir)
        torch = self.torch
        self.patched = "future_coef" in self.P.PPOConfig.__dataclass_fields__
        self.d_long, self.d_short = len(STEPS_LONG) * (9 + J), len(STEPS_SHORT) * (9 + J)
        self.spec = Composite({"policy": Unbounded((D_OBS,)), "command": Unbounded((self.d_short,)),
                               "command_long": Unbounded((self.d_long,)), "priv": Unbounded((D_PRIV,))})
        g = torch.Generator().manual_seed(1234)
        self.A_long = torch.randn(self.d_long, 8, generator=g)
        self.A_short = torch.randn(self.d_short, 8, generator=g)
        self.seed = seed

    def make(self, phase, **cfg):
        torch = self.torch
        torch.manual_seed(self.seed)
        env = types.SimpleNamespace(cfg=types.SimpleNamespace(total_iters=100, reward={"tracking": {}, "regularization": {}}),
                                    action_manager=types.SimpleNamespace(action_dim=J, joint_names=[f"j{i}" for i in range(J)]),
                                    current_iter=0)
        base = dict(phase=phase, train_every=16, num_minibatches=4, ppo_epochs=2, latent_dim=64, encoder_teacher_dims=(64,),
                    encoder_student_dims=(64, 64), actor_hidden_dims=(64, 64), critic_hidden_dims=(64, 64))
        base.update(cfg)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return self.P.PPOROA(self.P.PPOConfig(**base), self.spec, None, None, "cpu", env)

    def observations(self, n, t, gen):
        """教师指令是 8 个隐含量的固定线性组合；学生指令是同一组隐含量的另一个组合再加噪声。"""
        torch = self.torch
        z = torch.randn(n, t, 8, generator=gen)
        return {"policy": torch.randn(n, t, D_OBS, generator=gen), "priv": torch.randn(n, t, D_PRIV, generator=gen),
                "command": z @ self.A_short.T + 0.3 * torch.randn(n, t, self.d_short, generator=gen),
                "command_long": z @ self.A_long.T}

    def rollout(self, model, n=64, t=16, seed=0):
        """造一段和真实采样同样字段的数据：观测由采样策略归一化并给出动作；奖励等是随机数。"""
        torch, TensorDict = self.torch, self.TensorDict
        gen = torch.Generator().manual_seed(seed)
        policy = model.get_rollout_policy("train")
        td = TensorDict(self.observations(n, t, gen), [n, t])
        nxt = TensorDict(self.observations(n, t, gen), [n, t])
        with torch.no_grad():
            torch.manual_seed(seed)
            td = policy(td)
            for key in ("policy", "priv", "command", "command_long"):       # 下一步的观测也要归一化（评价网络会读）
                nxt[key] = model.vecnorms[key](nxt[key]) if hasattr(model, "vecnorms") else nxt[key]
        groups = len(model.reward_groups)
        nxt["reward"] = torch.rand(n, t, groups, generator=gen)
        nxt["discount"] = torch.ones(n, t, 1)
        nxt["terminated"] = torch.zeros(n, t, 1, dtype=torch.bool)
        nxt["done"] = torch.zeros(n, t, 1, dtype=torch.bool)
        td["next"] = nxt
        is_init = torch.zeros(n, t, 1, dtype=torch.bool); is_init[:, 0] = True
        td["is_init"] = is_init
        return td

    def train(self, model, iters, seed0=100):
        torch = self.torch
        infos = []
        for i in range(iters):
            torch.manual_seed(seed0 + i)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                infos.append(model.train_op(self.rollout(model, seed=seed0 + i)))
            model.env.current_iter = i + 1
        return infos

    def digest(self, model):
        h = hashlib.sha256()
        for name, p in sorted(model.named_parameters()):
            h.update(name.encode()); h.update(p.detach().cpu().numpy().tobytes())
        return h.hexdigest()


def run_checks(mimiclite_dir=None, aa_dir=None, printer=print, iters=40):
    H = Harness(mimiclite_dir, aa_dir)
    torch, P = H.torch, H.P
    assert H.patched, "PPOConfig 里没有 future_coef：补丁没有打上"
    out = {}

    # 1. adapt 阶段：损失下降，日志齐全
    m = H.make("adapt", future_coef=0.5, future_log_steps=tuple(STEPS_LONG))
    infos = H.train(m, iters)
    first, last = infos[0]["adapt/future_loss"], infos[-1]["adapt/future_loss"]
    out["adapt_first"], out["adapt_last"] = first, last
    step_keys = [f"adapt/future_loss_step/{s:+d}" for s in STEPS_LONG]
    assert all(k in infos[-1] for k in step_keys), "缺少每个参考步的损失"
    out["adapt_per_step_last"] = {s: infos[-1][k] for s, k in zip(STEPS_LONG, step_keys)}
    mean_steps = sum(out["adapt_per_step_last"].values()) / len(STEPS_LONG)
    assert abs(mean_steps - last) < 1e-4 * max(1.0, last), (mean_steps, last)      # 每步损失的平均 = 总损失
    assert last < 0.5 * first, f"预测损失没有明显下降：{first:.3f} -> {last:.3f}"
    assert "adapt/priv_loss" in infos[-1]
    printer(f"1. adapt: future loss {first:.3f} -> {last:.3f} over {iters} iterations; per-step losses logged for {len(STEPS_LONG)} steps")

    # 2. 梯度只进学生编码器和预测头
    m2 = H.make("adapt", future_coef=0.5)
    td = H.rollout(m2).reshape(-1)
    m2.zero_grad()
    m2.encoder_student(td)
    m2._future_loss(td, ~td["is_init"].squeeze(-1), {}, "x").backward()
    gnorm = lambda mod: sum(float(p.grad.abs().sum()) for p in mod.parameters() if p.grad is not None)
    out["grad"] = dict(encoder_student=gnorm(m2.encoder_student), future_head=gnorm(m2.future_head), actor_student=gnorm(m2.actor_student),
                       encoder_teacher=gnorm(m2.encoder_teacher), actor_teacher=gnorm(m2.actor_teacher), critic=gnorm(m2.critic))
    assert out["grad"]["encoder_student"] > 0 and out["grad"]["future_head"] > 0
    assert all(out["grad"][k] == 0 for k in ("actor_student", "encoder_teacher", "actor_teacher", "critic"))
    printer("2. gradient of the future loss reaches the student encoder and the head only")

    # 3. train、finetune 阶段
    for phase, key in (("train", "adapt/future_loss"), ("finetune", "actor/future_loss")):
        mp = H.make(phase, future_coef=0.5)
        head0 = [p.detach().clone() for p in mp.future_head.parameters()]
        enc0 = [p.detach().clone() for p in mp.encoder_student.parameters()]
        inf = H.train(mp, 3)
        assert key in inf[-1], f"{phase} 阶段没有报告 {key}"
        moved = lambda a, mod: any(not torch.equal(x, y) for x, y in zip(a, mod.parameters()))
        assert moved(head0, mp.future_head) and moved(enc0, mp.encoder_student)
        out[f"{phase}_loss"] = inf[-1][key]
        printer(f"3. {phase}: runs, reports {key} = {inf[-1][key]:.3f}, head and student encoder are updated")
    mf = H.make("finetune", future_coef=0.5, future_in_finetune=False)
    head0 = [p.detach().clone() for p in mf.future_head.parameters()]
    inf = H.train(mf, 2)
    assert "actor/future_loss" not in inf[-1] and all(torch.equal(x, y) for x, y in zip(head0, mf.future_head.parameters()))
    printer("3. finetune with future_in_finetune=false: loss is off, head untouched")

    # 4. 部署策略、检查点
    deploy = m.get_rollout_policy("deploy")
    head_ids = {id(p) for p in m.future_head.parameters()}
    assert head_ids and not any(id(p) in head_ids for p in deploy.parameters()), "部署策略里出现了预测头的参数"
    sd = m.state_dict()
    assert "future_head" in sd
    m_new = H.make("finetune", future_coef=0.5)
    assert m_new.load_state_dict(sd) == []
    assert all(torch.equal(a, b) for a, b in zip(m.future_head.parameters(), m_new.future_head.parameters()))
    off = H.make("adapt")
    assert not hasattr(off, "future_head") and "future_head" not in off.state_dict()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        failed = H.make("finetune", future_coef=0.5).load_state_dict(off.state_dict())
    assert failed == ["future_head"], failed
    printer("4. deploy policy has no head parameters; checkpoints save/load; an old checkpoint loads with only the head left untrained")

    # 5. 关闭时的行为
    inf = H.train(off, 2)
    assert not any("future" in k for k in inf[-1])
    printer("5. future_coef=0: no head, nothing extra in logs or checkpoints")
    return out


def digest_run(mimiclite_dir, aa_dir):
    """给定源码目录，按固定随机种子在三个阶段各训练 3 步（开关关闭），返回参数的校验值。"""
    H = Harness(mimiclite_dir, aa_dir)
    res = {}
    for phase in ("train", "adapt", "finetune"):
        m = H.make(phase)
        H.train(m, 3)
        res[phase] = H.digest(m)
    return res


def compare_with_original(patched_dir, orig_dir, aa_dir):
    """两份源码各开一个进程跑 digest_run，比较校验值。"""
    res = []
    for d in (patched_dir, orig_dir):
        cmd = [sys.executable, str(Path(__file__).resolve()), "--digest", "--mimiclite_dir", str(d)] + (["--aa_dir", str(aa_dir)] if aa_dir else [])
        r = subprocess.run(cmd, capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-2000:]
        res.append(json.loads(r.stdout.strip().splitlines()[-1]))
    return res[0], res[1]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--mimiclite_dir", default=None); ap.add_argument("--aa_dir", default=None)
    ap.add_argument("--orig_dir", default=None, help="没打补丁的 mimic-lite；给了就核对开关关闭时与原版逐位相同")
    ap.add_argument("--digest", action="store_true", help="内部使用")
    a = ap.parse_args(argv)
    if a.digest:
        print(json.dumps(digest_run(a.mimiclite_dir, a.aa_dir)))
        return
    run_checks(a.mimiclite_dir, a.aa_dir)
    if a.orig_dir:
        assert a.mimiclite_dir, "--orig_dir 需要同时给 --mimiclite_dir"
        p, o = compare_with_original(a.mimiclite_dir, a.orig_dir, a.aa_dir)
        assert p == o, f"开关关闭时和原版不一致：{p} vs {o}"
        print("6. future_coef=0: parameters after 3 training iterations are bit-identical to the unpatched code in train, adapt and finetune")
    print("all checks passed")


if __name__ == "__main__":
    main()
