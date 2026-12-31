#!/usr/bin/env python3
"""改进版训练要的两处改动，打在 PartyMimic（b883605）的一份拷贝上；原仓库不动。开关都不给时，行为和原版逐位相同。

    python3 integration/partymimic/improve.py <PartyMimic 的拷贝>

1. --ankle_kernel 0.5 --ankle_std 0.05：脚踝单独打分（骨盆坐标系里每只脚的位置），形式和原版的手腕那一项一样。
   为什么：原版只把脚踝放在 14 个部位的平均分里，差 3 厘米几乎不扣分。官方策略接真实录制，对着自己该跟的那一帧手腕只差 12.7 mm，脚踝差 35.4 mm，慢动作也差 27 mm。
2. --known_future 4:0.5,3:0.2,2:0.2,1:0.1：已知的未来帧数可变。4 = f+1..f+4 都已知（60 ms 前瞻 + 15 ms 容错，75 ms 缓冲）；3、2、1 = 55、35、15 ms 缓冲。
   没到的帧按匀速外推（和 short_lookahead.py 相同），另用一个数告诉策略缺了多少。跟踪哪一帧、怎么打分都不变，所以档位可以随时切，断流时也能临时降档。
3. --arm_lead 0:0.3,2:0.25,3:0.25,4:0.2：手臂比腿提前几帧（每段动作随机取一档），腿照旧。4 帧已知时，手臂的缓冲 = 75 − 20 × 提前帧数 ms；提前 4 帧就是用匀速外推赶到此刻。
   为什么：手腕误差约九成来自等待，而手几乎不影响平衡；腿才需要提前看。官方策略没练过，要求提前 40 ms 时手臂只提前了约六成，手腕 38.5 → 29.5 mm，腿部加速度不变。
（第 2 条）为什么：手腕对着此刻的人差 38.5 mm，其中约九成（按平方算）来自等待；官方策略少等 40 ms 就降到 22.5 mm，但它没练过，电机晚 20 ms 时腿部加速度 28 → 33。
"""
import os
import sys

MOTION = [('''    def goal_dim(self, K: int) -> int:
''', '''    known: torch.Tensor | None = None  # --known_future: number of reference frames after f that are known, per frame f

    def set_known(self, K: int, spec: str, block: int = 100) -> None:
        """spec "4:0.5,3:0.2": levels (1..K+1; K+1 = everything the goal reads) and their shares, constant over blocks."""
        lv, pr = zip(*((int(a), float(b)) for a, b in (x.split(":") for x in spec.split(","))))
        assert self.interface == "joint" and all(1 <= v <= K + 1 for v in lv), (self.interface, spec)
        self._known = (torch.tensor(lv, device=self.device), torch.tensor(pr, device=self.device), block)
        self.known = torch.full((self.num_frames,), K + 1, dtype=torch.long, device=self.device)
        self.reroll_known()

    @torch.no_grad()
    def reroll_known(self) -> None:
        """New random levels, written in place (the compiled graphs read this tensor)."""
        lv, pr, b = self._known
        lev = lv[torch.multinomial(pr, self.num_frames // b + 2, replacement=True)]
        off = int(torch.randint(b, (1,)))
        self.known.copy_(lev[(torch.arange(self.num_frames, device=self.device) + off) // b])

    lead: torch.Tensor | None = None  # --arm_lead: frames the arms of this clip run ahead of the rest, per frame f

    @torch.no_grad()
    def set_arm_lead(self, spec: str, arms: list[int]) -> None:
        """Shift the arm joints of every clip ahead by one of the levels of ``spec`` ("0:0.5,2:0.5"); the reference (and
        so the reward) is the shifted motion. Call before set_interface."""
        lv, pr = zip(*((int(a), float(b)) for a, b in (x.split(":") for x in spec.split(","))))
        assert min(lv) >= 0, spec
        c = torch.multinomial(torch.tensor(pr), len(self.names), replacement=True)
        self.lead = torch.tensor(lv, device=self.device)[c.to(self.device)][self.clip_id]
        self.arms = torch.tensor(arms, device=self.device)
        end = self.clip_end[self.clip_id]
        i = torch.minimum(torch.arange(self.num_frames, device=self.device) + self.lead, end)
        self.q[:, self.arms] = self.q[i][:, self.arms]
        self.qd[:, self.arms] = torch.cat([_gradient(self.q[a : b + 1][:, self.arms], CONTROL_DT)
                                           for a, b in zip(self.clip_start.tolist(), self.clip_end.tolist())])  # fmt: skip
        if not self.lazy_fk:
            for a in range(0, self.num_frames, 65536):
                b = slice(a, min(a + 65536, self.num_frames))
                out = self.kin.forward(self.root_p[b], self.root_R[b], self.root_v[b], self.root_w[b], self.q[b], self.qd[b])
                self.body_p[b], self.body_R[b], self.body_v[b], self.body_w[b] = out[:4]

    def _arm_known(self, f: torch.Tensor, K: int, x: torch.Tensor) -> torch.Tensor:
        """x (B, K, 15+2J): the arm joints' positions and velocities as known W - lead frames after f (<= 0: the newest
        arm frame lies at or before f, all of the goal is extrapolated)."""
        W, st, end = self.known[f] - self.lead[f], self.clip_start[self.clip_id[f]], self.clip_end[self.clip_id[f]]
        j, A = torch.arange(K + 2, device=f.device), self.arms
        at = lambda i: torch.maximum(torch.minimum(i, end), st)  # noqa: E731
        i1, i0 = at(f + W), at(f + W - 1)
        k = torch.minimum(j[None], W[:, None])
        ix = torch.maximum(torch.minimum(f[:, None] + k, end[:, None]), st[:, None])
        e = (j[None] - W[:, None]).clamp(min=0).to(self.q.dtype).unsqueeze(-1)
        q = self.q[ix][..., A] + e * (self.q[i1][..., A] - self.q[i0][..., A]).unsqueeze(1)
        q = torch.where(e > 0, torch.minimum(torch.maximum(q, self.kin.q_lo[A]), self.kin.q_hi[A]), q)
        real = (j[None, 1:-1] + 1 <= W[:, None]).unsqueeze(-1)
        J = self.q.shape[-1]
        full = self._goal_full(f, K).view(f.shape[0], K, -1)
        x = x.clone()
        x[..., 15 + A] = torch.where(real, full[..., 15 + A], q[:, 1:-1])
        x[..., 15 + J + A] = torch.where(real, full[..., 15 + J + A], (q[:, 2:] - q[:, :-2]) / (2 * CONTROL_DT) * 0.1)
        return x

    def _goal_known(self, f: torch.Tensor, K: int) -> torch.Tensor:
        """The goal with frames f+1..f+W real (W = known[f]) and the later ones extrapolated at constant velocity,
        plus the missing share (K + 1 - W) / K."""
        W, end = self.known[f], self.clip_end[self.clip_id[f]]
        j = torch.arange(K + 2, device=f.device)
        ix = torch.minimum(f[:, None] + torch.minimum(j[None], W[:, None]), end[:, None])  # (B, K+2)
        e = (j[None] - W[:, None]).clamp(min=0).to(self.q.dtype).unsqueeze(-1)
        i1, i0 = torch.minimum(f + W, end), torch.minimum(f + W - 1, end)
        q = self.q[ix] + e * (self.q[i1] - self.q[i0]).unsqueeze(1)
        q = torch.where(e > 0, torch.minimum(torch.maximum(q, self.kin.q_lo), self.kin.q_hi), q)
        p = self.root_p[ix] + e * (self.root_p[i1] - self.root_p[i0]).unsqueeze(1)
        R = mm3(so3_exp(e * so3_log(mm3(self.root_R[i1], self.root_R[i0].transpose(-1, -2))).unsqueeze(1)), self.root_R[ix])
        s = 1.0 / (2 * CONTROL_DT)
        Rk, pk, Rt = R[:, 1:-1], p[:, 1:-1], R[:, 1:-1].transpose(-1, -2)
        v = mv3(Rt, (p[:, 2:] - p[:, :-2]) * s)
        w = mv3(Rt, so3_log(mm3(R[:, 2:], R[:, :-2].transpose(-1, -2))) * s)
        Ht = yaw_mat(self.root_R[f]).transpose(-1, -2).unsqueeze(1)
        x = torch.cat((mv3(Ht, pk - self.root_p[f].unsqueeze(1)), mat_to_6d(mm3(Ht, Rk)), v, w, q[:, 1:-1],
                       (q[:, 2:] - q[:, :-2]) * s * 0.1), -1)  # fmt: skip
        real = (j[None, 1:-1] + 1 <= W[:, None]).unsqueeze(-1)  # the frame and the next one (its velocity) are known
        x = torch.where(real, self._goal_full(f, K).view(f.shape[0], K, -1), x)
        miss = ((K + 1 - W).to(x.dtype) / K).unsqueeze(-1)
        if self.lead is None:
            return torch.cat((x.reshape(f.shape[0], -1), miss), -1)
        x = self._arm_known(f, K, x)
        return torch.cat((x.reshape(f.shape[0], -1), miss, miss + (self.lead[f].to(x.dtype) / K).unsqueeze(-1)), -1)

    def goal_dim(self, K: int) -> int:
        return self._goal_dim(K) + (self.known is not None) + (self.known is not None and self.lead is not None)

    def goal(self, f: torch.Tensor, K: int) -> torch.Tensor:
        return self._goal_full(f, K) if self.known is None else self._goal_known(f, K)

    def _goal_dim(self, K: int) -> int:
'''), ("    def goal(self, f: torch.Tensor, K: int) -> torch.Tensor:\n        \"\"\"Goal features", "    def _goal_full(self, f: torch.Tensor, K: int) -> torch.Tensor:\n        \"\"\"Goal features")]
MDP = [('''    w_rate_ref: float = 0.0
''', '''    w_ankle: float = 0.0
    ankle_std: float = 0.05
    """--ankle_kernel: w_ankle mean over the feet of exp(-|p - p_ref|^2 / ankle_std^2), ankle positions in the robot's /
    reference's own pelvis frame."""
    w_rate_ref: float = 0.0
'''), ('''        assert cfg.wrist_frame in ("world", "pelvis"), cfg.wrist_frame
''', '''        assert cfg.wrist_frame in ("world", "pelvis"), cfg.wrist_frame
        self.ankles = [j for j, i in enumerate(kin.tracked_idx) if "_ankle_roll_" in kin.body_names[i]]
        assert cfg.w_ankle == 0 or len(self.ankles) == 2, self.ankles
'''), ('''        r_rate = ((a - a_prev) ** 2).sum(-1)
''', '''        if c.w_ankle > 0:
            A = self.ankles
            ap = mv3(R.transpose(-1, -2).unsqueeze(-3), bp[..., A, :] - p.unsqueeze(-2))
            ap_ref = mv3(rR.transpose(-1, -2).unsqueeze(-3), mbp[..., A, :] - rp.unsqueeze(-2))
            r_track = r_track + c.w_ankle * torch.exp(-((ap_ref - ap) ** 2).sum(-1) / c.ankle_std**2).mean(-1)
        r_rate = ((a - a_prev) ** 2).sum(-1)
''')]
TRAIN = [('''motion.set_interface(args.interface, robot.tracked_bodies, args.obs_err)
''', '''if args.arm_lead:
    assert args.known_future and args.interface == "joint" and args.obs_err == "none", "--arm_lead needs --known_future"
    motion.set_arm_lead(args.arm_lead, [i for i, n in enumerate(robot.joint_names) if any(k in n for k in ("shoulder", "elbow", "wrist"))])
    print(f"--arm_lead {args.arm_lead}: mean {motion.lead.float().mean():.2f} frames", flush=True)
motion.set_interface(args.interface, robot.tracked_bodies, args.obs_err)
'''), ('''parser.add_argument("--rate_ref", type=float, default=0.0,
''', '''parser.add_argument("--ankle_kernel", type=float, default=0.0,
                    help="weight of an extra position kernel per ankle in the pelvis frame (RewardCfg.w_ankle; 0 = off)")
parser.add_argument("--ankle_std", type=float, default=0.05, help="--ankle_kernel: its std (m)")
parser.add_argument("--known_future", type=str, default="",
                    help="level:share,... of the reference frames after f the policy really knows ('' = all of them)")
parser.add_argument("--arm_lead", type=str, default="",
                    help="frames:share,... by which a clip's arm joints run ahead of the rest (needs --known_future)")
parser.add_argument("--rate_ref", type=float, default=0.0,
'''), ('''                    w_rate_ref=-args.rate_ref,''', '''                    w_ankle=args.ankle_kernel, ankle_std=args.ankle_std,
                    w_rate_ref=-args.rate_ref,'''), ('''GOAL_DIM = motion.goal_dim(K)
''', '''if args.known_future:
    motion.set_known(K, args.known_future)
    print(f"--known_future {args.known_future}: mean {motion.known.float().mean():.2f} of {K + 1} frames", flush=True)
GOAL_DIM = motion.goal_dim(K)
'''), ('''for it in range(start_it, args.iterations):
''', '''for it in range(start_it, args.iterations):
    if args.known_future and it % 500 == 0 and it > start_it:
        motion.reroll_known()
''')]
EVAL = [('''    pi = Policy(mdp.obs_dim, motion.goal_dim(K), robot.num_joints, hist=Hh, enc_hidden=widths("enc_hidden", "2048,1024,512,256"),
''', '''    motion.known = None
    if a_.get("known_future"):
        motion.set_known(K, f"{K + 1}:1")
    if a_.get("arm_lead") and motion.lead is None:
        motion.set_arm_lead("0:1", [i for i, n in enumerate(robot.joint_names) if any(k in n for k in ("shoulder", "elbow", "wrist"))])
    pi = Policy(mdp.obs_dim, motion.goal_dim(K), robot.num_joints, hist=Hh, enc_hidden=widths("enc_hidden", "2048,1024,512,256"),
''')]
MARK = "improve.py v2"


def apply(root):
    src = os.path.join(root, "src", "partymimic"); mark = os.path.join(root, ".improved")
    if os.path.exists(mark):
        if open(mark).read().strip() == MARK:
            return False
        raise SystemExit(f"!! {root} 打过另一版改动：换一份干净的拷贝")
    new = {}
    for name, L in (("motion.py", MOTION), ("mdp.py", MDP), ("train.py", TRAIN), ("evaluate.py", EVAL)):
        s = open(os.path.join(src, name), encoding="utf-8").read()
        for a, b in L:
            if s.count(a) != 1:
                raise SystemExit(f"!! {name} 和预期的版本不同（{a.strip()[:60]} 出现 {s.count(a)} 次）")
            s = s.replace(a, b)
        new[name] = s
    imp = "from .rotations import "; s = new["motion.py"]; i = s.index(imp); line = s[i: s.index("\n", i)]
    have = {x.strip(" ()") for x in line[len(imp):].split(",")}; need = {"mm3", "mv3", "so3_exp", "so3_log", "yaw_mat", "mat_to_6d"}
    if "(" in line:
        raise SystemExit("!! motion.py 的 import 写法和预期不同")
    new["motion.py"] = s.replace(line, imp + ", ".join(sorted(have | need)))
    for name, s in new.items():
        compile(s, name, "exec"); open(os.path.join(src, name), "w", encoding="utf-8").write(s)
    open(mark, "w").write(MARK + "\n"); return True


if __name__ == "__main__":
    print("改好了" if apply(sys.argv[1]) else "已经改过")
