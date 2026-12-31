"""给 PartyMimic 策略考试：参考用部署时能拿到的那几帧，电机指令晚若干毫秒，看摔不摔、跟得准不准、腿抖不抖。

    cd <PartyMimic 仓库> && PYTHONPATH=src python <本仓库>/integration/partymimic/exam.py --out 结果.json --ckpt T4=…/last.pt 官方=checkpoints/g1_mlp.pt [--roto ~/roto_full] [--device cuda:0]

卷子：
    real      你的真实 PICO 录制 → v7 → 断流处理、腿部保护、手腕、手部保护（exam_real/ 里的 9 段），和人实时的动作比，延时算在内
    holdout   没参加训练的蹲、跪、爬、摔倒片段（roto 标签，--roto 里的 lists/holdout.txt）
缓冲 75 ms：参考最远到 60 ms（步数 −1..3）+ 15 ms 容错。真实录制另考 35 ms（--levels 4 2：f+1..f+4、f+1..f+2 已知）。4:2 = 腿 75 ms、手臂提前 2 帧即 35 ms，要在打过 improve.py 的仓库里考。没到的帧：改进版（known_future）自己处理，其余策略按同样的匀速外推补。
指标（在骨盆坐标系里）：做完的片段、平均完成进度、脚踝和手腕离“此刻的人”多少毫米（比策略当前参考晚 60 ms）、腿部关节加速度、腿抖（跟踪误差里的快速部分，度）。
"""
import argparse
import glob
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); LIVE = 4                    # 75 ms 缓冲时，策略的第 f 拍对应步数 −1，此刻是第 f+4 帧；已知 W 帧时是第 f+W 帧


def worker(a):
    import inspect
    import textwrap

    import torch
    sys.path.insert(0, HERE)
    import short_lookahead as SL
    import partymimic.env as E
    from partymimic.dr import XiLayout
    from partymimic.env import TrackingSim, make_sim
    from partymimic.kinematics import Kinematics
    from partymimic.mdp import MDP
    from partymimic.motion import MotionLib
    from partymimic.networks import Policy, policy_kwargs
    from partymimic.robot import get_robot
    from partymimic.rotations import mat_to_6d, mat_to_quat, mm3, mv3, quat_to_mat, quat_to_rotvec, yaw_mat
    import mujoco

    src = textwrap.dedent(inspect.getsource(TrackingSim.step_core)); old = "self.randomize and self.lag_hi > 0"        # 评测模式默认不加指令延时：这里要加
    assert src.count(old) == 1, "PartyMimic 的 step_core 和预期不同"
    d = {}; exec(compile(src.replace(old, "self.lag_hi > 0"), "lagged", "exec"), E.__dict__, d); TrackingSim.step_core = d["step_core"]
    dev = a.device; torch.manual_seed(0); LIVE = a.known; robot = get_robot("g1mj"); ck = torch.load(a.ckpt[0].split("=", 1)[1], map_location=dev, weights_only=False); g = ck["args"]; K, H = g["goal_frames"], g["hist"]
    assert K == 3 or K >= 4, "前瞻太短"
    kin = Kinematics(robot, dev); lib = MotionLib.from_dir(a.dir, robot, kin, dev); lib.set_interface(g.get("interface", "joint"), robot.tracked_bodies, g.get("obs_err") or "none"); own = bool(g.get("known_future")); ref0 = lib.q.clone(); arm2 = bool(g.get("arm_lead")); cut = None
    if a.lead or arm2:
        lib.set_arm_lead(f"{a.lead}:1", [i for i, n in enumerate(robot.joint_names) if any(k in n for k in ("shoulder", "elbow", "wrist"))]); cut = None if arm2 else (-1 if own else -2)       # 没练过手臂提前的策略：去掉它不认识的那一两个数
    if own or a.lead:
        lib.set_known(K, f"{LIVE}:1")
    mdp = MDP(kin, lib, torch.tensor(robot.default_joint_pos_list(), device=dev), XiLayout(robot, dev).dim, robot.sensing); C = len(lib.names); N = C * a.repeats; cid = torch.arange(N, device=dev) % C
    w = lambda k, x: tuple(int(v) for v in g.get(k, x).split(",")); pi = Policy(mdp.obs_dim, lib.goal_dim(K) + (cut or 0), robot.num_joints, hist=H, enc_hidden=w("enc_hidden", "2048,1024,512,256"), dec_hidden=w("dec_hidden", "2048,1024,512,256"), **policy_kwargs(g, robot)).to(dev)
    pi.load_state_dict(ck["pi"]); pi.eval(); m = mujoco.MjModel.from_xml_path(str(robot.mjcf_path)); rng = torch.tensor(np.array([m.joint(n).range for n in robot.joint_names]), dtype=torch.float32, device=dev)

    def goal(f):
        if own or a.lead or (K == 3 and LIVE == 4):
            return lib.goal(f, K)[:, :cut]
        W = LIVE; end = lib.clip_end[lib.clip_id[f]]; i = torch.minimum(f[:, None] + torch.arange(W + 1, device=dev), end[:, None])                 # 和 short_lookahead 导出的图相同
        jp, rr = SL.extend(lib.q[i], torch.cat((lib.root_p[i], mat_to_quat(lib.root_R[i])), -1), K + 1 - W); jp = torch.cat((jp[:, : W + 1], torch.minimum(torch.maximum(jp[:, W + 1:], rng[:, 0]), rng[:, 1])), 1)
        p, q = rr[..., :3], rr[..., 3:]; R = quat_to_mat(q); Rf = R[:, 1: K + 1]; Rt = Rf.transpose(-1, -2); v = (p[:, 2:] - p[:, :-2]) / 0.04; o = quat_to_rotvec(SL.qmul(q[:, 2:], q[:, :-2] * q.new_tensor([1.0, -1.0, -1.0, -1.0]))) / 0.04; Y = yaw_mat(R[:, 0]).transpose(-1, -2).unsqueeze(1)
        return torch.cat((mv3(Y, p[:, 1: K + 1] - p[:, :1]), mat_to_6d(mm3(Y, Rf)), mv3(Rt, v), mv3(Rt, o), jp[:, 1: K + 1], (jp[:, 2:] - jp[:, :-2]) / 0.04 * 0.1), -1).reshape(len(f), -1)

    env = TrackingSim(make_sim(robot), N, robot, lib, mdp, dev, eval_mode=True, randomize=a.randomize); lag = int(round(a.lag_ms / 5)); env.set_act_lag(lag, lag)
    with torch.no_grad():
        env.done_eval[:] = False; env.failed_eval[:] = False; env.reset(torch.arange(N, device=dev), lib.clip_start[cid].clone()); end = lib.clip_end[cid]; hist = None; Q, F, A = [], [], []; steps = torch.zeros(N, device=dev)
        while not bool(env.done_eval.all()):
            S = env.state(); o = env.observe(); hist = o.unsqueeze(1).repeat(1, H, 1) if hist is None else torch.cat((hist[:, 1:], o.unsqueeze(1)), 1); alive = ~env.done_eval.clone(); act = pi(hist, goal(env.f))
            Q.append(S[4].cpu()); F.append(env.f.cpu()); A.append(alive.cpu()); env.step(act); steps += alive.float(); env.f = torch.minimum(env.f, end - 1)
    Q, F, A = (torch.stack(x).numpy() for x in (Q, F, A)); prog = (steps / (lib.clip_len[cid] - 1).float()).clamp(max=1).cpu().numpy(); ref = ref0.cpu().numpy(); st, ln = lib.clip_start.cpu().numpy(), lib.clip_len.cpu().numpy()
    data = mujoco.MjData(m); adr = [m.jnt_qposadr[m.joint(n).id] for n in robot.joint_names]; free = int(m.jnt_type[0] == 0); ids = [m.body(s + b).id for b in ("_ankle_roll_link", "_wrist_yaw_link") for s in ("left", "right")]; leg = [i for i, n in enumerate(robot.joint_names) if any(x in n for x in ("hip", "knee", "ankle"))]

    def fk(q):
        o = np.zeros((len(q), 4, 3))
        for t in range(len(q)):
            data.qpos[:] = 0
            if free:
                data.qpos[3] = 1
            data.qpos[adr] = q[t]; mujoco.mj_kinematics(m, data); o[t] = data.xpos[ids] - data.xpos[m.body("pelvis").id]
        return o
    out = {}
    for i in range(N):
        c = int(cid[i]); L = int(A[:, i].sum()); q = Q[:L, i]; f = F[:L, i] - st[c]; r = ref[st[c]: st[c] + ln[c]]; k = f + LIVE; ok = (k < len(r)) & (np.arange(L) > 25); e = out.setdefault(str(lib.names[c]), dict(progress=[], ankle=[], wrist=[], acc=[], shake=[], n=0))
        e["progress"].append(float(prog[i]))
        if ok.sum() < 10:
            continue
        x = 1000 * np.linalg.norm(fk(q[ok]) - fk(r[k[ok]]), axis=-1); err = (q - r[np.minimum(f, len(r) - 1)])[:, leg]; sm = np.stack([np.convolve(err[:, j], np.ones(9) / 9, "same") for j in range(len(leg))], 1)
        e["ankle"].append(float((x[:, :2] ** 2).mean())); e["wrist"].append(float((x[:, 2:] ** 2).mean())); e["acc"].append(float((np.diff(q[:, leg], 2, axis=0) ** 2).mean() * 2500 ** 2)); e["shake"].append(float(np.degrees(np.sqrt(((err - sm)[8:-8] ** 2).mean())) ** 2)); e["n"] = int(ok.sum())
    json.dump(out, open(a.out, "w"), ensure_ascii=False)


def score(R):
    v = lambda k: np.sqrt(np.average([np.mean(e[k]) for e in R.values() if e[k]], weights=[e["n"] for e in R.values() if e[k]])) if any(e[k] for e in R.values()) else float("nan")
    p = [np.mean(e["progress"]) for e in R.values()]
    return dict(clips=len(p), done=100 * float(np.mean([x > 0.999 for x in p])), progress=100 * float(np.mean(p)), ankle=float(v("ankle")), wrist=float(v("wrist")), acc=float(v("acc")), shake=float(v("shake")))


def longer(path):
    """这个策略的缓冲比 75 ms 长几帧、手臂提前几帧（T17：2、2；T17b：2、0；其余 0、0）"""
    import torch
    g = torch.load(path, map_location="cpu", weights_only=False)["args"]; return (g["goal_frames"] - 3 if g.get("known_future") and g["goal_frames"] > 3 else 0), (2 if g.get("arm_lead") and g["goal_frames"] > 3 else 0)


def verdict(r0, r20, off=None, slack=0):
    """选用标准里能在这里判断的几条：返回没达到的。off：官方策略在同一份卷子上 0 ms 的成绩（没考就用 51 / 40）"""
    bad = []; an, wr = (off["ankle"] + 1, off["wrist"] + 1) if off else (51.5, 40.5)
    if r0["done"] < 100 or r20["done"] < 100:
        bad.append("真实录制没有全部做完")
    if r0["ankle"] > an and not slack:                                                       # 最多比官方策略差 1 mm
        bad.append(f"脚踝 {r0['ankle']:.1f} mm，要不超过 {an:.1f}")
    if r0["wrist"] > wr:
        bad.append(f"手腕 {r0['wrist']:.1f} mm，要不超过 {wr:.1f}")
    if r20["acc"] > 1.2 * r0["acc"]:
        bad.append(f"电机晚 20 ms 时腿部加速度是 0 ms 的 {r20['acc'] / r0['acc']:.2f} 倍，要不超过 1.2")
    return bad


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("--ckpt", nargs="+", required=True, help="名字=检查点"); ap.add_argument("--out", required=True); ap.add_argument("--roto", default=None); ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--repeats", type=int, default=1); ap.add_argument("--randomize", action="store_true"); ap.add_argument("--lag_ms", type=float, default=None); ap.add_argument("--dir", default=None); ap.add_argument("--known", type=int, default=LIVE); ap.add_argument("--lead", type=int, default=0); ap.add_argument("--levels", nargs="+", default=None, help="真实录制考哪几档：W 或 W:s，已知 W 帧 = 缓冲 20W−5 ms，手臂再提前 s 帧"); a = ap.parse_args()
    if a.dir:
        return worker(a)
    v2 = os.path.exists(".improved") and "v2" in open(".improved").read(); a.levels = a.levels or ["4", "2"] + (["4:2", "4:4"] if v2 else [])
    out = os.path.abspath(a.out); tmp = out + ".parts"; os.makedirs(tmp, exist_ok=True); papers = [("real", os.path.join(HERE, "exam_real"))]
    if a.roto:
        ro = os.path.abspath(os.path.expanduser(a.roto)); h = os.path.join(tmp, "holdout"); os.makedirs(h, exist_ok=True); names = [x.strip() for x in open(os.path.join(ro, "lists", "holdout.txt"), encoding="utf-8") if x.strip()]
        for n in names:
            s = next((p for p in (os.path.join(ro, "holdout", n + ".npz"), os.path.join(ro, "clips", n + ".npz")) if os.path.exists(p)), None)
            if s and not os.path.lexists(os.path.join(h, n + ".npz")):
                os.symlink(s, os.path.join(h, n + ".npz"))
        if not glob.glob(os.path.join(h, "*.npz")):
            raise SystemExit(f"{ro} 里找不到考试片段")
        papers.append(("holdout", h))
    res = {}; print(f"{'策略':<12}{'卷子':<10}{'缓冲 ms 腿/手':>12}{'电机晚 ms':>8}{'做完 %':>8}{'进度 %':>8}{'脚踝 mm':>9}{'手腕 mm':>9}{'腿加速度':>9}{'腿抖 °':>8}", flush=True)
    for spec in a.ckpt:
        name, path = spec.split("=", 1); res[name] = {}; slack, early = longer(path)
        for paper, d, W in [(p, d, W) for p, d in papers for W in (a.levels if p == "real" else ["4"])]:
            for lag in (0, 20):
                w, s_ = (int(x) for x in (W + ":0").split(":")[:2]); w, s_ = w + slack, s_ + early; buf = f"{20 * w - 5}" + (f"/{20 * (w - s_) - 5}" if s_ else ""); key = f"{paper}_{lag}" if W == "4" else f"{paper}{W.replace(':', '-')}_{lag}" if slack else f"{paper}{buf.replace('/', '-')}_{lag}"; part = os.path.join(tmp, f"{name}_{key}.json"); rep = 1 if paper == "real" else 4
                cmd = [sys.executable, os.path.abspath(__file__), "--ckpt", f"{name}={os.path.abspath(path)}", "--out", part, "--dir", d, "--lag_ms", str(lag), "--device", a.device, "--repeats", str(rep), "--known", str(w), "--lead", str(s_)] + (["--randomize"] if paper == "holdout" else [])
                if os.path.exists(part) and os.path.getmtime(part) > max(os.path.getmtime(path), os.path.getmtime(__file__)):
                    cmd = [sys.executable, "-c", ""]                             # 这一场考过了
                r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)                       # 每场考试一个进程：仿真器的显存用完就还
                if r.returncode:
                    print(r.stdout[-3000:]); raise SystemExit(f"{name} 的 {paper} 没考成")
                R = json.load(open(part)); s = score(R); res[name][key] = dict(s, clips_detail={k: round(100 * float(np.mean(e["progress"])), 1) for k, e in R.items()})
                print(f"{name:<12}{paper:<10}{buf:>13}{lag:>10}{s['done']:>10.0f}{s['progress']:>10.1f}{s['ankle']:>10.1f}{s['wrist']:>10.1f}{s['acc']:>12.1f}{s['shake']:>10.2f}", flush=True)
        bad = verdict(res[name]["real_0"], res[name]["real_20"], res.get("官方", {}).get("real_0"), slack); res[name]["missed"] = bad; print(f"  {name}：" + ("真实录制这几条都达标" if not bad else "没达标：" + "；".join(bad)), flush=True)
        for k, v in res[name].items():
            if k == "holdout_0":
                low = sorted((p, n) for n, p in v["clips_detail"].items() if p < 95)
                print("  没做完的留出片段（平均进度 %）：" + ("，".join(f"{n.split('__', 1)[1][:46]} {p:.0f}" for p, n in low[:12]) or "没有"), flush=True)
    json.dump(res, open(out, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
