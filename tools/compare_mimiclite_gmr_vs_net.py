"""真实 PICO 录制上：MimicLite 部署链路里的 GMR（sim2real/teleop/pico_retarget_pub.py + rl_policy/utils/motion_buffer.py 的做法）对比重定向网络。

MimicLite 这一侧照它的代码走：
  发布端按固定频率（默认 30 Hz）取“当时最新到达的样本”→ 整体竖直平移（前 30 帧定下来，让最低的点在 0.01 m）→ GMR(xrobot → unitree_g1, offset_to_ground=False)
  → 带样本时间戳发布；策略端按时间戳线性插值取“当前时刻 − 容错（默认 40 ms）”的帧，超出最新一帧就停在最新一帧。
没有照搬的一处：它开始遥操作时对人体做的水平平移和转向对齐（刚体变换，不改变姿态解）。
"""
import sys, time, json, warnings, numpy as np, torch, mujoco
warnings.filterwarnings("ignore")
sys.path.insert(0, "/home/claude/mytest"); sys.path.insert(0, "/home/claude/mytest/tools"); sys.path.insert(0, "/home/claude/ext/gmr_src/GMR")
from pico_raw_recording import load_raw, gmr_input_from_raw, sample_times_ns
import pico2g1.rotonet as RN, pico2g1.train_rotonet as TR
from pico2g1.model import make_net
from pico2g1.wrist import WristSolver, pico_hand_rotations
from general_motion_retargeting import GeneralMotionRetargeting as GMR
torch.set_num_threads(1)
REC = sys.argv[1]; CKS = [a for a in sys.argv[2:] if not a.startswith("--")]; HEIGHT = 1.69
SHIFTS = (0.0, 0.005, 0.010, 0.015)                     # 发布端和策略端两个时钟的相位是任意的：策略节拍错开这几个量各算一遍再平均
MJCF = "/home/claude/ext/roto_T800pro/assets/unitree_g1/g1_retarget.xml"
d = load_raw(REC); names = d["names"]; phases = d["phases"]; bp = d["body_pose"]; phase = d["phase"]
c = sample_times_ns(d["device_ts_ns"], d["recv_mono_ns"]) * 1e-9; arr = d["recv_mono_ns"] * 1e-9
t0 = c[0]; c, arr = c - t0, np.maximum.accumulate(arr - t0)
pos, quat = gmr_input_from_raw(bp)
P = RN.pico_anat(pos, names)
if "--no-foot-calib" not in sys.argv:                    # 站立标定脚部：左右小腿调成一样长、脚平放时的方向对到训练骨架上（只影响网络的输入，GMR 用的是原始数据）
    cal = RN.calibrate_feet(P[phase == 0]); P = RN.apply_foot_calibration(P, cal)
    print("foot calibration from the opening standing phase: shank left %.1f / right %.1f mm (made equal); ankle-to-toe line pointed down more than the training skeleton's flat foot by left %+.1f / right %+.1f deg (removed)" % (1000 * cal["shank"][0], 1000 * cal["shank"][1], *np.degrees(cal["pitch"])))
leg = float(np.median(RN.leg_length(P)))
g_all = RN.ground_height(P); g = RN.ground_height(P[phase == 0]) if "--ground-all" not in sys.argv else g_all   # 站立时脚踝的高度：默认只用开头“站直不动”那一段来量
print("standing ankle height: from the opening standing phase %.4f m, from the whole recording %.4f m (difference %.1f mm); using %.4f" % (RN.ground_height(P[phase == 0]), g_all, 1000 * (RN.ground_height(P[phase == 0]) - g_all), g))
if "--foot-hold" in sys.argv:                            # 踩着的脚不让滑（pico2g1/foot_hold.py；真机程序默认开着）
    from pico2g1.foot_hold import hold_all
    P = hold_all(c, P, g)
m = TR.load_kinematic_model(MJCF)
bn = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) for b in range(1, m.nbody)]; jn = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(1, m.njnt)]
ank = [i for i, n in enumerate(bn) if "ankle_roll" in n]; legs = [i for i, n in enumerate(jn) if any(k in n for k in ("hip", "knee", "ankle"))]
ticks = np.arange(0.9, c[-1] - 0.05, RN.STEP_S); pi = np.searchsorted(arr, ticks, side="right") - 1
ok = pi >= 45; ticks, pi = ticks[ok], pi[ok]; N = len(ticks); tick_phase = phase[pi]

def mimiclite_gmr(hz, tol):
    """返回各拍的 qpos (N, 36)、各拍对应的时刻、统计。"""
    r = GMR(src_human="xrobot", tgt_robot="unitree_g1", actual_human_height=HEIGHT, verbose=False)
    pub = np.arange(arr[0] + 0.01, c[-1], 1.0 / hz); ks = np.searchsorted(arr, pub, side="right") - 1
    z_off = 0.0; ts, avail, Q, dur = [], [], [], []; rep = 0
    for j, k in enumerate(ks):
        if j < 30:
            z_off = 0.01 - float(pos[k, :, 2].min())                                   # “bootstrap”：前 30 帧每帧更新，之后固定
        p = pos[k].copy(); p[:, 2] += z_off
        t1 = time.perf_counter(); q = r.retarget({n: (p[i], quat[k, i]) for i, n in enumerate(names)}, offset_to_ground=False).copy(); dt = time.perf_counter() - t1
        dur.append(dt)
        if ts and c[k] <= ts[-1]:
            rep += 1; Q[-1] = q; avail[-1] = pub[j] + dt; continue                     # 没有新样本：同一个时间戳又解了一次，留后一次
        ts.append(c[k]); avail.append(pub[j] + dt); Q.append(q)
    ts, avail, Q = np.array(ts), np.array(avail), np.array(Q); dur = np.array(dur)
    def read(tol_, sh=0.0):
        tk = ticks + sh; n_av = np.searchsorted(avail, tk, side="right"); tgt = tk - tol_
        last = ts[np.maximum(n_av - 1, 0)]; tq = np.clip(tgt, ts[0], last)
        hi = np.clip(np.searchsorted(ts, tq, side="right"), 1, np.maximum(n_av - 1, 1)); lo = hi - 1
        a = np.clip((tq - ts[lo]) / np.maximum(ts[hi] - ts[lo], 1e-9), 0, 1)[:, None]
        q0, q1 = Q[lo], Q[hi].copy(); sgn = np.sign((q0[:, 3:7] * q1[:, 3:7]).sum(1, keepdims=True)); q1[:, 3:7] *= np.where(sgn == 0, 1, sgn)
        q = (1 - a) * q0 + a * q1; q[:, 3:7] /= np.linalg.norm(q[:, 3:7], axis=1, keepdims=True)
        return q, tq, tgt > last + 1e-6, tk - last
    rd = [read(tol, sh) for sh in SHIFTS]; need = np.concatenate([r[3] for r in rd])
    st = dict(solves=len(dur), solve_med_ms=1000 * float(np.median(dur)), solve_p99_ms=1000 * float(np.percentile(dur, 99)), solve_max_ms=1000 * float(dur.max()), per_second_ms=1000 * float(dur.sum() / (pub[-1] - pub[0])),
              repeats=rep, hold_share_at_tol=float(np.mean([r[2].mean() for r in rd])), hold_share_at_15ms=float(np.mean([read(0.015, sh)[2].mean() for sh in SHIFTS])),
              need_med_ms=1000 * float(np.median(need)), need_p99_ms=1000 * float(np.percentile(need, 99)), z_off=z_off)
    return [(r[0], r[1]) for r in rd], st

def network(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    net = make_net(int(ck["K"]) * RN.F_DIMS[ck["feat"]] + ck["n_prev"] * RN.N_OUT + 1, RN.N_OUT, ck["d"], ck["layers"], ck.get("arch")); net.load_state_dict(ck["state"]); net.eval()
    idx = pi[:, None] - np.arange(44)[None]; age = ticks[:, None] - c[idx]
    sel = RN.pick_inputs(age, np.ones_like(age, bool)); ii = np.take_along_axis(idx, sel, 1); ages = np.take_along_axis(age, sel, 1)
    yaw_t = RN.tick_yaw(ck, P, c, ii[:, -1])                                               # 用连续朝向训练的网络：各拍的坐标系朝向
    feats = lambda g_, n=N: RN.window_features(P[ii[:n]], ages[:n], np.full(n, g_), np.full(n, leg), ck["feat"], yaw=None if yaw_t is None else yaw_t[:n])
    # 站立标定：开头站直的那几秒里，调“站立时脚踝高度”这个量，直到网络输出的脚的高度等于训练数据里站立时的脚高。
    # （训练时这个量是每段动作里脚踝高度的第 5 百分位，随片段内容而变；真实录制上直接照搬同一规则会差出 1–3 cm。）
    z_tgt = float(ck["z_stand"]) if float(ck["z_stand"]) > 0.02 else 0.0367            # 旧文件里的值取错了数据集，用训练日志里 BONES-SEED 的 36.7 mm
    n_cal = int(min(250, (tick_phase == 0).sum() - 5))
    foot = lambda g_: float(np.median(TR.body_positions(m, TR.rollout_chain(net, ck, *feats(g_, n_cal))[50:])[:, ank, 2]))
    g0 = RN.ground_height(P[phase == 0]); f0 = foot(g0); g1 = g0 - 0.02; f1 = foot(g1)
    for _ in range(8):                                                                  # 割线法；脚贴近地面时输出对这个量不太敏感，多迭代几次，到 0.5 mm 以内为止
        if abs(f1 - z_tgt) < 5e-4 or abs(f1 - f0) < 1e-6:
            break
        g2 = float(np.clip(g1 + (z_tgt - f1) * (g1 - g0) / (f1 - f0), g1 - 0.03, g1 + 0.03)); g0, f0, g1, f1 = g1, f1, g2, foot(g2)
    g_net = g1
    t1 = time.perf_counter(); X, fr = feats(g_net); t_feat = time.perf_counter() - t1
    t1 = time.perf_counter(); q = TR.rollout_chain(net, ck, X, fr, TR.make_anchor(m, z_tgt)); t_roll = time.perf_counter() - t1; zs = z_tgt
    # 有的网络对“站立时脚踝高度”这个输入在一段范围内没有反应，上面的标定调不动。这时改在输出上修：站立那一段量出脚高，整段的根高度减去多出来的常数。
    z_shift = 0.0
    if abs(f1 - z_tgt) > 0.002:
        n0 = int(min(250, (tick_phase == 0).sum() - 5)); z_shift = z_tgt - float(np.median(TR.body_positions(m, q[50:n0])[:, ank, 2])); q[:, 2] += z_shift
        print("  the ground input could not bring the standing foot height to the target (%.1f mm vs %.1f); shifting the whole output vertically by %+.1f mm instead" % (1000 * f1, 1000 * z_tgt, 1000 * z_shift))
    print("  ground calibration while standing: ankle height set to %.4f m (opening standing phase measures %.4f, whole recording %.4f); robot foot then stands at %.1f mm (target %.1f)" % (g_net, RN.ground_height(P[phase == 0]), g_all, 1000 * f1, 1000 * z_tgt))
    if "--leg-guard" in sys.argv:                                                       # 腿的保护修正（pico2g1/leg_guard.py）：只在网络的脚踝明显偏离人的脚踝时介入
        from pico2g1 import leg_guard
        t1 = time.perf_counter(); q, act = leg_guard.run(m, q, leg_guard.points_at(c, P, ticks - RN.COMMIT_S, last=pi), float(ck["k_len"]) / leg); t_roll += time.perf_counter() - t1
        print("  leg guard acts on %.2f%% of ticks (fully on %.2f%%)" % (100 * np.mean(act > 0), 100 * np.mean(act > 0.99)))
    S = WristSolver(mujoco.MjModel.from_xml_path(MJCF)); tc = ticks - RN.COMMIT_S; t1 = time.perf_counter(); hits = 0
    for i in range(N):
        j = idx[i][np.argmin(np.abs(c[idx[i]] - tc[i]))]; R = pico_hand_rotations(bp[j], names)
        q[i], hit = S.solve(q[i], R["left"], R["right"]); hits += hit["left"] or hit["right"]
    t_w = time.perf_counter() - t1
    return [(q, tc)], dict(per_tick_ms=1000 * (t_feat + t_roll + t_w) / N, per_second_ms=1000 * (t_feat + t_roll + t_w) / N * 50, z_stand_used=zs, wrist_limit_share=hits / N, step=int(ck.get("step", -1)))

def metrics(q, tq, mask):
    it = lambda X: np.stack([np.interp(tq, c, X[:, k]) for k in range(3)], -1)
    Ph = np.stack([it(P[:, RN.A["l_ankle"]]), it(P[:, RN.A["r_ankle"]])], 1); Oh = it(RN.body_origin(P))
    vh = np.linalg.norm(np.diff(Ph[..., :2], axis=0), axis=-1) / RN.STEP_S
    pm = (vh < 0.03) & (Ph[1:, :, 2] < g + 0.03) & mask[1:, None]                         # 人的这只脚踩实了
    b = TR.body_positions(m, q)[:, ank]; v = np.linalg.norm(np.diff(b[..., :2], axis=0), axis=-1) / RN.STEP_S
    dj = np.degrees(np.abs(np.diff(q[:, 7:], axis=0)))[mask[1:]]
    acc = np.diff(q[:, 7:][:, legs], 2, axis=0)[mask[2:]] / RN.STEP_S ** 2
    r = (b - q[:, None, :3])[mask]; h = (Ph - Oh[:, None])[mask]; res = []
    for f in range(2):
        hc, rc = h[:, f] - h[:, f].mean(0), r[:, f] - r[:, f].mean(0); s = (hc * rc).sum() / (hc * hc).sum(); res.append(rc - s * hc)
    zf = b[1:, :, 2][pm]
    knee = np.degrees(q[mask][:, [7 + i for i, n in enumerate(jn) if "knee" in n]])
    return dict(slide=100 * float(v[pm].mean()), skate=100 * float(np.mean(v[pm] > 0.05)), acc=float(np.sqrt(np.mean(acc ** 2))), jump_max=float(dj.max()), jumps10=int((dj.max(1) > 10).sum()),
                ankle_fit=1000 * float(np.sqrt(np.mean(np.concatenate(res) ** 2))), foot_z_med=1000 * float(np.median(zf)), foot_z_p5=1000 * float(np.percentile(zf, 5)), foot_z_p95=1000 * float(np.percentile(zf, 95)),
                knee_at_limit=100 * float(np.mean(knee < -4.5)), knee_med=float(np.median(knee)))

runs = {}
HZS = [float(a.split("=")[1]) for a in sys.argv if a.startswith("--hz=")] or [30, 50]      # 发布频率，可给多个：--hz=80 --hz=50
for hz in HZS:
    qs, st = mimiclite_gmr(hz, 0.040); runs[f"MimicLite GMR, publish {hz:.0f} Hz"] = (qs, st)
    print(f"MimicLite GMR at {hz:.0f} Hz: {st['solves']} solves, per solve median {st['solve_med_ms']:.2f} ms, p99 {st['solve_p99_ms']:.2f}, max {st['solve_max_ms']:.1f}; per second {st['per_second_ms']:.0f} ms; re-solved same sample {st['repeats']} times; "
          f"newest usable frame is behind the tick by median {st['need_med_ms']:.0f} ms, p99 {st['need_p99_ms']:.0f} ms; buffer holds its last frame on {100 * st['hold_share_at_tol']:.1f}% of ticks at 40 ms tolerance, {100 * st['hold_share_at_15ms']:.1f}% at 15 ms")
for pth in CKS:
    qs, st = network(pth); nm = "network " + pth.split("-")[-1].replace("rotonet_", "").replace(".pt", ""); runs[nm] = (qs, st)
    print(f"{nm}: per tick {st['per_tick_ms']:.2f} ms, per second {st['per_second_ms']:.0f} ms; standing foot height used for anchoring {1000 * st['z_stand_used']:.1f} mm; wrist at range on {100 * st['wrist_limit_share']:.1f}% of ticks")
hdr = "%-30s %-30s | %6s %7s | %7s | %8s %6s | %9s | %19s | %8s" % ("phase", "method", "slide", "skating", "leg acc", "jump max", ">10deg", "ankle fit", "planted foot height", "knee<lim")
print("\n" + hdr); print("%-30s %-30s | %6s %7s | %7s | %8s %6s | %9s | %19s | %8s" % ("", "", "cm/s", "%", "rad/s^2", "deg", "ticks", "mm", "med (p5..p95) mm", "% time"))
out = {}
for pid, pn in [(-1, "ALL")] + list(enumerate(phases)):
    mask = np.ones(N, bool) if pid < 0 else tick_phase == pid
    if mask.sum() < 100: continue
    for k, (name, (qs, st)) in enumerate(runs.items()):
        rs = [metrics(q, tq, mask) for q, tq in qs]; r = {kk: (max if kk == "jump_max" else np.mean)([x[kk] for x in rs]) for kk in rs[0]}; out[f"{pn}|{name}"] = r
        print("%-30s %-30s | %6.2f %7.1f | %7.1f | %8.1f %6.0f | %9.1f | %5.0f (%4.0f..%4.0f)   | %8.1f" % (pn[:28] if k == 0 else "", name, r["slide"], r["skate"], r["acc"], r["jump_max"], r["jumps10"], r["ankle_fit"], r["foot_z_med"], r["foot_z_p5"], r["foot_z_p95"], r["knee_at_limit"]))
json.dump(dict(metrics=out, stats={k: v[1] for k, v in runs.items()}), open("/home/claude/roto_net_work/mimiclite_gmr_vs_net.json", "w"), ensure_ascii=False, indent=1)
np.savez_compressed("/home/claude/roto_net_work/mimiclite_gmr_vs_net_traj.npz", phase=tick_phase, names=np.array(list(runs)), **{("q%d" % i): v[0][0][0] for i, v in enumerate(runs.values())}, **{("t%d" % i): v[0][0][1] for i, v in enumerate(runs.values())})
