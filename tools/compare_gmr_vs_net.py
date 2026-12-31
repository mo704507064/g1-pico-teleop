"""同一段真实 PICO 录制上，GMR（现有做法：逐样本求解 + 缓冲区重采样）和重定向网络各出一份 50 Hz 的机器人参考，逐项对比。"""
import sys, time, json, warnings, numpy as np, torch, mujoco
warnings.filterwarnings("ignore")
sys.path.insert(0, "/home/claude/mytest"); sys.path.insert(0, "/home/claude/mytest/tools"); sys.path.insert(0, "/home/claude/ext/gmr_src/GMR")
from pico_raw_recording import load_raw, gmr_input_from_raw, sample_times_ns
import pico2g1.rotonet as RN, pico2g1.train_rotonet as TR
from pico2g1.model import make_net
from pico2g1.wrist import WristSolver, pico_hand_rotations
torch.set_num_threads(1)
REC, CK = sys.argv[1], sys.argv[2]            # 用法：compare_gmr_vs_net.py 录制.npz 网络.pt（路径在文件开头按本机情况改）
MJCF = "/home/claude/ext/roto_T800pro/assets/unitree_g1/g1_retarget.xml"
d = load_raw(REC); names = d["names"]; phases = d["phases"]
keep = np.concatenate([[True], np.any(np.abs(np.diff(d["body_pose"].reshape(len(d["body_pose"]), -1), axis=0)) > 0, axis=1)])
bp = d["body_pose"][keep]; phase = d["phase"][keep]
c = sample_times_ns(d["device_ts_ns"], d["recv_mono_ns"])[keep] * 1e-9; arr = d["recv_mono_ns"][keep] * 1e-9
t0 = c[0]; c, arr = c - t0, np.maximum.accumulate(arr - t0)
pos, quat = gmr_input_from_raw(bp)
print("samples %d (dropped %d repeats), %.1f s, mean rate %.1f Hz; arrival delay median %.1f ms, p99 %.1f ms" % (len(c), int((~keep).sum()), c[-1], (len(c) - 1) / c[-1], 1000 * np.median(arr - c), 1000 * np.percentile(arr - c, 99)))

m = TR.load_kinematic_model(MJCF)
bn = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) for b in range(1, m.nbody)]; jn = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(1, m.njnt)]
ank = [i for i, n in enumerate(bn) if "ankle_roll" in n]; legs = [i for i, n in enumerate(jn) if any(k in n for k in ("hip", "knee", "ankle"))]
ticks = np.arange(0.9, c[-1] - 0.05, RN.STEP_S); pi = np.searchsorted(arr, ticks, side="right") - 1
ok = pi >= 45; ticks, pi = ticks[ok], pi[ok]; tc = ticks - RN.COMMIT_S; N = len(ticks)
newest_age = ticks - c[pi]
print("ticks %d; newest sample older than 15 ms at %.1f%% of ticks" % (N, 100 * np.mean(newest_age > 0.015)))

# ---------------- 网络
ck = torch.load(CK, map_location="cpu", weights_only=False)
net = make_net(int(ck["K"]) * RN.F_DIMS[ck["feat"]] + ck["n_prev"] * RN.N_OUT + 1, RN.N_OUT, ck["d"], ck["layers"], ck.get("arch")); net.load_state_dict(ck["state"]); net.eval()
P = RN.pico_anat(pos, names); g, leg = RN.ground_height(P), float(np.median(RN.leg_length(P)))
t1 = time.perf_counter()
idx = pi[:, None] - np.arange(44)[None]; age = ticks[:, None] - c[idx]
sel = RN.pick_inputs(age, np.ones_like(age, bool)); ii = np.take_along_axis(idx, sel, 1)
X, fr = RN.window_features(P[ii], np.take_along_axis(age, sel, 1), np.full(N, g), np.full(N, leg), ck["feat"])
t_feat = (time.perf_counter() - t1) / N
q_free = TR.rollout_chain(net, ck, X, fr)                                   # 先不做支撑脚定根，量出这个网络输出里站立时脚的高度
zs = float(np.percentile(TR.body_positions(m, q_free[::5])[:, ank, 2], 5))
t1 = time.perf_counter(); q_net = TR.rollout_chain(net, ck, X, fr, TR.make_anchor(m, zs)); t_roll = (time.perf_counter() - t1) / N
S = WristSolver(mujoco.MjModel.from_xml_path(MJCF)); hits = 0; t1 = time.perf_counter()
for i in range(N):
    j = idx[i][np.argmin(np.abs(c[idx[i]] - tc[i]))]                        # 离这一帧时刻最近的已到达样本
    R = pico_hand_rotations(bp[j], names)
    q_net[i], hit = S.solve(q_net[i], R["left"], R["right"]); hits += hit["left"] or hit["right"]
    q_free[i], _ = S.solve(q_free[i], R["left"], R["right"])
t_wrist = (time.perf_counter() - t1) / N / 2
print("network: standing foot-link height in its output %.4f m (value stored in the file: %.4f); wrist at its range on %.1f%% of ticks" % (zs, float(ck["z_stand"]), 100 * hits / N))
print("network time per tick: features %.2f ms + network and foot anchoring %.2f ms + wrists %.2f ms = %.2f ms" % (1000 * t_feat, 1000 * t_roll, 1000 * t_wrist, 1000 * (t_feat + t_roll + t_wrist)))

# ---------------- GMR：每个样本解一次，再按缓冲区的规则取到同样的时刻
from general_motion_retargeting import GeneralMotionRetargeting as GMR
gmr = GMR(src_human="xrobot", tgt_robot="unitree_g1", actual_human_height=1.7, verbose=False)
qg = np.zeros((len(c), 36)); ts = np.zeros(len(c))
for k in range(len(c)):
    t1 = time.perf_counter(); qg[k] = gmr.retarget({n: (pos[k, j], quat[k, j]) for j, n in enumerate(names)}); ts[k] = time.perf_counter() - t1
q_gmr = TR._interp_irregular(tc, c, qg, pi)
print("GMR time per sample: median %.2f ms, p99 %.2f ms, max %.1f ms (one solve per PICO sample, %.0f per second)" % (1000 * np.median(ts), 1000 * np.percentile(ts, 99), 1000 * ts.max(), (len(c) - 1) / c[-1]))

# ---------------- 指标
Ph = np.stack([np.stack([np.interp(tc, c, P[:, a, k]) for k in range(3)], -1) for a in (RN.A["l_ankle"], RN.A["r_ankle"])], 1)        # 人的两个脚踝在各拍时刻的位置 (N, 2, 3)
Oh = np.stack([np.interp(tc, c, RN.body_origin(P)[:, k]) for k in range(3)], -1)
vh = np.linalg.norm(np.diff(Ph[..., :2], axis=0), axis=-1) / RN.STEP_S
planted = (vh < 0.03) & (Ph[1:, :, 2] < g + 0.03)                                                                                    # 人的这只脚踩实了：低，且水平速度 < 3 cm/s
tick_phase = phase[pi]

def metrics(q, mask):
    b = TR.body_positions(m, q)[:, ank]
    v = np.linalg.norm(np.diff(b[..., :2], axis=0), axis=-1) / RN.STEP_S
    pm = planted & mask[1:, None]
    dj = np.degrees(np.abs(np.diff(q[:, 7:], axis=0)))[mask[1:]]
    acc = np.diff(q[:, 7:][:, legs], 2, axis=0)[mask[2:]] / RN.STEP_S ** 2
    r = (b - q[:, None, :3])[mask]; h = (Ph - Oh[:, None])[mask]                                                                     # 脚踝相对根（机器人）/ 相对髋中点（人）
    res = []
    for f in range(2):                                                                                                               # 每只脚：找最合适的统一缩放和固定偏移，看剩下多少对不上
        hc, rc = h[:, f] - h[:, f].mean(0), r[:, f] - r[:, f].mean(0)
        s = (hc * rc).sum() / (hc * hc).sum(); res.append(rc - s * hc)
    return dict(slide=100 * v[pm].mean() if pm.any() else np.nan, skate=100 * np.mean(v[pm] > 0.05) if pm.any() else np.nan, n_planted=int(pm.sum()),
                acc=float(np.sqrt(np.mean(acc ** 2))), jump999=float(np.percentile(dj.max(1), 99.9)), jump_max=float(dj.max()), jumps10=int((dj.max(1) > 10).sum()),
                ankle_fit=1000 * float(np.sqrt(np.mean(np.concatenate(res) ** 2))))

rows = {"GMR + buffer": q_gmr, "network": q_net, "network, no foot anchoring": q_free}
print("\n%-34s %-28s %6s | %9s %9s | %10s | %8s %8s %6s | %9s" % ("phase", "method", "ticks", "slide", "skating", "leg accel", "jump99.9", "jump max", ">10deg", "ankle fit"))
print("%-34s %-28s %6s | %9s %9s | %10s | %8s %8s %6s | %9s" % ("", "", "", "cm/s", "% >5cm/s", "rad/s^2", "deg", "deg", "ticks", "mm"))
out = {}
for pid, pn in [(-1, "ALL")] + list(enumerate(phases)):
    mask = np.ones(N, bool) if pid < 0 else tick_phase == pid
    if mask.sum() < 100: continue
    for name, q in rows.items():
        r = metrics(q, mask); out[f"{pn}|{name}"] = r
        print("%-34s %-28s %6d | %9.2f %9.1f | %10.1f | %8.1f %8.1f %6d | %9.1f" % (pn[:32] if name == "GMR + buffer" else "", name, mask.sum(), r["slide"], r["skate"], r["acc"], r["jump999"], r["jump_max"], r["jumps10"], r["ankle_fit"]))
json.dump(out, open("/home/claude/roto_net_work/gmr_vs_net.json", "w"), ensure_ascii=False, indent=1)
np.savez_compressed("/home/claude/roto_net_work/gmr_vs_net_traj.npz", tc=tc, q_gmr=q_gmr, q_net=q_net, q_free=q_free, phase=tick_phase, planted=planted)
