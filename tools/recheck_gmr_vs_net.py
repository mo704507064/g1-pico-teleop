import sys, time, warnings, numpy as np, mujoco
warnings.filterwarnings("ignore")
sys.path.insert(0, "/home/claude/mytest"); sys.path.insert(0, "/home/claude/mytest/tools"); sys.path.insert(0, "/home/claude/ext/gmr_src/GMR")
from pico_raw_recording import load_raw, gmr_input_from_raw, sample_times_ns
import pico2g1.rotonet as RN, pico2g1.train_rotonet as TR
d = load_raw("/mnt/user-data/uploads/087ba0aa-pico_raw_20261218_164920.npz"); names = d["names"]
c = sample_times_ns(d["device_ts_ns"], d["recv_mono_ns"]) * 1e-9; arr = d["recv_mono_ns"] * 1e-9; t0 = c[0]; c, arr = c - t0, np.maximum.accumulate(arr - t0)
pos, quat = gmr_input_from_raw(d["body_pose"]); P = RN.pico_anat(pos, names)
z = np.load("gmr_vs_net_traj.npz"); tc, ph = z["tc"], z["phase"]
st = d["phase"] == 0
head = pos[st, names.index("Head"), 2]; floor = np.percentile(np.minimum(pos[:, names.index("Left_Foot"), 2], pos[:, names.index("Right_Foot"), 2]), 5)
print("operator: head joint %.3f m above the lowest foot point while standing; ankle standing height above that %.3f m; leg (thigh+shank) %.3f m" % (np.median(head) - floor, RN.ground_height(P) - floor, np.median(RN.leg_length(P))))
h_est = float(np.median(head) - floor + 0.10)
print("estimated body height (head joint + 0.10 m): %.2f m (the first comparison told GMR 1.70 m)" % h_est)
m = TR.load_kinematic_model("/home/claude/ext/roto_T800pro/assets/unitree_g1/g1_retarget.xml")
bn = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) for b in range(1, m.nbody)]; ank = [i for i, n in enumerate(bn) if "ankle_roll" in n]
pi = np.searchsorted(arr, tc + RN.COMMIT_S, side="right") - 1
from general_motion_retargeting import GeneralMotionRetargeting as GMR
runs = {"GMR, height 1.70": z["q_gmr"], "network": z["q_net"]}
if abs(h_est - 1.70) > 0.02:
    g = GMR(src_human="xrobot", tgt_robot="unitree_g1", actual_human_height=h_est, verbose=False); qg = np.zeros((len(c), 36))
    for k in range(len(c)):
        qg[k] = g.retarget({n: (pos[k, j], quat[k, j]) for j, n in enumerate(names)})
    runs["GMR, height %.2f" % h_est] = TR._interp_irregular(tc, c, qg, pi)
hum = lambda X, dl: np.stack([np.interp(tc + dl, c, X[:, k]) for k in range(3)], -1)
def resid(q, mk, dl=0.0):
    b = TR.body_positions(m, q)[:, ank]; O = hum(RN.body_origin(P), dl); out = []
    for f, a in enumerate(("l_ankle", "r_ankle")):
        h = (hum(P[:, RN.A[a]], dl) - O)[mk]; r = (b[:, f] - q[:, :3])[mk]
        hc, rc = h - h.mean(0), r - r.mean(0); s = (hc * rc).sum() / (hc * hc).sum(); out.append(rc - s * hc)
    return 1000 * float(np.sqrt(np.mean(np.concatenate(out) ** 2)))
sel = {"ALL": np.ones(len(tc), bool), "squat": ph == 3, "kicks": ph == 4, "jump": ph == 5, "walk": ph == 6, "run": ph == 7}
print("\nankle following residual, mm:      " + " ".join("%7s" % k for k in sel))
for n, q in runs.items():
    print("  %-30s " % n + " ".join("%7.1f" % resid(q, mk) for mk in sel.values()))
dyn = (ph >= 3) & (ph <= 7); lags = np.arange(-0.06, 0.0601, 0.005)
print("\ntime alignment check on the dynamic phases: residual if the robot frame for time t is compared with the operator at t + lag")
for n, q in runs.items():
    r = [resid(q, dyn, dl) for dl in lags]; i = int(np.argmin(r))
    print("  %-30s best lag %+4.0f ms (residual %.1f mm; at lag 0: %.1f mm)" % (n, 1000 * lags[i], r[i], r[len(lags) // 2]))
# 关节角直接比：两种方法的腿部关节角差多少（风格差别，不是谁对谁错）
jn = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(1, m.njnt)]
dq = np.degrees(z["q_net"][:, 7:] - z["q_gmr"][:, 7:])
for grp, keys in (("hip pitch", ("hip_pitch",)), ("hip roll", ("hip_roll",)), ("hip yaw", ("hip_yaw",)), ("knee", ("knee",)), ("ankle pitch", ("ankle_pitch",)), ("ankle roll", ("ankle_roll",)), ("waist", ("waist",))):
    ii = [i for i, x in enumerate(jn) if any(k in x for k in keys)]
    print("  network minus GMR, %-12s mean %+6.1f deg, rms %5.1f deg" % (grp, dq[:, ii].mean(), np.sqrt((dq[:, ii] ** 2).mean())))
print("  root height: network %.3f m, GMR %.3f m (standing phase median)" % (np.median(z["q_net"][ph == 0, 2]), np.median(z["q_gmr"][ph == 0, 2])))
