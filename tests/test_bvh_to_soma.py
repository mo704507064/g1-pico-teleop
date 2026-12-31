import numpy as np
import pytest
from scipy.spatial.transform import Rotation as Rot

from pico2g1 import bvh as B, bvh_to_soma as S, skeleton_inverse as SI

SOMA = [("Root", None, (0, 0, 0)), ("Hips", "Root", (0, 95, 0)), ("Spine1", "Hips", (5, 0.4, 0)), ("Spine2", "Spine1", (7, 0, 0)), ("Chest", "Spine2", (7, 0, 0)),
        ("Neck1", "Chest", (25, -1, 0)), ("Neck2", "Neck1", (6, 0, 0)), ("Head", "Neck2", (5, 0, 0)),
        ("LeftShoulder", "Chest", (22, 5, 2)), ("LeftArm", "LeftShoulder", (17, 0, 0)), ("LeftForeArm", "LeftArm", (26, 0, 0)), ("LeftHand", "LeftForeArm", (25, 0, 0)),
        ("RightShoulder", "Chest", (22, 5, -2)), ("RightArm", "RightShoulder", (-17, 0, 0)), ("RightForeArm", "RightArm", (-26, 0, 0)), ("RightHand", "RightForeArm", (-25, 0, 0)),
        ("LeftLeg", "Hips", (-9, 2.5, 12)), ("LeftShin", "LeftLeg", (43, 0, 0)), ("LeftFoot", "LeftShin", (42, 0, 0)), ("LeftToeBase", "LeftFoot", (13, 0, 0)),
        ("RightLeg", "Hips", (-9, 2.5, -12)), ("RightShin", "RightLeg", (-43, 0, 0)), ("RightFoot", "RightShin", (-42, 0, 0)), ("RightToeBase", "RightFoot", (-13, 0, 0))]
TO_SRC = {v: S.PRESETS["lafan1"][k] for k, v in S.PRESETS["soma"].items()}                      # SOMA 关节名 → 源骨架里的名字


def _write(path, joints, local, root_pos, frame_time=1 / 30, pos6=None):
    """joints: [(名字, 父, offset)]，父在前；local (T, J, 3, 3)；每个关节 ZYX 三个旋转通道，没有父的那个再加三个位置通道。"""
    kids = {n: [m for m, p, _ in joints if p == n] for n, _, _ in joints}; off = {n: o for n, _, o in joints}; lines = []
    def rec(n, d):
        t = "  " * d; ch = "CHANNELS 6 Xposition Yposition Zposition Zrotation Yrotation Xrotation" if (d == 0 or n in (pos6 or {})) else "CHANNELS 3 Zrotation Yrotation Xrotation"
        lines.extend([f"{t}{'ROOT' if d == 0 else 'JOINT'} {n}", t + "{", f"{t}  OFFSET {off[n][0]} {off[n][1]} {off[n][2]}", f"{t}  {ch}"])
        if kids[n]:
            for k in kids[n]:
                rec(k, d + 1)
        else:
            lines.extend([f"{t}  End Site", t + "  {", t + "    OFFSET 0 0 0", t + "  }"])
        lines.append(t + "}")
    rec(joints[0][0], 0)
    order = []                                                                                   # 文件里通道的顺序 = 深度优先
    def dfs(n):
        order.append(n)
        for k in kids[n]:
            dfs(k)
    dfs(joints[0][0]); names = [n for n, _, _ in joints]
    cols = [root_pos]
    for n in order:
        if n in (pos6 or {}):
            cols.append(pos6[n])
        cols.append(SI.euler_from_matrix(local[:, names.index(n)], "ZYX"))
    with open(path, "w") as f:
        f.write("HIERARCHY\n" + "\n".join(lines) + f"\nMOTION\nFrames: {len(local)}\nFrame Time: {frame_time:.6f}\n"); np.savetxt(f, np.concatenate(cols, 1), fmt="%.8f")


def test_conversion_recovers_a_motion_from_a_skeleton_with_other_axes_and_size(tmp_path):
    rng = np.random.default_rng(0); T = 240; names = [n for n, _, _ in SOMA]; J = len(names)
    # 一段 SOMA 动作：前一半腿不动（脚踩实），后一半全身随机平滑摆动；没有对应源关节的 Neck2、Root 不转
    rv = np.cumsum(rng.normal(0, 0.03, (T, J, 3)), axis=0); rv[:, names.index("Root")] = 0; rv[:, names.index("Neck2")] = 0
    legs = [i for i, n in enumerate(names) if any(k in n for k in ("Leg", "Shin", "Foot", "Toe"))]; rv[:T // 2, legs] = 0; rv[:T // 2, names.index("Hips")] = 0
    stand = Rot.from_euler("z", 90, degrees=True).as_matrix()                                    # 骨头沿本地 x：绕 z 转 90° 让 x 朝上（y）
    hang = {n: Rot.from_euler("z", 180, degrees=True).as_matrix() for n in ("LeftLeg", "RightLeg")}   # 腿相对骨盆朝下
    local = Rot.from_rotvec(rv.reshape(-1, 3)).as_matrix().reshape(T, J, 3, 3)
    local[:, names.index("Hips")] = stand @ local[:, names.index("Hips")]
    for n, Rn in hang.items():
        local[:, names.index(n)] = Rn @ local[:, names.index(n)] if n == "LeftLeg" else local[:, names.index(n)]
    bend = Rot.from_euler("z", 80, degrees=True).as_matrix()                                     # 脚踝弯过来，脚掌大致水平（不然“踩实时的上”和脚骨头同向，定不出朝向）
    for n in ("LeftFoot", "RightFoot"):
        local[:, names.index(n)] = bend @ local[:, names.index(n)]
    hips = np.tile([0.0, 95.0, 0.0], (T, 1)); hips[T // 2:] += np.cumsum(rng.normal(0, 0.2, (T - T // 2, 3)), axis=0)
    soma_path = tmp_path / "soma.bvh"
    _write(soma_path, SOMA, local, np.zeros((T, 3)), pos6={"Hips": hips})                        # 和真的 SOMA 文件一样：Root 六个通道全 0，Hips 自己带位置通道
    bm = B.load_bvh(str(soma_path)); pm, rm = B.fk(bm)
    # 源骨架：只留有对应的关节，尺寸 ×1.07，每个关节的本地坐标轴随机转一个固定的角度
    keep = [n for n in names if n in TO_SRC]; Q = {n: Rot.random(random_state=k).as_matrix() for k, n in enumerate(keep)}
    par = {}
    for n in keep:
        p = dict((a, b) for a, b, _ in SOMA)[n]
        while p is not None and p not in TO_SRC:
            p = dict((a, b) for a, b, _ in SOMA)[p]
        par[n] = p
    Rs = {n: rm[:, bm["names"].index(n)] @ Q[n].T for n in keep}
    src_joints, src_local = [], []
    for n in keep:
        p = par[n]
        o = (0, 0, 0) if p is None else tuple(1.07 * (Rs[p][0].T @ (pm[0, bm["names"].index(n)] - pm[0, bm["names"].index(p)])))
        src_joints.append((TO_SRC[n], None if p is None else TO_SRC[p], o)); src_local.append(Rs[n] if p is None else np.einsum("tji,tjk->tik", Rs[p], Rs[n]))
    src_path = tmp_path / "src.bvh"; _write(src_path, src_joints, np.stack(src_local, 1), 1.07 * pm[:, bm["names"].index("Hips")])
    bs = B.load_bvh(str(src_path))
    prof_m = S.make_profile([str(soma_path)], S.PRESETS["soma"], workers=1, printer=lambda *a: None)
    prof_s = S.make_profile([str(src_path)], S.PRESETS["lafan1"], workers=1, printer=lambda *a: None)
    sk = SI.skeleton_of(bm, SI.header_text(str(soma_path)))
    Lr, hips_out, info = S.convert_clip(bs, bm, sk, prof_s, prof_m)
    assert abs(info["scale"] - 1 / 1.07) < 1e-6 and max(info["calib_resid_deg"].values()) < 0.05
    out = tmp_path / "out.bvh"; SI.write_bvh(str(out), sk, Lr, hips_out, bs["frame_time"])
    po, ro = B.fk(B.load_bvh(str(out)))
    for n in keep:                                                                               # 每个有对应的关节：位置和朝向都回到原来的 SOMA 动作
        j = bm["names"].index(n)
        assert np.abs(po[:, j] - pm[:, j]).max() < 0.02, n                                       # 厘米
        ang = np.degrees(np.arccos(np.clip((np.einsum("tii->t", np.einsum("tji,tjk->tik", rm[:, j], ro[:, j])) - 1) / 2, -1, 1)))
        assert ang.max() < 0.05, (n, ang.max())
    chk = S.check_clip(bs, B.load_bvh(str(out)), prof_s, prof_m)
    assert chk["ankle_rms_mm"] < 0.5 and max(chk["bone_dir_deg"].values()) < 0.05


def test_frame_cuts_csv_and_presets(tmp_path):
    f = tmp_path / "Frame_Cuts.csv"
    f.write_text("STYLE_NAME,BR_START,BR_STOP,FW_START,FW_STOP,TR1_START,TR1_STOP\nAeroplane,100,2000,50,3000,N/A,N/A\nNeutral,0,1500,10,2500,5,900\n")
    cuts = S.read_frame_cuts(str(f))
    assert cuts["Aeroplane_BR"] == (100, 2000) and cuts["Neutral_TR1"] == (5, 900) and "Aeroplane_TR1" not in cuts
    for name in ("soma", "lafan1", "100style"):                              # 每套对应表的角色齐全、左右成对
        m = S.load_map(name)
        assert set(m) == set(S.PRESETS["soma"]) and all(m["l_" + k[2:]] != m[k] for k in m if k.startswith("r_"))
