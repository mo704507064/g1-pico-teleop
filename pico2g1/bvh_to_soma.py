"""把别的人体骨架的 BVH 动作（LAFAN1、100STYLE……）换到 BONES-SEED 的 SOMA 骨架上，写成 roto 能直接读的 BVH。

为什么不能直接抄关节角：每种骨架里各关节自己的坐标轴怎么摆是各家的约定，文件里不写（LAFAN1 的骨头全沿本地 x 轴）。
这里不靠任何人为约定，只用两类信息把每个关节的“本地坐标轴之间的固定换算” C 定出来：

  1. 骨头方向：关节到它的子关节的方向，在各自的本地坐标系里是骨架文件里的 OFFSET，两边一一对应（准确）。
  2. 解剖方向：从动作数据本身统计出来的、在本地坐标系里固定不变的方向，两套骨架用同一个算法各算各的：
       膝、肘的转轴  大腿方向 × 小腿方向（上臂 × 前臂），弯得越多权重越大；
       脚踩平时的“上”  脚几乎不动且贴近地面的那些帧里，世界的竖直方向；
       骨盆、胸  站直的那些帧里世界的竖直方向（各家骨架的骨盆关节放的位置不一样，不能直接比骨头方向）；
       腰、脖子、头、锁骨、手、脚趾  相对骨盆 / 双肩 / 前臂的平均朝向（长时间平均下来不扭）。
  有了 C：SOMA 关节的全局朝向 = 源关节的全局朝向 · C。骨盆位置按腿长比缩放，并让两个髋关节的中点对齐。

    python -m pico2g1.bvh_to_soma profile --bvh-root DIR --preset lafan1 --out lafan1_profile.json
    python -m pico2g1.bvh_to_soma profile --bvh-root BONES_SEED_BVH --preset soma --out soma_profile.json --clips 300
    python -m pico2g1.bvh_to_soma convert --src-root DIR --preset lafan1 --src-profile lafan1_profile.json \
        --soma-profile soma_profile.json --soma-bvh ONE_BONES_SEED.bvh --out OUT --name lafan1 [--workers N]
    python -m pico2g1.bvh_to_soma inspect FILE.bvh            # 打印骨架结构（给新数据集写关节对应表时用）
"""
import argparse, glob, json, os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np

from . import bvh as B

SIDES = (("l_", "Left"), ("r_", "Right"))


def _sided(d):
    out = {}
    for k, v in d.items():
        if k.startswith("s_"):
            for p, word in SIDES:
                out[p + k[2:]] = v.replace("*", word)
        else:
            out[k] = v
    return out


PRESETS = {                                                            # 角色 → 关节名；s_ 开头的左右各一个（* 换成 Left / Right）
    "soma": _sided(dict(pelvis="Hips", spine0="Spine1", spine1="Spine2", chest="Chest", neck="Neck1", head="Head", s_clav="*Shoulder", s_uarm="*Arm",
                        s_farm="*ForeArm", s_hand="*Hand", s_thigh="*Leg", s_shin="*Shin", s_foot="*Foot", s_toe="*ToeBase")),
    "lafan1": _sided(dict(pelvis="Hips", spine0="Spine", spine1="Spine1", chest="Spine2", neck="Neck", head="Head", s_clav="*Shoulder", s_uarm="*Arm",
                          s_farm="*ForeArm", s_hand="*Hand", s_thigh="*UpLeg", s_shin="*Leg", s_foot="*Foot", s_toe="*Toe")),
    # 100STYLE：脊柱有 Chest..Chest4 四节，带着两个锁骨的是 Chest4；没列出来的 Chest3 不用单独对应（它的转动已经含在 Chest4 的朝向里）
    "100style": _sided(dict(pelvis="Hips", spine0="Chest", spine1="Chest2", chest="Chest4", neck="Neck", head="Head", s_clav="*Collar", s_uarm="*Shoulder",
                            s_farm="*Elbow", s_hand="*Wrist", s_thigh="*Hip", s_shin="*Knee", s_foot="*Ankle", s_toe="*Toe")),
}
CHILDREN = {"pelvis": ["l_thigh", "r_thigh", "spine0"], "spine0": ["spine1"], "spine1": ["chest"], "chest": ["neck", "l_clav", "r_clav"], "neck": ["head"]}
for _p in ("l_", "r_"):
    CHILDREN.update({_p + "clav": [_p + "uarm"], _p + "uarm": [_p + "farm"], _p + "farm": [_p + "hand"], _p + "thigh": [_p + "shin"], _p + "shin": [_p + "foot"], _p + "foot": [_p + "toe"]})
LATERAL = {"pelvis": ("l_thigh", "r_thigh"), "chest": ("l_clav", "r_clav")}   # 骨盆、胸：左右方向取两侧关节的连线（准确），上下方向取“站直时的竖直方向”（统计）
W_BONE, W_STAT = 10.0, 1.0
FLAT_FIRST = ("foot", "toe")      # 脚和脚趾：以“踩平时的上”为准（权重高），骨头方向只用来定脚尖朝哪边。
#   各家骨架的脚趾关节放的高低不一样，脚骨头（脚踝→脚趾关节）相对脚底的俯仰就不一样；要是优先对齐骨头方向，
#   脚底就会跟着歪（100STYLE 对 SOMA 差 6.7°，roto 解出来机器人的脚也斜着，脚踝悬高了约 14 mm）。


def load_map(preset):
    if preset in PRESETS:
        return dict(PRESETS[preset])
    return _sided(json.load(open(preset, encoding="utf-8")))


def roles_of(b, rmap):
    """角色 → 关节下标。缺的角色报错并列出文件里有的关节名。"""
    idx = {}
    for r, n in rmap.items():
        if n not in b["names"]:
            raise ValueError(f"骨架里没有关节 {n}（角色 {r}）。文件里的关节：{[x for x in b['names'] if not x.endswith('_end')]}")
        idx[r] = b["names"].index(n)
    return idx


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def up_axis(pos, idx):
    """竖直轴是哪一个：头比骨盆高得最多的那个坐标轴。"""
    return int(np.argmax(np.abs(np.median(pos[:, idx["head"]] - pos[:, idx["pelvis"]], axis=0))))


def rest_dir(b, j, k):
    """静止姿态（所有旋转为 0）下，关节 j 到它的后代 k 的向量，在 j 的本地坐标系里。"""
    v = np.zeros(3)
    while k != j:
        v += b["offsets"][k]; k = int(b["parents"][k])
        if k < 0:
            raise ValueError("k 不是 j 的后代")
    return v


def leg_length(b, idx):
    return 0.5 * sum(np.linalg.norm(rest_dir(b, idx[p + "thigh"], idx[p + "shin"])) + np.linalg.norm(rest_dir(b, idx[p + "shin"], idx[p + "foot"])) for p in ("l_", "r_"))


def clip_stats(b, rmap, stride=2):
    """一段动作里各角色的“解剖方向”在本地坐标系里的加权和：{角色: {方向名: 向量}}。"""
    idx = roles_of(b, rmap)
    pos, rot = B.fk(b, slice(0, None, stride))
    if len(pos) < 10:
        return {}
    ua = up_axis(pos, idx); up = np.zeros(3); up[ua] = 1.0 if np.median(pos[:, idx["head"], ua] - pos[:, idx["pelvis"], ua]) > 0 else -1.0
    P = lambda r: pos[:, idx[r]]
    loc = lambda r, v: np.einsum("tji,tj->ti", rot[:, idx[r]], v)          # 世界向量 → 角色 r 的本地坐标系
    S = {r: {} for r in idx}
    add = lambda r, name, v, w=None: S[r].__setitem__(name, (loc(r, v) * (1.0 if w is None else w[:, None])).sum(0))
    lat_p = _unit(P("l_thigh") - P("r_thigh")); lat_s = _unit(P("l_uarm") - P("r_uarm")); torso = _unit(P("neck") - P("pelvis"))
    L = leg_length(b, idx); dt = b["frame_time"] * stride; floor = np.percentile(np.minimum(P("l_toe")[:, ua], P("r_toe")[:, ua]) * up[ua], 2)
    h = lambda r: P(r)[:, ua] * up[ua] - floor
    tall = ((h("head") > 0.93 * np.percentile(h("head"), 95)) & (h("pelvis") > 0.93 * np.percentile(h("pelvis"), 95))).astype(float)   # 站直：头和骨盆都接近这一段里的最高处
    upv = np.tile(up, (len(pos), 1))
    add("pelvis", "up", upv, tall); add("chest", "up", upv, tall)
    for r in ("spine0", "spine1"):
        if r in idx:
            add(r, "lat", lat_p)
    add("neck", "lat", lat_s); add("head", "lat", lat_s); add("head", "neck", _unit(P("head") - P("neck")))
    for p in ("l_", "r_"):
        add(p + "clav", "torso", torso)
        u, f = _unit(P(p + "farm") - P(p + "uarm")), _unit(P(p + "hand") - P(p + "farm")); a = np.cross(u, f)
        for r in ("uarm", "farm", "hand"):
            add(p + r, "hinge", a)
        add(p + "hand", "forearm", f)
        u, f = _unit(P(p + "shin") - P(p + "thigh")), _unit(P(p + "foot") - P(p + "shin")); a = np.cross(u, f)
        for r in ("thigh", "shin"):
            add(p + r, "hinge", a)
        v = np.linalg.norm(np.diff(P(p + "foot"), axis=0, prepend=P(p + "foot")[:1]), axis=1) / dt
        planted = ((v < 0.05 * L) & (P(p + "toe")[:, ua] * up[ua] < floor + 0.08 * L)).astype(float)   # 脚踝几乎不动、脚尖贴近地面
        add(p + "foot", "up", upv, planted); add(p + "toe", "up", upv, planted); add(p + "toe", "foot", _unit(P(p + "toe") - P(p + "foot")), planted)
    return {r: {k: v.tolist() for k, v in d.items()} for r, d in S.items() if d}


def _stats_job(job):
    path, rmap, max_frames = job
    try:
        return clip_stats(B.load_bvh(path, max_frames=max_frames), rmap)
    except Exception as e:
        return {"__error__": f"{os.path.basename(path)}: {type(e).__name__}: {e}"}


def make_profile(files, rmap, workers=1, max_frames=6000, printer=print):
    tot, n_ok, errs = {}, 0, []
    jobs = [(f, rmap, max_frames) for f in files]
    it = map(_stats_job, jobs) if workers <= 1 else ProcessPoolExecutor(workers).map(_stats_job, jobs, chunksize=4)
    for s in it:
        if "__error__" in s:
            errs.append(s["__error__"]); continue
        n_ok += bool(s)
        for r, d in s.items():
            for k, v in d.items():
                tot.setdefault(r, {}).setdefault(k, np.zeros(3)); tot[r][k] += np.asarray(v)
    if errs:
        printer(f"  {len(errs)} 个文件读不了，例如：{errs[0]}")
    prof = {r: {k: _unit(v).tolist() for k, v in d.items()} for r, d in tot.items()}
    strength = {r: {k: float(np.linalg.norm(v)) for k, v in d.items()} for r, d in tot.items()}
    return dict(roles=rmap, dirs=prof, strength=strength, clips=n_ok)


def calibrate(b_src, b_soma, prof_src, prof_soma):
    """每个角色的固定换算 C（3×3）：SOMA 本地向量 → 源骨架本地向量。返回 {角色: C} 和各角色的残差（度）。"""
    i_s, i_m = roles_of(b_src, prof_src["roles"]), roles_of(b_soma, prof_soma["roles"])
    C, resid = {}, {}
    for r in i_m:
        if r not in i_s:
            continue
        a, c, w = [], [], []                                                 # a：SOMA 本地方向，c：源本地方向
        if r in LATERAL:
            l, rr = LATERAL[r]
            a.append(_unit(rest_dir(b_soma, i_m[r], i_m[l]) - rest_dir(b_soma, i_m[r], i_m[rr]))); c.append(_unit(rest_dir(b_src, i_s[r], i_s[l]) - rest_dir(b_src, i_s[r], i_s[rr]))); w.append(W_BONE)
        for ch in ([] if r in LATERAL else CHILDREN.get(r, [])):
            if ch in i_s and ch in i_m:
                a.append(_unit(rest_dir(b_soma, i_m[r], i_m[ch]))); c.append(_unit(rest_dir(b_src, i_s[r], i_s[ch]))); w.append(W_STAT if r.endswith(FLAT_FIRST) else W_BONE)
        for k, v in prof_soma["dirs"].get(r, {}).items():
            if k in prof_src["dirs"].get(r, {}):
                a.append(np.asarray(v)); c.append(np.asarray(prof_src["dirs"][r][k])); w.append(W_BONE if (k == "up" and r.endswith(FLAT_FIRST)) else W_STAT)
        a, c, w = np.array(a), np.array(c), np.array(w)
        if len(a) < 2 or np.linalg.matrix_rank(a, tol=1e-3) < 2:
            raise ValueError(f"角色 {r} 的参考方向不够（{len(a)} 个），定不出换算")
        U, _, Vt = np.linalg.svd((c * w[:, None]).T @ a)
        C[r] = U @ np.diag([1.0, 1.0, np.linalg.det(U @ Vt)]) @ Vt
        resid[r] = float(np.degrees(np.arccos(np.clip(np.sum((a @ C[r].T) * c, axis=1), -1, 1))).max())
    return C, resid


def convert_clip(b_src, b_soma, sk, prof_src, prof_soma, frames=None):
    """→ SOMA 身体各关节的局部旋转 (T, J, 3, 3)、Hips 位置 (T, 3)（SOMA 文件的长度单位）、检查用的数字。"""
    i_s, i_m = roles_of(b_src, prof_src["roles"]), roles_of(b_soma, prof_soma["roles"])
    C, resid = calibrate(b_src, b_soma, prof_src, prof_soma)
    pos, rot = B.fk(b_src, frames)
    T = len(pos); names = sk["names"]; J = len(names)
    role_of = {b_soma["names"][j]: r for r, j in i_m.items() if r in C}
    G = np.zeros((T, J, 3, 3)); Lr = np.tile(np.eye(3), (T, J, 1, 1))
    for k, n in enumerate(names):                                           # sk 的关节按父在前的顺序
        p = sk["parent"][k]
        if n in role_of:
            G[:, k] = rot[:, i_s[role_of[n]]] @ C[role_of[n]]
            Lr[:, k] = G[:, k] if p < 0 else np.einsum("tji,tjk->tik", G[:, p], G[:, k])
        else:
            G[:, k] = np.eye(3) if p < 0 else G[:, p]
    s = leg_length(b_soma, i_m) / leg_length(b_src, i_s)
    mid_src = 0.5 * (pos[:, i_s["l_thigh"]] + pos[:, i_s["r_thigh"]])
    mid_rest = 0.5 * (rest_dir(b_soma, i_m["pelvis"], i_m["l_thigh"]) + rest_dir(b_soma, i_m["pelvis"], i_m["r_thigh"]))
    hips = s * mid_src - np.einsum("tij,j->ti", G[:, names.index(b_soma["names"][i_m["pelvis"]])], mid_rest)
    return Lr, hips, dict(scale=float(s), calib_resid_deg=resid)


def check_clip(b_src, b_out, prof_src, prof_soma, stride=5):
    """转换后的 SOMA 动作和源动作比：各段骨头方向差多少度，脚踝（相对两髋中点、按腿长比缩放后）差多少毫米（按 SOMA 文件单位是厘米算）。"""
    i_s, i_m = roles_of(b_src, prof_src["roles"]), roles_of(b_out, prof_soma["roles"])
    ps, _ = B.fk(b_src, slice(0, None, stride)); pm, _ = B.fk(b_out, slice(0, None, stride))
    s = leg_length(b_out, i_m) / leg_length(b_src, i_s); ang = {}
    for r, chs in CHILDREN.items():
        for ch in chs:
            if r not in LATERAL and r in i_s and ch in i_s and r in i_m and ch in i_m:      # 骨盆、胸到子关节的方向两套骨架本来就不同，不比
                d = np.sum(_unit(ps[:, i_s[ch]] - ps[:, i_s[r]]) * _unit(pm[:, i_m[ch]] - pm[:, i_m[r]]), axis=1)
                ang[f"{r}>{ch}"] = float(np.degrees(np.arccos(np.clip(d, -1, 1))).mean())
    mid = lambda p, i: 0.5 * (p[:, i["l_thigh"]] + p[:, i["r_thigh"]])
    e = [np.linalg.norm((pm[:, i_m[p + "foot"]] - mid(pm, i_m)) - s * (ps[:, i_s[p + "foot"]] - mid(ps, i_s)), axis=1) for p in ("l_", "r_")]
    ua = up_axis(ps, i_s); sgn = 1.0 if np.median(ps[:, i_s["head"], ua] - ps[:, i_s["pelvis"], ua]) > 0 else -1.0
    L = leg_length(b_src, i_s); dt = b_src["frame_time"] * stride; tilt = []
    floor = np.percentile(np.minimum(ps[:, i_s["l_toe"], ua], ps[:, i_s["r_toe"], ua]) * sgn, 2)
    _, rm = B.fk(b_out, slice(0, None, stride))
    for p in ("l_", "r_"):                                                   # 源动作里这只脚踩实的帧：脚踝几乎不动、脚尖贴近地面
        f = ps[:, i_s[p + "foot"]]; v = np.linalg.norm(np.diff(f, axis=0, prepend=f[:1]), axis=1) / dt
        pl = (v < 0.05 * L) & (ps[:, i_s[p + "toe"], ua] * sgn < floor + 0.08 * L)
        if pl.sum() > 5 and "up" in prof_soma["dirs"].get(p + "foot", {}):
            wu = rm[pl, i_m[p + "foot"]] @ np.asarray(prof_soma["dirs"][p + "foot"]["up"])
            tilt.append(float(np.degrees(np.arccos(np.clip(np.mean(wu[:, ua]) * sgn / np.linalg.norm(np.mean(wu, axis=0)), -1, 1)))))
    return dict(bone_dir_deg=ang, ankle_rms_mm=10.0 * float(np.sqrt(np.mean(np.square(e)))), ankle_max_mm=10.0 * float(np.max(e)), sole_tilt_deg=float(np.mean(tilt)) if tilt else None)


def read_frame_cuts(path):
    """100STYLE 的 Frame_Cuts.csv：每种风格一行，列名是 <动作类型>_START / <动作类型>_STOP。→ {"<风格>_<类型>": (起, 止)}。填 N/A 的不收。"""
    import csv
    out = {}
    with open(os.path.expanduser(path), newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            style = (row.get("STYLE_NAME") or next(iter(row.values()))).strip()
            for k, v in row.items():
                if k and k.upper().endswith("_START"):
                    typ = k[:-6]; stop = row.get(typ + "_STOP", "")
                    try:
                        out[f"{style}_{typ}"] = (int(float(v)), int(float(stop)))
                    except (TypeError, ValueError):
                        pass
    return out


def _convert_job(job):
    src, dst, soma_bvh, prof_src, prof_soma, max_seconds, cut = job
    from . import skeleton_inverse as SI
    try:
        b_src = B.load_bvh(src); b_soma = B.load_bvh(soma_bvh, max_frames=2); sk = SI.skeleton_of(b_soma, SI.header_text(soma_bvh))
        if cut is not None:                                                   # 只用清单里给的那一截（去掉开头的 T 姿势和多余动作）
            b_src = dict(b_src, motion=b_src["motion"][max(cut[0], 0):cut[1]]); b_src["n_frames"] = len(b_src["motion"])
        n = b_src["n_frames"]; per = n if not max_seconds else max(2, int(round(max_seconds / b_src["frame_time"])))
        outs, info = [], None
        for k, a in enumerate(range(0, n, per)):
            fr = slice(a, min(a + per, n))
            if fr.stop - fr.start < 10:
                continue
            Lr, hips, info = convert_clip(b_src, b_soma, sk, prof_src, prof_soma, fr)
            path = dst if per >= n else dst[:-4] + f"_p{k:02d}.bvh"
            SI.write_bvh(path, sk, Lr, hips, b_src["frame_time"]); outs.append(path)
        chk = check_clip(dict(b_src, motion=b_src["motion"][:min(n, per)]), B.load_bvh(outs[0]), prof_src, prof_soma) if outs else {}
        return dict(src=src, out=outs, frames=n, seconds=n * b_src["frame_time"], **(info or {}), **chk)
    except Exception as e:
        return dict(src=src, error=f"{type(e).__name__}: {e}")


def convert_dataset(src_root, out, name, soma_bvh, prof_src, prof_soma, workers=4, limit=None, max_seconds=None, printer=print, frame_cuts=None):
    files = sorted(glob.glob(os.path.join(os.path.expanduser(src_root), "**", "*.bvh"), recursive=True))[:limit]
    if not files:
        raise SystemExit(f"{src_root} 下面没有 .bvh")
    d = os.path.join(os.path.expanduser(out), name); os.makedirs(d, exist_ok=True)
    cuts = read_frame_cuts(frame_cuts) if frame_cuts else None
    if cuts is not None:
        miss = [os.path.basename(f) for f in files if os.path.basename(f)[:-4] not in cuts]
        printer(f"截取清单里有 {len(cuts)} 条；{len(files) - len(miss)} 个文件按清单截取，{len(miss)} 个不在清单里的不转" + (f"（例如 {miss[:3]}）" if miss else ""))
        files = [f for f in files if os.path.basename(f)[:-4] in cuts]
    jobs = [(f, os.path.join(d, os.path.basename(f)[:-4].replace("__", "_") + ".bvh"), os.path.expanduser(soma_bvh), prof_src, prof_soma, max_seconds,
             None if cuts is None else cuts[os.path.basename(f)[:-4]]) for f in files]
    it = map(_convert_job, jobs) if workers <= 1 else ProcessPoolExecutor(workers).map(_convert_job, jobs)
    rows = []
    with open(os.path.join(os.path.expanduser(out), f"{name}_summary.jsonl"), "w", encoding="utf-8") as log:
        for r in it:
            rows.append(r); log.write(json.dumps(r, ensure_ascii=False) + "\n")
    ok = [r for r in rows if "error" not in r]
    with open(os.path.join(os.path.expanduser(out), f"{name}_stems.txt"), "w", encoding="utf-8") as f:
        for r in ok:
            for p in r["out"]:
                f.write(f"{name}__{os.path.basename(p)[:-4]}\n")
    printer(f"转换 {len(ok)}/{len(rows)} 个文件，共 {sum(r['seconds'] for r in ok) / 3600:.2f} 小时；写到 {d}，清单 {name}_stems.txt")
    for r in rows:
        if "error" in r:
            printer(f"  出错 {os.path.basename(r['src'])}: {r['error']}")
    if ok:
        printer(f"  长度比（SOMA 腿长 / 源腿长）{np.median([r['scale'] for r in ok]):.4f}")
        worst = {}
        for r in ok:
            for k, v in r["calib_resid_deg"].items():
                worst[k] = max(worst.get(k, 0.0), v)
        printer("  定换算时各角色的参考方向对不上的最大角度（度；超过 10 说明两套数据统计出的解剖方向不一致，要查）：")
        printer("   " + "  ".join(f"{k} {v:.1f}" for k, v in sorted(worst.items(), key=lambda x: -x[1])[:10]))
        bd = {}
        for r in ok:
            for k, v in r.get("bone_dir_deg", {}).items():
                bd.setdefault(k, []).append(v)
        printer("  转换后骨头方向和源动作的平均夹角（度），最大的几段：" + "  ".join(f"{k} {np.mean(v):.2f}" for k, v in sorted(bd.items(), key=lambda x: -np.mean(x[1]))[:6]))
        tl = [r["sole_tilt_deg"] for r in ok if r.get("sole_tilt_deg") is not None]
        if tl:
            printer(f"  源动作脚踩实的时候，转换后的脚底相对水平歪了多少度（应接近 0）：中位数 {np.median(tl):.1f}，最大 {np.max(tl):.1f}")
        printer(f"  脚踝相对髋的位置和按比例缩放的源动作比：均方根 {np.median([r['ankle_rms_mm'] for r in ok]):.1f} mm，最大 {np.max([r['ankle_max_mm'] for r in ok]):.1f} mm")
    return rows


def main(argv=None, printer=print):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("inspect"); p.add_argument("file")
    p = sub.add_parser("profile"); p.add_argument("--bvh-root", required=True); p.add_argument("--preset", required=True, help="soma、lafan1、100style，或一个关节对应表的 json")
    p.add_argument("--out", required=True); p.add_argument("--clips", type=int, default=0, help="随机抽这么多个文件（0 = 全部）"); p.add_argument("--workers", type=int, default=8); p.add_argument("--seed", type=int, default=0)
    p = sub.add_parser("convert"); p.add_argument("--src-root", required=True); p.add_argument("--preset", default=None, help="不给就用 --src-profile 里记的"); p.add_argument("--src-profile", required=True)
    p.add_argument("--soma-profile", required=True); p.add_argument("--soma-bvh", required=True, help="任意一个 BONES-SEED 的 BVH（取骨架结构）"); p.add_argument("--out", required=True); p.add_argument("--name", required=True)
    p.add_argument("--workers", type=int, default=8); p.add_argument("--limit", type=int, default=None); p.add_argument("--max-seconds", type=float, default=None, help="长文件切成不超过这么长的几段")
    p.add_argument("--frame-cuts", default=None, help="100STYLE 的 Frame_Cuts.csv：每个文件只用清单里的起止帧")
    a = ap.parse_args(argv)
    if a.cmd == "inspect":
        b = B.load_bvh(a.file, max_frames=2); printer(f"{b['n_frames']} 帧，每帧 {b['frame_time']} 秒"); printer(B.describe(b) if isinstance(B.describe(b), str) else "\n".join(B.describe(b)))
    elif a.cmd == "profile":
        files = sorted(glob.glob(os.path.join(os.path.expanduser(a.bvh_root), "**", "*.bvh"), recursive=True))
        if a.clips and len(files) > a.clips:
            files = [files[i] for i in sorted(np.random.default_rng(a.seed).permutation(len(files))[:a.clips])]
        if not files:
            raise SystemExit(f"{a.bvh_root} 下面没有 .bvh")
        prof = make_profile(files, load_map(a.preset), a.workers, printer=printer)
        json.dump(prof, open(os.path.expanduser(a.out), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        printer(f"用了 {prof['clips']} 个文件；写到 {a.out}")
    else:
        ps, pm = json.load(open(os.path.expanduser(a.src_profile), encoding="utf-8")), json.load(open(os.path.expanduser(a.soma_profile), encoding="utf-8"))
        if a.preset:
            ps["roles"] = load_map(a.preset)
        convert_dataset(a.src_root, a.out, a.name, a.soma_bvh, ps, pm, a.workers, a.limit, a.max_seconds, printer, a.frame_cuts)


if __name__ == "__main__":
    main()
