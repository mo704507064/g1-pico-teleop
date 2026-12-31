"""由 MuJoCo 模型构造的批量正运动学（torch），用于“连杆位置”损失。只支持：一个浮动基座 + 每个连杆至多一个转动关节。"""
import xml.etree.ElementTree as ET

import numpy as np
import torch
import torch.nn as nn


def load_kinematic_model(mjcf_path):
    """读取 MJCF。网格文件缺失时去掉所有网格和几何体再读（只保留运动学）。"""
    import mujoco
    try:
        return mujoco.MjModel.from_xml_path(str(mjcf_path))
    except Exception:
        root = ET.parse(str(mjcf_path)).getroot()
        for parent in list(root.iter()):
            for child in list(parent):
                if child.tag in ("geom", "mesh", "site", "light", "camera") or (child.tag == "asset"):
                    parent.remove(child)
        for tag in ("actuator", "sensor", "contact", "keyframe", "tendon", "equality"):
            for el in root.findall(tag):
                root.remove(el)
        for body in root.iter("body"):                         # 没有几何体时给一个质量，否则 MuJoCo 报错
            if body.find("inertial") is None:
                ET.SubElement(body, "inertial", pos="0 0 0", mass="0.1", diaginertia="0.001 0.001 0.001")
        return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


def rot6d_to_mat(r6):
    a, b = r6[..., :3], r6[..., 3:6]
    x = torch.nn.functional.normalize(a, dim=-1)
    y = torch.nn.functional.normalize(b - (x * b).sum(-1, keepdim=True) * x, dim=-1)
    return torch.stack([x, y, torch.cross(x, y, dim=-1)], -1)


def axis_angle_mat(axis, ang):
    """axis (3,)，ang (B,) → (B, 3, 3)（Rodrigues）。"""
    x, y, z = axis
    K = ang.new_tensor([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    s, c = torch.sin(ang)[:, None, None], torch.cos(ang)[:, None, None]
    return torch.eye(3, device=ang.device, dtype=ang.dtype) + s * K + (1 - c) * (K @ K)


class TorchFK(nn.Module):
    def __init__(self, mj_model):
        super().__init__()
        import mujoco
        m = mj_model
        assert m.jnt_type[0] == mujoco.mjtJoint.mjJNT_FREE, "第一个关节必须是浮动基座"
        self.root = int(m.jnt_bodyid[0])
        self.nb = m.nbody
        self.parent = [int(p) for p in m.body_parentid]
        self.joint_of_body = {}
        for j in range(1, m.njnt):
            assert m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE, "只支持转动关节"
            assert np.allclose(m.jnt_pos[j], 0), "关节位置偏移必须为 0"
            b = int(m.jnt_bodyid[j])
            assert b not in self.joint_of_body, "每个连杆至多一个关节"
            self.joint_of_body[b] = (int(m.jnt_qposadr[j]) - 7, [float(a) for a in m.jnt_axis[j]])
        self.nj = m.njnt - 1
        quat = torch.tensor(np.asarray(m.body_quat), dtype=torch.float32)
        w, x, y, z = quat.unbind(-1)
        R = torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                         2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                         2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1).view(-1, 3, 3)
        self.register_buffer("body_R", R)
        self.register_buffer("body_p", torch.tensor(np.asarray(m.body_pos), dtype=torch.float32))
        self.body_names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) for b in range(m.nbody)]
        self.joint_range = np.asarray(m.jnt_range[1:], np.float32)
        self.joint_names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(1, m.njnt)]

    def _prepare(self):
        """把运动学树按深度分层，后面每一层的连杆一起算（原来是逐个连杆算，一次正运动学有两千多个小算子，在 GPU 上很慢）。"""
        nb = self.nb
        assert sum(1 for b in range(1, nb) if self.parent[b] == 0) == 1 and self.parent[self.root] == 0, "只支持一个根连杆"
        depth = [0] * nb
        for b in range(1, nb):
            depth[b] = 0 if b == self.root else depth[self.parent[b]] + 1          # MuJoCo 里父连杆的编号总比子连杆小
        axis = torch.zeros(nb, 3); adr = torch.zeros(nb, dtype=torch.long); has = torch.zeros(nb)
        for b, (a_, ax) in self.joint_of_body.items():
            axis[b] = torch.tensor(ax); adr[b] = a_; has[b] = 1.0
        K = torch.zeros(nb, 3, 3)                                                   # 各关节轴的反对称矩阵（没有关节的连杆是 0，转出来是单位阵）
        K[:, 0, 1], K[:, 0, 2], K[:, 1, 0], K[:, 1, 2], K[:, 2, 0], K[:, 2, 1] = -axis[:, 2], axis[:, 1], axis[:, 2], -axis[:, 0], -axis[:, 1], axis[:, 0]
        self.register_buffer("_K", K, persistent=False); self.register_buffer("_K2", K @ K, persistent=False)
        self.register_buffer("_adr", adr, persistent=False); self.register_buffer("_has", has, persistent=False)
        self._levels, order, pos_in_level = [], [self.root], {self.root: 0}
        for d in range(1, max(depth) + 1):
            idx = [b for b in range(1, nb) if depth[b] == d and b != self.root]
            self._levels.append((torch.tensor(idx), torch.tensor([pos_in_level[self.parent[b]] for b in idx])))
            pos_in_level = {b: i for i, b in enumerate(idx)}
            order += idx
        for i, (idx, par) in enumerate(self._levels):
            self.register_buffer(f"_idx{i}", idx, persistent=False); self.register_buffer(f"_par{i}", par, persistent=False)
        inv = [0] * (nb - 1)
        for k, b in enumerate(order):
            inv[b - 1] = k
        self.register_buffer("_inv", torch.tensor(inv), persistent=False)

    def forward(self, root_pos, root_R, q, return_rot=False):
        """root_pos (B, 3)，root_R (B, 3, 3)，q (B, nj) → 各连杆位置 (B, nb−1, 3)（不含 world）。
        return_rot=True 时同时返回各连杆的旋转矩阵 (B, nb−1, 3, 3)。连杆顺序是 body_names[1:]。"""
        if not hasattr(self, "_inv"):
            self._prepare()
            self.to(self.body_p.device)
        ang = q[:, self._adr] * self._has                                           # (B, nb)：各连杆关节的转角（没有关节的是 0）
        s, c = torch.sin(ang)[..., None, None], torch.cos(ang)[..., None, None]
        Rl = self.body_R @ (torch.eye(3, device=q.device, dtype=q.dtype) + s * self._K + (1 - c) * self._K2)      # (B, nb, 3, 3)：各连杆相对父连杆的朝向
        Ps, Rs = [root_pos[:, None]], [root_R[:, None]]
        for i in range(len(self._levels)):
            idx, par = getattr(self, f"_idx{i}"), getattr(self, f"_par{i}")
            Rp = Rs[-1][:, par]                                                     # 这一层各连杆的父连杆（都在上一层）
            Ps.append(Ps[-1][:, par] + (Rp @ self.body_p[idx][None, :, :, None]).squeeze(-1))
            Rs.append(Rp @ Rl[:, idx])
        P = torch.cat(Ps, 1)[:, self._inv]
        if return_rot:
            return P, torch.cat(Rs, 1)[:, self._inv]
        return P

    def forward_slow(self, root_pos, root_R, q, return_rot=False):
        """逐个连杆算的旧写法，只留作对照（结果和 forward 相同）。root_pos (B, 3)，root_R (B, 3, 3)，q (B, nj) → 各连杆位置 (B, nb−1, 3)（不含 world）。
        return_rot=True 时同时返回各连杆的旋转矩阵 (B, nb−1, 3, 3)。连杆顺序是 body_names[1:]。"""
        P, Rw = [None] * self.nb, [None] * self.nb
        for b in range(1, self.nb):
            if b == self.root:
                P[b], Rw[b] = root_pos, root_R
                continue
            par = self.parent[b]
            Rl = self.body_R[b].expand(q.shape[0], 3, 3)
            if b in self.joint_of_body:
                adr, axis = self.joint_of_body[b]
                Rl = Rl @ axis_angle_mat(axis, q[:, adr])
            P[b] = P[par] + (Rw[par] @ self.body_p[b][None, :, None]).squeeze(-1)
            Rw[b] = Rw[par] @ Rl
        if return_rot:
            return torch.stack(P[1:], 1), torch.stack(Rw[1:], 1)
        return torch.stack(P[1:], 1)
