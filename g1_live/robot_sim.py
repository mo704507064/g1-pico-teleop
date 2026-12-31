"""仿真的 G1：和训练同一个碰撞模型、同一组电机惯量，接口和真机一样（读状态、写目标角 + kp + kd）。可以加电机延时、传感器延时和噪声；like() 把电机换成真机参数表里量出来的样子。"""
import os
from collections import deque

import numpy as np

from .control_core import State

DT = 0.005


class SimRobot:
    def __init__(self, xml, policy, motor_ms=0.0, sensor_ms=0.0, noise=0.0, friction=None, seed=0):
        import mujoco
        self.mj = mujoco; c = policy; spec = mujoco.MjSpec.from_file(os.path.abspath(xml)); J = c["joints"]
        for j, arm in zip(J, c["armature"]):
            spec.joint(j).armature = arm
        for j, f in zip(J, c["effort"]):
            a = spec.add_actuator(name=j, target=j); a.trntype = mujoco.mjtTrn.mjTRN_JOINT; a.gaintype = mujoco.mjtGain.mjGAIN_FIXED; a.biastype = mujoco.mjtBias.mjBIAS_AFFINE; a.forcelimited = True; a.forcerange = [-f, f]; a.gainprm[0] = 0.0
        spec.worldbody.add_geom(name="floor_live", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05], friction=[friction or 0.8, 0.005, 0.0001]); spec.option.timestep = DT; spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        self.m = spec.compile(); self.d = mujoco.MjData(self.m); self.qa = np.array([self.m.joint(j).qposadr[0] for j in J]); self.va = np.array([self.m.joint(j).dofadr[0] for j in J]); self.rng = np.random.default_rng(seed); self.noise = noise
        self.lag, self.see = int(round(motor_ms / 1000 / DT)), int(round(sensor_ms / 1000 / DT)); self.cmd = deque(); self.t = 0.0; self.steps = 0; self.log = deque(maxlen=64); self.hang = None; self.push = None; self.weight = float(self.m.body_subtreemass[1]); self.sk = self.sd = 1.0; self.names = list(J); self.apply(np.array(c["default"]), np.zeros(29), np.array(c["kd"])); self._see()

    def like(self, path, s=1.0):
        """电机按真机参数表（robot/g1.json）来：s = 1 是量出来的样子，更大 = 比量出来的还差。延时仍由 motor_ms 给"""
        from pico2g1.robot_file import at, load
        m = load(path, self.names); e, self.sk, self.sd, dry = at(m, s); self.m.dof_frictionloss[self.va] = dry; self.m.actuator_forcerange[:] *= e[:, None]; return m

    def reset(self, q, root=(0, 0, 0.8, 1, 0, 0, 0)):
        self.d.qpos[:] = 0; self.d.qvel[:] = 0; self.d.qpos[:7] = root; self.d.qpos[self.qa] = q; self.mj.mj_forward(self.m, self.d); self.log.clear(); self._see()

    def apply(self, q, kp, kd):
        self.m.actuator_gainprm[:, 0] = kp * self.sk; self.m.actuator_biasprm[:, 1] = -kp * self.sk; self.m.actuator_biasprm[:, 2] = -kd * self.sd; self.d.ctrl[:] = q

    def write(self, c):
        self.cmd.append((self.steps + self.lag, c.q.copy(), c.kp.copy(), c.kd.copy()))

    def _see(self):
        d = self.d; n = self.noise; r = lambda k, s: s * n * (2 * self.rng.random(k) - 1); self.log.append(State(self.t, d.qpos[self.qa] + r(29, .01), d.qvel[self.va] + r(29, .5), d.qpos[3:7].copy(), d.qvel[3:6] + r(3, .2), d.actuator_force.copy()))

    def read(self):
        s = self.log[max(len(self.log) - 1 - self.see, 0)]; return s

    def advance(self, seconds=0.02):
        for _ in range(int(round(seconds / DT))):
            while self.cmd and self.cmd[0][0] <= self.steps:
                self.apply(*self.cmd.popleft()[1:])
            if self.hang is not None:                                             # 吊架：骨盆被弹簧拉着
                p, v = self.d.qpos[:3], self.d.qvel[:3]; self.d.xfrc_applied[1, :3] = 3000 * (self.hang - p) - 300 * v + [0, 0, 9.81 * self.weight]; w = self.d.qvel[3:6]; R = self.d.xmat[1].reshape(3, 3); self.d.xfrc_applied[1, 3:] = 300 * np.cross(R[:, 2], [0, 0, 1.0]) - 30 * R @ w
            else:
                self.d.xfrc_applied[1] = 0
            self.mj.mj_step(self.m, self.d); self.steps += 1; self.t = self.steps * DT; self._see()

    def kick(self, v):
        self.d.qvel[:2] += v
