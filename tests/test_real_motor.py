"""T12：按真机测出来的电机（real_motor.py）和“真机版”考试"""
import os
import re
import sys
import types

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [ROOT, os.path.join(ROOT, "integration", "partymimic")]
mujoco = pytest.importorskip("mujoco"); torch = pytest.importorskip("torch")
import motor_model as MM  # noqa: E402
import real_motor as RM  # noqa: E402

m = mujoco.MjModel.from_xml_path(os.path.join(ROOT, "assets", "g1_train_collision.xml")); NAMES = [m.joint(j).name for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]


def module():
    s = MM.NEW
    for a, b in RM.SIM:
        assert s.count(a) == 1; s = s.replace(a, b)
    x = types.ModuleType("motorsim"); exec(compile(s + RM.NEW, "motorsim.py", "exec"), x.__dict__); return x


def args(**k):
    return types.SimpleNamespace(**{**dict(real_weak="0.7,1", real_other="0.85,1", real_kd=1, real_dry=1.0, dr_kp="0.92,1.08", dr_kd="0.75,1.25", motor_dry=""), **k})


rng = lambda s: tuple(float(x) for x in s.split(","))  # noqa: E731


def test_every_joint_is_listed_once_and_left_equals_right():
    assert len(NAMES) == 29
    for t in (RM.KD_REAL, RM.DRY_REAL, RM.DRY_MAX):
        v = dict(zip(NAMES, RM.per_joint(t, NAMES)))
        assert all(v[n] == v[n.replace("left_", "right_")] for n in NAMES)
    assert all(a <= b for a, b in zip(RM.per_joint(RM.DRY_REAL, NAMES), RM.per_joint(RM.DRY_MAX, NAMES))) and sum(bool(re.fullmatch(RM.LEG, n)) for n in NAMES) == 8


def test_off_keeps_the_old_numbers():
    M = module(); M.real_from(args(real_weak="", real_other="", real_kd=0, real_dry=0.0), rng, NAMES); old = ([1.0] * 29, [0.2] * 29); assert not M.REAL and M.gain_norm("kp", NAMES, old) is old


def test_hips_and_knees_get_weaker_together():
    M = module(); M.real_from(args(), rng, NAMES); N = 2000; act = types.SimpleNamespace(global_ctrl_ids=torch.arange(29), target_ids=torch.arange(29)); one = torch.ones(N, 29, 3)
    sim = types.SimpleNamespace(model=types.SimpleNamespace(actuator_gainprm=one.clone(), actuator_biasprm=-one.clone(), actuator_forcerange=torch.ones(N, 29, 2))); env = types.SimpleNamespace(num_envs=N, device="cpu", robot=types.SimpleNamespace(joint_names=NAMES, actuators=[act]))
    M.weaken(sim, env, torch.arange(N)); kp, kd, f = sim.model.actuator_gainprm[..., 0], -sim.model.actuator_biasprm[..., 2], sim.model.actuator_forcerange[..., 1]; leg = [i for i, n in enumerate(NAMES) if re.fullmatch(RM.LEG, n)]
    assert float((kp[:, leg].max(1).values - kp[:, leg].min(1).values).max()) < 1e-6 and .7 <= float(kp[:, leg].min()) < .71 and .99 < float(kp[:, leg].max()) <= 1 and torch.allclose(kp, f) and torch.allclose(kp, -sim.model.actuator_biasprm[..., 1])
    assert np.allclose((kd / kp).mean(0).numpy(), RM.per_joint(RM.KD_REAL, NAMES), atol=1e-5)
    c, h = M.gain_norm("kd", NAMES, None); x = (kd - torch.tensor(c)) / torch.tensor(h); assert float(x.abs().max()) <= 1
    with pytest.raises(AssertionError):
        M.weaken(sim, env, torch.arange(10))


def test_friction_flags_do_not_mix():
    with pytest.raises(AssertionError):
        module().real_from(args(motor_dry="0,0.02"), rng, NAMES)


def test_patch_is_refused_without_the_earlier_ones(tmp_path):
    with pytest.raises(SystemExit):
        RM.apply(str(tmp_path))
