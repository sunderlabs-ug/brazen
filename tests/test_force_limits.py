"""Force limits beyond forcerange (brazen/force_limits.py) on the Go2: the float64 golden applies
angle-dependent knee envelopes and a hip/thigh differential pair, and the float32 step kernels
(CPU build and Metal) match it with the limits binding. The limits are synthetic, chosen so
that every one of them binds."""
from dataclasses import replace

import numpy as np
import pytest

mj = pytest.importorskip('mujoco')
from brazen import dynamics as dyn  # noqa: E402
from brazen.collision.scene import Layout  # noqa: E402
from brazen.export import export  # noqa: E402
from brazen.force_limits import ForceLimits, envelope  # noqa: E402
from brazen.gpu_cpu import CpuStep  # noqa: E402
from brazen.step import step  # noqa: E402
import scene_data  # noqa: E402

KNEES = ('FL_calf', 'FR_calf', 'RL_calf', 'RR_calf')
KNEE_FORCE = np.array([8.0, 14.0, 20.0, 14.0, 8.0])   # max |force| over the knee range, Nm
PAIR = ('RR_hip', 'RR_thigh')
PAIR_LIMIT = 6.0


def test_envelope_and_pair_semantics():
    fl = ForceLimits(env_act=np.array([0]), env_q0=np.array([-1.0]), env_dq=np.array([0.5]),
                     env_force=(np.array([10.0, 20.0, 40.0]),), pair_act=np.array([1]), pair_partner=np.array([2]),
                     pair_limit=np.array([5.0]))
    assert envelope(fl, 0, -0.75) == pytest.approx(15.0)
    assert envelope(fl, 0, -9.0) == 10.0 and envelope(fl, 0, 9.0) == 40.0


def _go2():
    m = scene_data.model('go2')[0]
    kn = np.array([m.actuator(k).id for k in KNEES])
    lo, hi = m.jnt_range[m.actuator_trnid[kn[0], 0]]
    fl = ForceLimits(env_act=kn, env_q0=np.full(4, lo), env_dq=np.full(4, (hi - lo) / (len(KNEE_FORCE) - 1)),
                     env_force=(KNEE_FORCE,) * 4, pair_act=np.array([m.actuator(PAIR[0]).id]),
                     pair_partner=np.array([m.actuator(PAIR[1]).id]), pair_limit=np.array([PAIR_LIMIT]))
    return m, replace(export(m), force_limits=fl)


def _states(m, n, seed=0):
    """The Go2 and its ball in the air (no contacts) with servo targets far from the joints, so the limits bind."""
    rng = np.random.default_rng(seed)
    d = mj.MjData(m)
    out = []
    while len(out) < n:
        mj.mj_resetData(m, d)
        d.qpos[2] = 3.0
        d.qpos[3:7] = [1, 0, 0, 0]
        d.qpos[m.joint('ball').qposadr[0] + 2] = 6.0   # the scene's ball, in the air too
        for j in range(m.njnt):
            if m.jnt_type[j] == mj.mjtJoint.mjJNT_HINGE:
                d.qpos[m.jnt_qposadr[j]] = rng.uniform(*m.jnt_range[j])
        d.qvel[6:6 + m.nu] = rng.normal(0, 2.0, m.nu)
        lo, hi = m.jnt_range[m.actuator_trnid[:, 0]].T
        d.ctrl[:] = rng.uniform(lo, hi)
        mj.mj_forward(m, d)
        if d.ncon:   # random leg poses can collide with each other
            continue
        out.append((d.qpos.copy(), d.qvel.copy(), d.ctrl.copy(), d.mocap_pos.copy(), d.mocap_quat.copy()))
    return out


def test_golden_applies_limits():
    m, tm = _go2()
    fl = tm.force_limits
    kn, (a, b) = fl.env_act, (fl.pair_act[0], fl.pair_partner[0])
    hits = []
    for q, qd, ctrl, _, _ in _states(m, 200, seed=1):
        _, f0, _, _ = dyn.actuation(replace(tm, force_limits=None), q, qd, ctrl)
        _, f1, _, _ = dyn.actuation(tm, q, qd, ctrl)
        qk = [q[m.jnt_qposadr[m.actuator_trnid[u, 0]]] for u in kn]
        assert all(abs(f1[u]) <= envelope(fl, e, x) + 1e-9 for e, (u, x) in enumerate(zip(kn, qk)))
        assert abs(f1[a] - f1[b]) <= PAIR_LIMIT + 1e-9
        hits.append([f0[u] != f1[u] for u in kn] + [f0[a] != f1[a] or f0[b] != f1[b]])
    assert np.any(hits, axis=0).all()   # every envelope and the pair binds somewhere


def test_kernels_match_golden_with_limits(tmp_path):
    m, tm = _go2()
    lay = Layout(m)
    body = m.body('base').id
    cpu = CpuStep(tm, lay.pairs, lay.pp, m.geom_bodyid, int(tm.body_link[body]), m.opt.impratio, out_dir=tmp_path)
    states = _states(m, 32, seed=2)
    no_contacts = np.zeros((0, 14), np.float32)
    gold = []
    for q, qd, ctrl, mp, mq in states:
        st = cpu.state(q, qd, ctrl, mp, mq)
        sc, _ = cpu.kinematics(st)
        assert cpu.step(st, sc, no_contacts) == 0
        q1, qd1, _ = step(tm, q, qd, ctrl, mp, mq, [], m.opt.impratio)
        assert np.abs(st[tm.nq:tm.nq + tm.nv] - qd1).max() / max(1.0, np.abs(qd1).max()) < 1e-4
        gold.append(qd1)
    from brazen.gpu_sim import RigidSim
    sim = RigidSim(m, len(states), body, force_limits=tm.force_limits)
    sim.set_state(*[np.array([s[j] for s in states]) for j in range(5)])
    sim.step()
    errs = [np.abs(sim.qvel[i] - g).max() / max(1.0, np.abs(g).max()) for i, g in enumerate(gold)]
    assert max(errs) < 1e-4
