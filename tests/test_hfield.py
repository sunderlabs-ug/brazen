"""Heightfield collision and the wheeled-quadruped step features (pyramidal cones, Euler, per-env
drives, wheel friction, payload): float64 goldens against MuJoCo C, the float32 Metal step against
mj_step. Scene: a Go2-W on a heightfield course (tests/data/go2w_course) with states recorded by
MuJoCo under random drive commands, and per-state drive gains, wheel friction and payload."""
import mujoco as mj
import numpy as np
import pytest

from brazen import kinematics as kin
from brazen.collision.hfield import HField, hfield_c
from brazen.constraints import build_rows
from brazen.export import export
from brazen.jacobian import connect_jdot
from brazen.mjpair import mujoco_contacts
from brazen.step import step
import scene_data


@pytest.fixture(scope='module')
def dog():
    m = scene_data.data_model('go2w_course')
    z = np.load(scene_data.DATA / 'go2w_course' / 'states.npz')
    m.opt.timestep = float(z['timestep'])
    ids = dict(terrain=m.geom(str(z['terrain'])).id, wheel_geoms=np.array([m.geom(str(g)).id for g in z['wheel_geoms']]))
    states = list(zip(z['qpos'], z['qvel'], z['ctrl'], z['warm']))
    return z, m, ids, states


def test_hfield_c_golden_matches_mj_collision(dog):
    _, m, ids, states = dog
    d = mj.MjData(m)
    pairs = 0
    for q, *_ in states:
        d.qpos[:] = q
        mj.mj_kinematics(m, d)
        mj.mj_collision(m, d)
        hf = HField.of(m, d, ids['terrain'])
        for g in np.flatnonzero(m.geom_conaffinity):
            ref = [(c.dist, c.pos.copy(), c.frame[:3].copy()) for c in d.contact[:d.ncon] if c.geom[1] == g]
            got = hfield_c(hf, int(m.geom_type[g]), d.geom_xpos[g], d.geom_xmat[g], m.geom_size[g], float(m.geom_rbound[g]))
            assert len(got) == len(ref)
            for (d0, p0, n0), (d1, p1, n1) in zip(ref, got):   # same prism order as C
                assert abs(d0 - d1) < 1e-12 and np.abs(p0 - p1).max() < 1e-10 and np.abs(n0 - n1).max() < 1e-8
            pairs += bool(ref)
    assert pairs > 20


def test_step_golden_pyramidal_euler_matches_mj_step(dog):
    _, m, _, states = dog
    tm = export(m, 'go2w')
    assert tm.pyramidal and tm.euler
    d = mj.MjData(m)
    for q, qd, ctrl, warm in states:
        d.qpos[:], d.qvel[:], d.ctrl[:], d.qacc_warmstart[:] = q, qd, ctrl, warm
        mj.mj_forward(m, d)
        con = mujoco_contacts(m, d)
        R, p, ax, an = kin.link_poses(tm, q, d.mocap_pos, d.mocap_quat)
        S = kin.subspaces(tm, R, p, ax, an)
        J, aref, D, *_ = build_rows(tm, q, qd, R, p, S, con, m.opt.impratio, connect_jdot(tm, R, p, S, qd)).arrays(m.nv)
        n = d.nefc
        assert len(D) == n
        if n:
            assert np.abs(J - d.efc_J[:n * m.nv].reshape(n, m.nv)).max() < 1e-12
            assert (np.abs(D - d.efc_D[:n]) / d.efc_D[:n]).max() < 1e-9
        q1, qd1, _ = step(tm, q, qd, ctrl, d.mocap_pos.copy(), d.mocap_quat.copy(), con, m.opt.impratio)
        mj.mj_step(m, d)
        assert np.abs(qd1 - d.qvel).max() / max(1.0, np.abs(d.qvel).max()) < 1e-8


def test_metal_step_c_mode_matches_mj_step(dog):
    from brazen.gpu_sim import RigidSim
    from brazen.hfield_gpu import HFieldGrid
    z, m, ids, states = dog
    n = len(states)
    gain, bias, mu, payload = z['gain'], z['bias'], z['wheel_friction'], z['payload']
    d, ref = mj.MjData(m), []
    g0, b0, f0, mass0 = m.actuator_gainprm.copy(), m.actuator_biasprm.copy(), m.geom_friction.copy(), m.body_mass[1]
    for e, (q, qd, ctrl, warm) in enumerate(states):
        m.actuator_gainprm[:, 0], m.actuator_biasprm[:, :3] = gain[e], bias[e]
        m.geom_friction[ids['wheel_geoms'], 0], m.body_mass[1] = mu[e], mass0 + payload[e]
        d.qpos[:], d.qvel[:], d.ctrl[:], d.qacc_warmstart[:] = q, qd, ctrl, warm
        mj.mj_step(m, d)
        ref.append(d.qvel.copy())
    m.actuator_gainprm[:], m.actuator_biasprm[:], m.geom_friction[:], m.body_mass[1] = g0, b0, f0, mass0
    grid = HFieldGrid.of_model(m, 'c')
    sim = RigidSim(m, n, 1, max_con=160, max_rows=704, hfield=grid, pair_friction=True, payload_body=1)
    q = np.array([s[0] for s in states])
    origin = z['tile_origin']
    tiles = np.array([np.argmin(np.hypot(origin[:, 0] + 4.5 - x, origin[:, 1] - y)) for x, y in q[:, :2]])
    off = origin[tiles]
    q[:, :2] -= off
    pf = np.tile(sim.pp.friction[:, 0], (n, 1))
    pf[:, np.isin(sim.pairs[:, 1], ids['wheel_geoms'])] = mu[:, None]
    sim.set_state(q, np.array([s[1] for s in states]), np.array([s[2] for s in states]), gain=gain, bias=bias,
                  warm=np.array([s[3] for s in states]), hf=grid.placement(off, m.geom_pos[ids['terrain']]),
                  pair_friction=pf, payload=payload)
    sim.run(1)
    ok = sim.status[:n] == 0   # flailing drops can exceed 160 contacts in C mode (one per penetrating prism)
    assert set(sim.status[:n][~ok]) <= {5}
    err = np.abs(sim.qvel - np.array(ref)).max(1) / np.maximum(1.0, np.abs(np.array(ref)).max(1))
    assert ok.mean() > .7 and np.median(err[ok]) < 1e-5
