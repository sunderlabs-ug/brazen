"""Float64 golden of one MuJoCo implicitfast step with contacts (constraints.py, newton.py,
noslip.py, gyro.py, step.py) against MuJoCo C on recorded peg-insertion and pick-and-place states,
with MuJoCo's own contact list as input: constraint rows, the constrained acceleration, and
the full step (noslip on, as the pick-and-place cell runs it)."""
import mujoco as mj
import numpy as np
import pytest

pytest.importorskip('mujoco')
from brazen import kinematics as kin  # noqa: E402
from brazen.constraints import build_rows  # noqa: E402
from brazen.export import export  # noqa: E402
from brazen.jacobian import connect_jdot  # noqa: E402
from brazen.mjpair import mujoco_contacts  # noqa: E402
from brazen.newton import solve  # noqa: E402
from brazen.step import step  # noqa: E402
import scene_data  # noqa: E402

FILES = ['nist_round_8', 'pickplace_panda']


def _load(name):
    z, m, d, _ = scene_data.episode(name)
    return z, m, d


def _set(m, d, z, i, qvel_seed=None):
    d.qpos[:] = z['qpos'][i]
    d.qvel[:] = 0.0 if qvel_seed is None else 0.01 * np.random.default_rng(qvel_seed).normal(size=m.nv)
    if 'mocap_pos' in z:
        d.mocap_pos[:], d.mocap_quat[:] = z['mocap_pos'][i], z['mocap_quat'][i]


@pytest.mark.parametrize('name', FILES)
def test_rows_and_constrained_acceleration(name):
    z, m, d = _load(name)
    tm = export(m, name)
    m.opt.noslip_iterations = 0
    # MuJoCo 4 scales Newton's stopping test by 1 / trace(M) instead of 1 / meaninertia; at the
    # default 1e-8 it stops 4e-6 (relative) short of the converged qacc the golden returns.
    m.opt.tolerance = 1e-15
    checked = 0
    for i in range(0, len(z['qpos']), max(1, len(z['qpos']) // 12)):
        _set(m, d, z, i, qvel_seed=i)
        mj.mj_forward(m, d)
        n = d.nefc
        if n == 0:
            continue
        q, qd = d.qpos.copy(), d.qvel.copy()
        R, p, ax, an = kin.link_poses(tm, q, d.mocap_pos, d.mocap_quat)
        S = kin.subspaces(tm, R, p, ax, an)
        rows = build_rows(tm, q, qd, R, p, S, mujoco_contacts(m, d), m.opt.impratio, connect_jdot(tm, R, p, S, qd))
        J, aref, D, kind, fl = rows.arrays(m.nv)
        assert len(D) == n
        assert np.abs(J - d.efc_J[:n * m.nv].reshape(n, m.nv)).max() < 1e-12
        assert (np.abs(aref - d.efc_aref[:n]) / (1 + np.abs(d.efc_aref[:n]))).max() < 1e-9
        assert (np.abs(D - d.efc_D[:n]) / d.efc_D[:n]).max() < 1e-9
        M = np.zeros((m.nv, m.nv))
        mj.mj_fullM(m, d, M)
        a, *_ = solve(M, d.qacc_smooth.copy(), J, aref, D, kind, fl, rows.contacts)
        assert np.abs(a - d.qacc).max() / max(1.0, np.abs(d.qacc).max()) < 1e-8
        checked += 1
    assert checked >= 5


@pytest.mark.parametrize('name', FILES)
def test_step_matches_mj_step(name):
    z, m, d = _load(name)
    tm = export(m, name)
    # MuJoCo stops Newton at opt.tolerance scaled by 1 / trace(M); the golden solves to
    # convergence, so MuJoCo runs to its iteration cap (1e-15 still left 2.6e-10 in qpos on an
    # insertion state, 1e-30 leaves 7e-15).
    m.opt.tolerance = 1e-30
    worst = 0.0
    for i in range(0, len(z['qpos']), max(1, len(z['qpos']) // 6)):
        _set(m, d, z, i)
        mj.mj_step(m, d)   # realistic velocities
        for _ in range(3):
            mj.mj_forward(m, d)
            q1, qd1, _ = step(tm, d.qpos.copy(), d.qvel.copy(), d.ctrl.copy(), d.mocap_pos.copy(), d.mocap_quat.copy(),
                              mujoco_contacts(m, d), m.opt.impratio)
            mj.mj_step(m, d)
            worst = max(worst, np.abs(qd1 - d.qvel).max() / max(1.0, np.abs(d.qvel).max()))
            assert np.abs(q1 - d.qpos).max() < 1e-10
    assert worst < 1e-8


@pytest.mark.parametrize('ipos', ['0 0 0', '0.01 -0.005 0.003'])
def test_spinning_free_body_gyroscopic(ipos):
    """MuJoCo 4's implicitfast re-solves a standalone free body's 6x6 block with the gyroscopic
    derivative of its bias force; at 700 rad/s that differs from forward + Euler by 2.5e4 rad/s^2."""
    xml = f'''<mujoco><option integrator="implicitfast"/><worldbody><body pos="0 0 1"><freejoint/>
      <geom type="box" size="0.04 0.03 0.02"/>
      <inertial pos="{ipos}" mass="0.2" diaginertia="1e-4 2e-4 3e-4" quat="0.9 0.1 0.3 0.2"/></body></worldbody></mujoco>'''
    m = mj.MjModel.from_xml_string(xml)
    d, tm = mj.MjData(m), export(m)
    for w in (1.0, 100.0, 700.0):
        mj.mj_resetData(m, d)
        d.qvel[:] = [0.1, -0.2, 0.3, 0.3 * w, -0.2 * w, w]
        mj.mj_forward(m, d)
        q1, qd1, _ = step(tm, d.qpos.copy(), d.qvel.copy(), d.ctrl.copy(), d.mocap_pos, d.mocap_quat, [], m.opt.impratio)
        mj.mj_step(m, d)
        assert np.abs(qd1 - d.qvel).max() < 1e-12 * max(1.0, w) and np.abs(q1 - d.qpos).max() < 1e-13
