"""The exported link trees reproduce MuJoCo in float64 on the contact-task scenes: body, geom and
site poses, mass matrix, bias, gravity-compensation, passive and actuator forces, position
integration, equality residuals and Jacobians, and the unconstrained acceleration, at random
states (random joints within range, random free-body and mocap poses, random velocities and
controls). Scenes (scenes/): a peg-insertion board (Panda + Franka Hand slide fingers, tendon
actuator, joint equality, free peg, mocap board with hinged gears), a pick-and-place cell (Panda +
Robotiq 2F-85 linkage with CONNECT equalities and joint springs) and the Go2 quadruped."""
import mujoco as mj
import numpy as np
import pytest

pytest.importorskip('mujoco')
from brazen import dynamics as dyn, kinematics as kin  # noqa: E402
from brazen.export import export  # noqa: E402
from brazen.jacobian import equality_rows  # noqa: E402
import scene_data  # noqa: E402

TOL = 1e-12


def random_state(m, d, rng):
    mj.mj_resetData(m, d)
    for j in range(m.njnt):
        a, v = m.jnt_qposadr[j], m.jnt_dofadr[j]
        if m.jnt_type[j] == mj.mjtJoint.mjJNT_FREE:
            quat = rng.normal(size=4)
            d.qpos[a:a + 7] = np.r_[rng.uniform(-0.5, 0.5, 3), quat / np.linalg.norm(quat)]
            d.qvel[v:v + 6] = rng.uniform(-2, 2, 6)
        elif m.jnt_type[j] == mj.mjtJoint.mjJNT_BALL:   # up to 1.5 rad about a random axis
            axis = rng.normal(size=3)
            angle = rng.uniform(0, 1.5)
            d.qpos[a:a + 4] = np.r_[np.cos(angle / 2), np.sin(angle / 2) * axis / np.linalg.norm(axis)]
            d.qvel[v:v + 3] = rng.uniform(-2, 2, 3)
        else:
            lo, hi = m.jnt_range[j] if m.jnt_limited[j] else (-1.0, 1.0)
            d.qpos[a], d.qvel[v] = rng.uniform(lo, hi), rng.uniform(-2, 2)
    for i in range(m.nmocap):
        quat = rng.normal(size=4)
        d.mocap_pos[i], d.mocap_quat[i] = rng.uniform(-0.3, 0.3, 3), quat / np.linalg.norm(quat)
    d.ctrl[:] = rng.uniform(m.actuator_ctrlrange[:, 0], m.actuator_ctrlrange[:, 1])
    mj.mj_forward(m, d)


def _close(a, b, scale=1.0):
    np.testing.assert_allclose(a, b, rtol=0, atol=TOL * max(1.0, scale))


def check_scene(m, d, name, seed=0, states=3):
    tm = export(m, name)
    rng = np.random.default_rng(seed)
    full = np.zeros((m.nv, m.nv))
    for _ in range(states):
        random_state(m, d, rng)
        q, qd = d.qpos.copy(), d.qvel.copy()
        R, p, axis, anchor = kin.link_poses(tm, q, d.mocap_pos, d.mocap_quat)
        for frames, xpos, xmat in ((tm.bodies, d.xpos, d.xmat), (tm.geoms, d.geom_xpos, d.geom_xmat),
                                   (tm.sites, d.site_xpos, d.site_xmat)):
            rot, pos = kin.frame_poses(frames, R, p)
            _close(pos, xpos)
            _close(rot, xmat.reshape(-1, 3, 3))
        S = kin.subspaces(tm, R, p, axis, anchor)
        M = dyn.mass_matrix(tm, R, p, S)
        mj.mj_fullM(m, d, full)
        _close(M, full, np.abs(full).max())
        scale = np.abs(d.qfrc_bias).max()
        _close(dyn.bias(tm, R, p, S, qd), d.qfrc_bias, scale)
        _close(dyn.gravcomp(tm, R, p, S), d.qfrc_gravcomp, scale)
        passive = dyn.gravcomp(tm, R, p, S) + dyn.spring_damper(tm, q, qd)
        _close(passive, d.qfrc_passive, scale)
        qfrc, force, _, _ = dyn.actuation(tm, q, qd, d.ctrl)
        _close(force, d.actuator_force, np.abs(d.actuator_force).max(initial=0))
        _close(qfrc, d.qfrc_actuator, np.abs(d.qfrc_actuator).max(initial=0))
        smooth = qfrc + passive - dyn.bias(tm, R, p, S, qd)
        _close(smooth, d.qfrc_smooth, np.abs(d.qfrc_smooth).max())
        _close(np.linalg.solve(M, smooth), d.qacc_smooth, np.abs(d.qacc_smooth).max())
        q1 = q.copy()
        mj.mj_integratePos(m, q1, qd, m.opt.timestep)
        _close(kin.integrate_pos(tm, q, qd, m.opt.timestep), q1)
        rows = d.efc_type[:d.nefc] == mj.mjtConstraint.mjCNSTR_EQUALITY
        efc_J = d.efc_J.reshape(d.nefc, m.nv) if d.nefc else np.zeros((0, m.nv))
        ours = equality_rows(tm, q, R, p, S)
        if ours:
            _close(np.concatenate([r for r, _ in ours]), d.efc_pos[:d.nefc][rows])
            _close(np.concatenate([J for _, J in ours]), efc_J[rows])
    return tm


def test_insertion_scene():
    m, d, _ = scene_data.model('nist_round_8')
    tm = check_scene(m, d, 'nist_round_8')
    assert tm.nmocap == 1 and len(tm.equalities.type) == 1 and len(tm.tendons.adr) == 1


def test_pickplace_cell():
    m, d, _ = scene_data.model('pickplace_panda')
    tm = check_scene(m, d, 'pickplace_panda')
    assert (tm.equalities.type == 0).sum() == 2


def test_quadruped():
    m, d, _ = scene_data.model('go2')
    check_scene(m, d, 'go2')


def test_unsupported_features_raise():
    m = mj.MjModel.from_xml_string('<mujoco><option integrator="implicitfast"/><worldbody><body><joint name="b" type="ball"/>'
                                   '<geom size="0.1"/></body></worldbody><actuator><motor joint="b"/></actuator></mujoco>')
    with pytest.raises(ValueError, match='actuated free or ball joint'):
        export(m)
