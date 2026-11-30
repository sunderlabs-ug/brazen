"""Applied wrenches (MuJoCo's xfrc_applied) in the float32 step's CPU build against mj_step, on
a peg-in-hole rig (tests/data/rigs): a free hand holding a peg, driven by an impedance wrench."""
import tempfile

import mujoco as mj
import numpy as np
import pytest

pytest.importorskip('mujoco')
from brazen.collision.scene import Layout  # noqa: E402
from brazen.cpu_sim import CpuSim, shadow  # noqa: E402
import scene_data  # noqa: E402

HAND_MASS_KG = 0.75


def _rotvec(R):
    angle = np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))
    if angle < 1e-9:
        return np.zeros(3)
    axis = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * np.sin(angle))
    return angle * axis


def impedance_wrench(m, d, body, target_pos, target_R, kp=1500.0, kr=30.0, fmax=15.0):
    """Force and torque about the body COM for a spring-damper at the body origin (tip)."""
    tip, R = d.xpos[body], d.xmat[body].reshape(3, 3)
    vel = np.zeros(6)
    mj.mj_objectVelocity(m, d, mj.mjtObj.mjOBJ_BODY, body, vel, 0)  # [ang, lin] world frame at origin
    kd, dr = 2 * np.sqrt(kp * HAND_MASS_KG), 2 * np.sqrt(kr * 2.5e-3)
    force = kp * (target_pos - tip) - kd * vel[3:]
    norm = np.linalg.norm(force)
    if norm > fmax:
        force *= fmax / norm
    torque = kr * _rotvec(target_R @ R.T) - dr * vel[:3]
    torque += np.cross(tip - d.xipos[body], force)  # force acts at the tip, applied at the COM
    return force, torque


def tilt(angle_deg, axis=(1.0, 0.0, 0.0)):
    R, q = np.zeros(9), np.zeros(4)
    mj.mju_axisAngle2Quat(q, np.asarray(axis, float), np.deg2rad(angle_deg))
    mj.mju_quat2Mat(R, q)
    return R.reshape(3, 3)


@pytest.mark.parametrize('shape', ['round', 'rect'])
def test_rig_wrench_matches_mujoco_in_free_flight(shape):
    m = scene_data.data_model('rigs', f'rig_{shape}8')
    assert not len(Layout(m).pairs[Layout(m).kind < 0])   # every pair of the rig is on our physics
    body = m.body('hand').id
    runs = []
    for ours in (False, True):
        d = mj.MjData(m)
        d.qpos[:3] = [0.002, -0.001, 0.03]   # 30 mm above the hole: no contact
        mj.mju_mat2Quat(d.qpos[3:7], tilt(3.0).ravel())
        mj.mj_forward(m, d)
        ctx = shadow(CpuSim(m, body, tempfile.mkdtemp())) if ours else None
        if ctx:
            ctx.__enter__()
        try:
            for k in range(200):
                f, t = impedance_wrench(m, d, body, np.array([0.0, 0.0, 0.02]), np.eye(3))
                d.xfrc_applied[body, :3], d.xfrc_applied[body, 3:] = f, t
                mj.mj_step(m, d)
        finally:
            if ctx:
                ctx.__exit__(None, None, None)
        runs.append((d.qpos.copy(), d.qvel.copy()))
    (q0, v0), (q1, v1) = runs
    assert np.abs(q1[:3] - q0[:3]).max() < 2e-6              # metres after 0.2 s of driven motion
    assert np.abs(v1 - v0).max() < 1e-3 * max(1.0, np.abs(v0).max())


def test_centred_peg_on_floor_has_contacts():
    """A peg exactly centred and aligned on a hole's floor (the rig's aligned trial): the origin
    lies on a face of EPA's initial polytope; the float32 narrowphase must still find MuJoCo's
    contacts (MuJoCo 4: the cap's 16-gon clipped to the floor, pruned to 4)."""
    from brazen.collision.geoms import export_geoms
    from brazen.collision.native import build, mesh_tables
    m = scene_data.data_model('rigs', 'rig_round8')
    d = mj.MjData(m)
    cg = export_geoms(m)
    narrow, tables = build(tempfile.mkdtemp()), mesh_tables(m)
    floor, peg = m.geom('hole_floor').id, m.geom('peg').id
    for depth in (0.1, 0.5, 1.0):
        d.qpos[:3], d.qpos[3:7] = [0.0, 0.0, -0.025 - depth / 1000], [1.0, 0.0, 0.0, 0.0]
        mj.mj_forward(m, d)
        ours = narrow(tables, [(cg.type[g], -1, d.geom_xpos[g], d.geom_xmat[g].reshape(3, 3), cg.size[g], cg.rbound[g])
                               for g in (peg, floor)])
        ref = [d.contact.dist[i] for i in range(d.ncon) if floor in d.contact.geom[i]]
        assert len(ours) == len(ref) == 4
        np.testing.assert_allclose([c[0] for c in ours], ref, atol=1e-7)


@pytest.mark.parametrize('peg, clearance, dt, qpos', [
    (8.0, 0.1, 0.0005, [-2.664731803270204e-11, -2.2774372665512743e-11, -0.02500000223517418, 1.0,
                        -3.2833177101565525e-06, 3.8091782244009664e-06, -2.9700186754411106e-11]),
    (16.0, 0.5115, 0.001, [-2.871623945577273e-11, -2.549119249017906e-11, -0.02499997802078724, 1.0,
                           -2.706705799937481e-06, 2.894154931709636e-06, -2.1520028814503434e-11])])
def test_touching_prism_peg_matches_mujoco(peg, clearance, dt, qpos):
    """A 16-sided prism (mesh) peg resting on a hole floor, nanometres deep (states recorded from
    the rig). In float32 the origin lies within rounding of EPA's polytope boundary: EPA once
    returned 3.8 mm and 30 mm contacts with tilted normals, or none. The touching fallback
    (rc_touch.metal) must give MuJoCo's four contacts along the floor normal. MuJoCo 4 gives each
    its own depth; one below float32 resolution at the part's size (2e-9 m) may be dropped."""
    from brazen.collision.geoms import export_geoms
    from brazen.collision.native import build, mesh_tables
    m = scene_data.data_model('rigs', f'rig_prism{peg:.0f}')
    d = mj.MjData(m)
    d.qpos[:] = qpos
    mj.mj_forward(m, d)
    cg = export_geoms(m)
    floor, peg_g = m.geom('hole_floor').id, m.geom('peg').id
    ours = build(tempfile.mkdtemp())(mesh_tables(m), [(cg.type[g], m.geom_dataid[g], d.geom_xpos[g],
                                                       d.geom_xmat[g].reshape(3, 3), cg.size[g], cg.rbound[g])
                                                      for g in (floor, peg_g)])
    ref = [d.contact.dist[i] for i in range(d.ncon) if floor in d.contact.geom[i]]
    assert len(ref) == 4 and sum(x < -2e-9 for x in ref) <= len(ours) <= len(ref)
    for c in ours:   # each of ours is one of MuJoCo's
        assert min(abs(c[0] - x) for x in ref) < 2e-9
    for c in ours:
        np.testing.assert_allclose(c[2][0], [0.0, 0.0, 1.0], atol=1e-5)   # normal: the floor's
