"""Float64 collision golden against MuJoCo C's mj_collision, pair by pair and per scene:
candidate pairs, contact parameters, plane-box, plane-cylinder and the box/convex-mesh native
CCD with multi-contact (all other pairs: test_collision_c.py)."""
import mujoco as mj
import numpy as np
import pytest

pytest.importorskip('mujoco')
from brazen.collision.collide import narrowphase  # noqa: E402
from brazen.collision.geoms import export_geoms  # noqa: E402
from brazen.collision.pairs import candidate_pairs, pair_params  # noqa: E402
from brazen.mjpair import PairProbe  # noqa: E402
import scene_data  # noqa: E402


def _ring(r, n=24, z=0.0):
    a = np.arange(n) * 2 * np.pi / n
    return np.c_[r * np.cos(a), r * np.sin(a), np.full(n, z)]


GEOMS = dict(plane=dict(type='plane', size=[1, 1, 0.1]), wall=dict(type='box', size=[0.01, 0.008, 0.012]),
             pad=dict(type='box', size=[0.004, 0.003, 0.02]), peg=dict(type='cylinder', size=[0.004, 0.02]),
             chamfer=dict(type='mesh', vert=np.r_[_ring(0.0032), _ring(0.004, z=0.0008)]),
             bar=dict(type='mesh', vert=[[x, y, z] for x in (-.004, .004) for y in (-.003, .003) for z in (-.02, .02)]))


def _quat(rng, max_angle=None):
    if max_angle is None:
        q = rng.normal(size=4)
    else:
        axis = rng.normal(size=3)
        angle = rng.uniform(0, max_angle)
        q = np.r_[np.cos(angle / 2), np.sin(angle / 2) * axis / np.linalg.norm(axis)]
    return q / np.linalg.norm(q)


def _compare(a, b, n=600, seed=0, flags=0):
    """Yield (MuJoCo contacts, ours) at random poses: random or near-aligned orientations."""
    probe = PairProbe(GEOMS[a], GEOMS[b])
    probe.model.opt.disableflags = flags
    cg = export_geoms(probe.model)
    rng = np.random.default_rng(seed)
    for i in range(n):
        quat = _quat(rng) if i % 3 else (_quat(rng, 0.02) if i % 2 else np.array([1.0, 0, 0, 0]))
        theirs = probe.contacts(rng.uniform(-0.005, 0.005, 3), _quat(rng, 0.2) if a == 'plane' else [1, 0, 0, 0],
                                rng.uniform(-0.02, 0.02, 3), quat)
        pos, rot = probe.geom_poses()
        g1, g2 = (0, 1) if cg.type[0] <= cg.type[1] else (1, 0)
        ours = [c for c in narrowphase(cg, g1, g2, rot, pos, 0.0, 0.0) if c[0] < 0.0]
        yield theirs, ours


def _exact(theirs, ours):
    if len(theirs) != len(ours):
        return False
    if not ours:
        return True
    # MuJoCo 4 gives every contact of a pair its own depth, so contacts pair up by position (the
    # order of an edge's two clipped points can flip with the EPA face's vertex order)
    cp, op = np.array([c['pos'] for c in theirs]), np.array([c[1] for c in ours])
    gap = np.linalg.norm(cp[:, None] - op[None], axis=2)
    match = gap.argmin(1)
    err = max(gap.min(1).max(),
              max(abs(c['dist'] - ours[k][0]) for c, k in zip(theirs, match)),
              max(np.abs(c['frame'] - ours[k][2]).max() for c, k in zip(theirs, match)))
    return err < 1e-9


@pytest.mark.parametrize('pair', [('plane', 'pad'), ('plane', 'peg')])
def test_plane_primitives_exact(pair):
    assert all(_exact(t, o) for t, o in _compare(*pair))


@pytest.mark.parametrize('pair', [('wall', 'chamfer'), ('wall', 'bar'), ('chamfer', 'chamfer'), ('bar', 'chamfer')])
def test_polytope_ccd_with_multicontact(pair):
    rows = [(len(t), len(o), _exact(t, o)) for t, o in _compare(*pair) if t or o]
    assert all(nt == no for nt, no, _ in rows)
    assert np.mean([e for *_, e in rows]) >= 0.99


def _scenes():   # every candidate pair touches at once below: room for all their contacts
    return [scene_data.compile_with_memory(name, 256) for name in ('nist_round_8', 'pickplace_panda')]


def test_candidate_pairs_match_mujoco():
    """With huge margins nearly every candidate pair reports a contact, so mj_collision's pair set
    is visible. MuJoCo 4's box-box collider clips the incident face to the reference face, so
    boxes beside each other report nothing even within the margin: our narrowphase must agree."""
    for m in _scenes():
        ours = {tuple(int(g) for g in p) for p in candidate_pairs(m)}
        m.geom_margin[:] = m.body_margin[:] = 5.0
        d = mj.MjData(m)
        mj.mj_kinematics(m, d)
        mj.mj_collision(m, d)
        theirs = {tuple(sorted((int(c.geom1), int(c.geom2)))) for c in d.contact[:d.ncon]}
        assert theirs <= ours
        cg = export_geoms(m)
        rot = d.geom_xmat.reshape(-1, 3, 3)
        for a, b in ours - theirs:
            g1, g2 = (a, b) if cg.type[a] <= cg.type[b] else (b, a)
            assert not narrowphase(cg, g1, g2, rot, d.geom_xpos, 10.0, 0.0), (a, b)


def _touching(name, file):
    """Model and data at the first recorded state with contacts."""
    m, d, _ = scene_data.model(name)
    z = scene_data.states(name, file)
    for i in range(len(z['qpos'])):
        d.qpos[:] = z['qpos'][i]
        if 'mocap_pos' in z:
            d.mocap_pos[:], d.mocap_quat[:] = z['mocap_pos'][i], z['mocap_quat'][i]
        mj.mj_forward(m, d)
        if d.ncon > 2:
            return m, d
    raise AssertionError(f'{name}/{file}: no state with contacts')


def test_pair_params_match_mujoco():
    for m, d in (_touching('nist_round_8', 'episode_in_hand.npz'), _touching('pickplace_panda', 'episode_7001.npz')):
        pp = pair_params(export_geoms(m), candidate_pairs(m))
        index = {tuple(g): k for k, g in enumerate(pp.geom)}
        assert d.ncon > 0
        for c in d.contact[:d.ncon]:
            k = index[tuple(sorted((int(c.geom1), int(c.geom2))))]
            assert pp.condim[k] == c.dim and pp.margin[k] == c.includemargin
            np.testing.assert_array_equal(pp.friction[k], c.friction)
            np.testing.assert_array_equal(pp.solref[k], c.solref)
            np.testing.assert_array_equal(pp.solimp[k], c.solimp)


def test_plane_cylinder_upright_uses_cylinder_axes():
    """An upright cylinder (axis along the plane normal) takes its rim point along its own x axis;
    any tilt picks the tilt direction (both MuJoCo C, unlike MuJoCo Warp)."""
    probe = PairProbe(GEOMS['plane'], dict(type='cylinder', size=[0.03, 0.05]))
    cg = export_geoms(probe.model)
    for yaw in (0.0, 0.7, 2.0):
        for tilt in (0.0, 1e-12, 1e-9, 1e-5):
            q = np.array([np.cos(yaw / 2) * np.cos(tilt / 2), np.cos(yaw / 2) * np.sin(tilt / 2),
                          np.sin(yaw / 2) * np.sin(tilt / 2), np.sin(yaw / 2) * np.cos(tilt / 2)])
            theirs = probe.contacts(np.zeros(3), [1, 0, 0, 0], [0, 0, 0.0499], q)
            pos, rot = probe.geom_poses()
            ours = [c for c in narrowphase(cg, 0, 1, rot, pos, 0.0, 0.0) if c[0] < 0.0]
            assert _exact(theirs, ours)
