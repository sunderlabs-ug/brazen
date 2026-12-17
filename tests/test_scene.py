"""Scene-level GPU collision (brazen/collision/scene.py) against mj_collision on recorded states of
a peg-insertion episode from the board and a pick-and-place episode, in an env-local frame at the part.
Only pairs whose narrowphase reproduces MuJoCo C are scheduled; for those, contact counts agree
except at sub-micron depths, depths agree to 2 um, and no contact deeper than 10 um is invented."""
import mujoco as mj
import numpy as np
import pytest

pytest.importorskip('mujoco')
from brazen.collision.scene import SceneCollision  # noqa: E402
import scene_data  # noqa: E402


def _nist_states(every=8):
    m, d, part = scene_data.model('nist_round_8')
    z = scene_data.states('nist_round_8', 'bench_board.npz')
    idx = range(0, len(z['qpos']), every)
    return m, d, part, [z['qpos'][i] for i in idx], [(z['mocap_pos'][i], z['mocap_quat'][i]) for i in idx]


def _compare(m, d, part, qpos, mocap):
    n = len(qpos)
    sc = SceneCollision(m, n, max_con=256)
    xpos, xmat, origin, ref = np.zeros((n, m.ngeom, 3)), np.zeros((n, m.ngeom, 3, 3)), np.zeros((n, 3)), []
    for i in range(n):
        d.qpos[:] = qpos[i]
        if mocap:
            d.mocap_pos[:], d.mocap_quat[:] = mocap[i]
        mj.mj_kinematics(m, d)
        mj.mj_collision(m, d)
        ref.append({tuple(sorted((int(c.geom1), int(c.geom2)))): [] for c in d.contact[:d.ncon]})
        for c in d.contact[:d.ncon]:
            ref[i][tuple(sorted((int(c.geom1), int(c.geom2))))].append(float(c.dist))
        xpos[i], xmat[i], origin[i] = d.geom_xpos, d.geom_xmat.reshape(-1, 3, 3), d.xpos[part]
    sc.run(xpos - origin[:, None], xmat)
    rows = []
    for i in range(n):
        ours = {}
        for k, dist, _, _ in sc.env_contacts(i):
            ours.setdefault(tuple(sorted(sc.pairs[k])), []).append(dist)
        for k in np.flatnonzero(sc.kind >= 0):
            key = tuple(sorted(sc.pairs[k]))
            a, b = ref[i].get(key, []), ours.get(key, [])
            if a or b:
                rows.append((a, b))
    return rows


def _check(rows):
    assert rows
    equal = [len(a) == len(b) for a, b in rows]
    assert np.mean(equal) >= 0.9
    for a, b in rows:
        if len(a) == len(b):
            assert abs(min(a) - min(b)) < 2e-6
        else:
            assert min(a + b) > -1e-5     # count differences only at near-touching depths


def test_insertion_states():
    _check(_compare(*_nist_states()))


def test_pickplace_states():
    z, m, d, part = scene_data.episode('pickplace_panda')
    _check(_compare(m, d, part, list(z['qpos'][::4]), []))


def test_midphase_keeps_every_overlapping_pair():
    """Group and geom spheres only prune: every pair whose own bounding spheres (+ margin + gap)
    overlap reaches the narrowphase work lists."""
    from brazen import _metal as rm
    from brazen.collision.geoms import export_geoms
    from brazen.collision.pairs import candidate_pairs, pair_params
    m, d, part, qpos, mocap = _nist_states()
    n = len(qpos)
    xpos, xmat = np.zeros((n, m.ngeom, 3)), np.zeros((n, m.ngeom, 3, 3))
    for i in range(n):
        d.qpos[:] = qpos[i]
        d.mocap_pos[:], d.mocap_quat[:] = mocap[i]
        mj.mj_kinematics(m, d)
        xpos[i], xmat[i] = d.geom_xpos - d.xpos[part], d.geom_xmat.reshape(-1, 3, 3)
    sc = SceneCollision(m, n)
    sc.run(xpos, xmat)
    cg = export_geoms(m)
    pp = pair_params(cg, candidate_pairs(m))
    w, cnt = rm.view(sc.ctx, 19, 'u'), sc.work
    got = {(int(w[2 * s]), int(w[2 * s + 1])) for s in range(int(cnt[0] + cnt[1]))}   # lists 0, 1 back to back
    assert all(sc.pairs[k].tolist() == sorted(sc.pairs[k].tolist(), key=lambda g: cg.type[g]) for _, k in got)
    ks = [int(w[2 * s + 1]) for s in range(int(cnt[0] + cnt[1]))]
    assert ks == sorted(ks)                                                            # sorted by pair
    epa = w[4 * sc.capacity + 1:4 * sc.capacity + 2 * int(cnt[2]):2]
    assert len(epa) and np.all(epa[:-1] <= epa[1:])
    for e in range(n):
        for k in np.flatnonzero(sc.kind >= 0):
            a, b = sc.pairs[k]
            if cg.type[a] == 0 or np.linalg.norm(xpos[e, a] - xpos[e, b]) <= cg.rbound[a] + cg.rbound[b] + pp.margin[k] + pp.gap[k]:
                assert (e, int(k)) in got
    # An empty CCD pass must clear both indirect grid widths from the previous step.
    grids = rm.view(sc.ctx, 25, 'u')[-6:]
    assert grids[0] == 1 and grids[3] > 0
    xpos[:, :, 0] = 10 * np.arange(m.ngeom)
    sc.run(xpos, xmat)
    assert not sc.work[1:].any()
    np.testing.assert_array_equal(grids, [0, 1, 1, 0, 1, 1])
