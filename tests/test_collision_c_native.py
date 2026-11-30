"""Float32 kernels of the pairs ported from MuJoCo C (native) against their float64 golden
(brazen/collision), then the Metal build against the CPU build of the same source. Poses are
pair-local, as in the scene pass (env-local frame near the part). Closed-form pairs (box-box,
the plane, sphere and capsule primitives, plane-mesh) match closely. Native CCD pairs agree on
touching and on the deepest depth (EPA tolerance 1e-6); their contact counts differ where EPA
stops elsewhere within its tolerance, which moves the perturbation and clipping contacts (C's
own result does the same under one-ulp input changes, see test_collision_c.py)."""
import warnings

import numpy as np
import pytest

pytest.importorskip('mujoco')
from brazen.collision.collide import narrowphase  # noqa: E402
from brazen.collision.geoms import export_geoms  # noqa: E402
from brazen.collision.native import build, mesh_tables  # noqa: E402
from brazen.mjpair import PairProbe  # noqa: E402
from test_collision_c import GEOMS, POLYTOPE, PRIMITIVES, SMOOTH, pose_pairs  # noqa: E402

PAIRS = [('wall', 'pad', 0.03, 0.0), ('cube', 'cube', 0.03, 0.0), ('plate', 'pad', 0.03, 0.0), ('pad', 'pad', 0.01, 0.0),
         ('wall', 'pad', 0.03, 0.002)] + [(a, b, 0.02, m) for a, b in PRIMITIVES for m in (0.0, 0.002)]


@pytest.fixture(scope='module')
def cpu(tmp_path_factory):
    return build(tmp_path_factory.mktemp('rigid_c'))


def cases(a, b, spread, margin, n=900, seed=1):
    probe = PairProbe(GEOMS[a], GEOMS[b], margin=margin / 2)
    cg, tables = export_geoms(probe.model), mesh_tables(probe.model)
    g = (0, 1) if cg.type[0] <= cg.type[1] else (1, 0)
    out = []
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        for pose in pose_pairs(np.random.default_rng(seed), n, spread):
            probe.contacts(*pose)
            pos, rot = probe.geom_poses()
            ref = narrowphase(cg, *g, rot, pos, margin, 0.0)
            geoms = [(int(cg.type[k]), int(probe.model.geom_dataid[k]), pos[k], rot[k], cg.size[k], cg.rbound[k]) for k in g]
            out.append((ref, geoms))
    return tables, out


def errors(ref, out):
    """(depth, position, normal) errors, each float64 contact matched to the nearest float32 one
    (float32 rounding can reorder points that a clipping step emits in a different branch)."""
    near = [min(out, key=lambda o: np.abs(r[1] - o[1]).max()) for r in ref]
    return (max(abs(r[0] - o[0]) for r, o in zip(ref, near)), max(np.abs(r[1] - o[1]).max() for r, o in zip(ref, near)),
            max(np.abs(r[2][0] - o[2][0]).max() for r, o in zip(ref, near)))


# The chamfer's 24-gon faces are regular: MuJoCo 4's plane-mesh and multi-contact prune such a
# polygon to the quadrilateral of largest area (hull4 / hull4f), and among the equal-area ones
# the pick follows rounding, so float32 (and the Metal build against the CPU build) can keep a
# different, equally valid subset. For those pairs the deepest contact is held to the full bounds
# and the rest to measured agreement rates (counts 97.4 %, deepest depths 97.4 %).
def _ties(pair):
    return 'chamfer' in pair[:2]


def _deepest(contacts):
    return min(contacts, key=lambda c: c[0])


@pytest.mark.parametrize('pair', PAIRS)
def test_closed_form_float32(cpu, pair):
    tables, rows = cases(*pair)
    rows = [(ref, cpu(tables, geoms, margin=pair[3])) for ref, geoms in rows]
    same = [len(ref) == len(out) for ref, out in rows]
    if _ties(pair):
        assert np.mean(same) >= 0.97
        deep = np.array([errors([_deepest(r)], [_deepest(o)]) for r, o in rows if r and o])
        assert len(deep) > 40 and deep[:, 0].max() < 1e-7 and deep[:, 1].max() < 1e-6
        return
    assert np.mean(same) >= 0.99
    err = np.array([errors(ref, out) for (ref, out), s in zip(rows, same) if s and ref])
    assert len(err) > 40
    assert np.percentile(err[:, 0], 99) < 1e-7 and np.percentile(err[:, 1], 99) < 1e-6
    assert np.percentile(err[:, 2], 99) < 1e-5


@pytest.mark.parametrize('pair', PAIRS)
def test_closed_form_metal_matches_cpu(cpu, pair):
    from brazen.collision.metal import GpuPairs
    tables, rows = cases(*pair)
    gpu = GpuPairs(tables, len(rows))
    res, _ = gpu([geoms for _, geoms in rows], margin=pair[3])
    rows = [(cpu(tables, geoms, margin=pair[3]), out) for (_, geoms), out in zip(rows, res)]
    assert np.mean([len(a) == len(b) for a, b in rows]) >= 0.995
    if _ties(pair):
        deep = np.array([errors([_deepest(a)], [_deepest(b)]) for a, b in rows if a and b])
        assert deep[:, 1].max() < 1e-6 and deep[:, 2].max() < 1e-5
        return
    err = np.array([errors(a, b) for a, b in rows if a and len(a) == len(b)])
    assert np.percentile(err[:, 1], 99) < 1e-6 and np.percentile(err[:, 2], 99) < 1e-5


CCD = [(a, b, m) for a, b in POLYTOPE + SMOOTH for m in (0.0, 0.002)]


def ccd_agreement(rows):
    """(touching agrees, deepest depth within 1e-6, same count) as fractions of touching poses."""
    hits = [(r, o) for r, o in rows if r or o]
    both = [(r, o) for r, o in hits if r and o]
    depth = [abs(min(x[0] for x in r) - min(x[0] for x in o)) < 1e-6 for r, o in both]
    return len(both) / len(hits), np.mean(depth), np.mean([len(r) == len(o) for r, o in hits])


@pytest.mark.parametrize('pair', CCD)
def test_native_ccd_float32(cpu, pair):
    tables, rows = cases(pair[0], pair[1], 0.02, pair[2], n=500)
    touch, depth, count = ccd_agreement([(ref, cpu(tables, geoms, margin=pair[2])) for ref, geoms in rows])
    assert touch >= 0.99 and depth >= (0.97 if _ties(pair) else 0.98) and count >= 0.8


@pytest.mark.parametrize('pair', CCD[::3])
def test_native_ccd_metal_matches_cpu(cpu, pair):
    from brazen.collision.metal import GpuPairs
    tables, rows = cases(pair[0], pair[1], 0.02, pair[2], n=500)
    res, _ = GpuPairs(tables, len(rows))([geoms for _, geoms in rows], margin=pair[2])
    touch, depth, count = ccd_agreement([(cpu(tables, geoms, margin=pair[2]), out) for (_, geoms), out in zip(rows, res)])
    assert touch >= 0.99 and depth >= 0.98 and count >= 0.75
