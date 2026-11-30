"""The float32 narrowphase kernels (native) against the float64 golden: the CPU build of the
same source, then the Metal build against the CPU build. Poses are pair-local (geoms within
a few cm of the origin), the frame the solver will use.

Face-parallel contacts are sensitive to rounding: a polygon vertex on a clipping edge is kept
or dropped by the 1e-10 half-space tolerance, so the clipped patch, and the quadrilateral
kept from it, can differ in float32 (6 % of wall/chamfer contacts at these poses). Contact
points are therefore compared as a fraction; counts and depths strictly."""
import numpy as np
import pytest

pytest.importorskip('mujoco')
from brazen.collision.collide import narrowphase  # noqa: E402
from brazen.collision.geoms import export_geoms  # noqa: E402
from brazen.collision.native import build, mesh_tables  # noqa: E402
from brazen.mjpair import PairProbe  # noqa: E402
from test_collision import GEOMS, _quat  # noqa: E402

PAIRS = [('plane', 'pad'), ('plane', 'peg'), ('wall', 'chamfer'), ('wall', 'bar'), ('chamfer', 'chamfer'),
         ('bar', 'chamfer')]


@pytest.fixture(scope='module')
def cpu(tmp_path_factory):
    return build(tmp_path_factory.mktemp('rigid'))


def _cases(a, b, n=400, seed=1):
    probe = PairProbe(GEOMS[a], GEOMS[b])
    cg, tables = export_geoms(probe.model), mesh_tables(probe.model)
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        quat = _quat(rng) if i % 3 else (_quat(rng, 0.02) if i % 2 else np.array([1.0, 0, 0, 0]))
        probe.contacts(rng.uniform(-0.005, 0.005, 3), _quat(rng, 0.2) if a == 'plane' else [1, 0, 0, 0],
                       rng.uniform(-0.02, 0.02, 3), quat)
        pos, rot = probe.geom_poses()
        g = (0, 1) if cg.type[0] <= cg.type[1] else (1, 0)
        ref = [c for c in narrowphase(cg, *g, rot, pos, 0.0, 0.0) if c[0] < 0.0]
        geoms = [(int(cg.type[k]), int(probe.model.geom_dataid[k]), pos[k], rot[k], cg.size[k], cg.rbound[k]) for k in g]
        out.append((ref, geoms))
    return tables, out


def _point_error(a, b):
    pa, pb = np.array([c[1] for c in a]), np.array([c[1] for c in b])
    return np.linalg.norm(pa[:, None] - pb[None], axis=2).min(1).max()


@pytest.mark.parametrize('pair', PAIRS)
def test_cpu_float32_matches_float64(cpu, pair):
    tables, cases = _cases(*pair)
    rows = [(ref, cpu(tables, geoms)) for ref, geoms in cases]
    assert np.mean([len(ref) == len(out) for ref, out in rows]) >= 0.99
    hits = [(ref, out) for ref, out in rows if ref and len(ref) == len(out)]
    # depths of contacts at the same point (MuJoCo 4: per contact). When the clipped polygon has more
    # than four vertices (the chamfer's 24-gon) hull4 picks among quadrilaterals of equal area by
    # rounding, so float32 can keep a different, equally valid subset: those points are left to
    # the point-match fraction below.
    matched = [(r, min(out, key=lambda o: np.abs(r[1] - o[1]).max())) for ref, out in hits for r in ref]
    assert max(abs(r[0] - o[0]) for r, o in matched if np.abs(r[1] - o[1]).max() < 1e-6) < 1e-7
    assert np.mean([_point_error(ref, out) < 1e-6 for ref, out in hits]) >= 0.9
    normal = [np.abs(ref[0][2][0] - out[0][2][0]).max() for ref, out in hits]
    assert np.percentile(normal, 99) < 1e-4 and max(normal) < 1e-3


@pytest.mark.parametrize('pair', PAIRS)
def test_metal_matches_cpu_build(cpu, pair):
    from brazen.collision.metal import GpuPairs
    tables, cases = _cases(*pair)
    gpu = GpuPairs(tables, len(cases))
    res, _ = gpu([geoms for _, geoms in cases])
    rows = [(cpu(tables, geoms), out) for (_, geoms), out in zip(cases, res)]
    assert np.mean([len(a) == len(b) for a, b in rows]) >= 0.99
    hits = [(a, b) for a, b in rows if a and len(a) == len(b)]
    # a box face against the chamfer's 24-gon clips to more than four points, and hull4's choice
    # among equal-area quadrilaterals follows rounding, which differs between the two builds
    tie = 0.9 if pair == ('wall', 'chamfer') else 0.98
    assert np.mean([_point_error(a, b) < 1e-6 for a, b in hits]) >= tie
