"""Collision pairs ported from MuJoCo 4.0.1 C, against mj_collision pair by pair at random
relative poses (including exactly and nearly aligned orientations) with and without margin.

Closed-form pairs and plane-mesh match in count, order, position, depth and frame to 1e-12.
Native CCD pairs match the same way except where C's own result is decided by rounding: EPA
on smooth shapes (cylinders, capsules) stops anywhere within its 1e-6 tolerance on a nearly
flat depth function, and a one-ulp change of the input moves the contact normal there (and
with it the perturbation contacts). For those, counts agree for >= 96 % of touching poses,
depths to 1e-6, and every contact matches exactly for >= 90 %."""
import warnings

import numpy as np
import pytest

pytest.importorskip('mujoco')
from brazen.collision.collide import narrowphase  # noqa: E402
from brazen.collision.geoms import export_geoms  # noqa: E402
from brazen.mjpair import PairProbe  # noqa: E402
from test_collision import GEOMS as BASE  # noqa: E402

GEOMS = dict(BASE, cube=dict(type='box', size=[0.02, 0.02, 0.02]), plate=dict(type='box', size=[0.1, 0.05, 0.01]),
             ball=dict(type='sphere', size=[0.005]), ball2=dict(type='sphere', size=[0.004]),
             rod=dict(type='capsule', size=[0.004, 0.015]), rod2=dict(type='capsule', size=[0.003, 0.01]))


def quat(rng, max_angle=None):
    if max_angle is None:
        q = rng.normal(size=4)
    else:
        axis = rng.normal(size=3)
        angle = rng.uniform(0, max_angle)
        q = np.r_[np.cos(angle / 2), np.sin(angle / 2) * axis / np.linalg.norm(axis)]
    return q / np.linalg.norm(q)


def pose_pairs(rng, n, spread=0.03):
    """Random, exactly aligned and nearly aligned relative orientations."""
    for i in range(n):
        q1 = quat(rng) if i % 3 else (quat(rng, 0.02) if i % 2 else np.array([1.0, 0, 0, 0]))
        q0 = quat(rng, 0.3) if i % 5 == 0 else np.array([1.0, 0, 0, 0])
        yield rng.uniform(-0.005, 0.005, 3), q0, rng.uniform(-spread, spread, 3), q1


def matching(theirs, ours):
    """Index of our contact nearest to each of MuJoCo's (MuJoCo 4 gives every contact of a pair
    its own depth; the order of an edge's two clipped points can flip with the EPA face)."""
    if not theirs:
        return []
    cp, op = np.array([c['pos'] for c in theirs]), np.array([o[1] for o in ours])
    return list(np.linalg.norm(cp[:, None] - op[None], axis=2).argmin(1))


def max_error(theirs, ours):
    """inf if counts differ, else the largest position / depth / frame difference of matched contacts."""
    if len(theirs) != len(ours):
        return np.inf
    err = 0.0
    for c, k in zip(theirs, matching(theirs, ours)):
        dist, pos, frame = ours[k]
        err = max(err, np.abs(c['pos'] - pos).max(), abs(c['dist'] - dist), np.abs(c['frame'] - frame).max())
    return err


def compare(a, b, margin=0.0, n=1500, seed=0, spread=0.03):
    """Per pose: max error (inf on a count mismatch) and depth error; number of touching poses."""
    probe = PairProbe(GEOMS[a], GEOMS[b], margin=margin / 2)
    cg = export_geoms(probe.model)
    g1, g2 = (0, 1) if cg.type[0] <= cg.type[1] else (1, 0)
    errors, depth, touching = [], [], 0
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)   # C divides by zero in degenerate branches too
        for pose in pose_pairs(np.random.default_rng(seed), n, spread):
            theirs = probe.contacts(*pose)
            pos, rot = probe.geom_poses()
            ours = narrowphase(cg, g1, g2, rot, pos, margin, 0.0)
            if theirs or ours:
                errors.append(max_error(theirs, ours))
                k = matching(theirs, ours) if len(theirs) == len(ours) else range(min(len(theirs), len(ours)))
                depth.append(max([abs(c['dist'] - ours[j][0]) for c, j in zip(theirs, k)] or [0.0]))
            touching += bool(theirs)
    return np.array(errors), np.array(depth), touching


@pytest.mark.parametrize('pair', [('wall', 'pad', 0.03), ('cube', 'cube', 0.03), ('plate', 'pad', 0.03), ('pad', 'pad', 0.01)])
@pytest.mark.parametrize('margin', [0.0, 0.002])
def test_box_box(pair, margin):
    errors, _, touching = compare(*pair[:2], margin=margin, spread=pair[2])
    assert touching > 300
    assert errors.max() < 1e-12


PRIMITIVES = [('plane', 'ball'), ('plane', 'rod'), ('ball', 'ball2'), ('ball', 'rod'), ('ball', 'peg'), ('ball', 'wall'),
              ('ball', 'pad'), ('rod', 'rod2'), ('rod', 'wall'), ('rod', 'pad'), ('plane', 'chamfer'), ('plane', 'bar')]


@pytest.mark.parametrize('pair', PRIMITIVES)
@pytest.mark.parametrize('margin', [0.0, 0.002])
def test_primitives_and_plane_mesh(pair, margin):
    errors, _, touching = compare(*pair, margin=margin, spread=0.02)
    assert touching > 50
    assert errors.max() < 1e-12


POLYTOPE = [('wall', 'chamfer'), ('wall', 'bar'), ('bar', 'chamfer'), ('chamfer', 'chamfer'), ('ball', 'chamfer'),
            ('ball', 'bar'), ('rod', 'chamfer'), ('rod', 'bar')]
SMOOTH = [('wall', 'peg'), ('peg', 'peg'), ('peg', 'chamfer'), ('rod', 'peg')]


@pytest.mark.parametrize('pair', POLYTOPE)
@pytest.mark.parametrize('margin', [0.0, 0.002])
def test_native_ccd_polytopes(pair, margin):
    errors, _, _ = compare(*pair, margin=margin, n=800, spread=0.02)
    assert np.mean(errors < 1e-9) >= 0.98


@pytest.mark.parametrize('pair', SMOOTH)
@pytest.mark.parametrize('margin', [0.0, 0.002])
def test_native_ccd_smooth_with_perturbation_contacts(pair, margin):
    errors, depth, _ = compare(*pair, margin=margin, n=800, spread=0.02)
    assert np.mean(np.isfinite(errors)) >= 0.96
    assert np.mean(errors < 1e-9) >= 0.9
    assert depth.max() < 1e-6
