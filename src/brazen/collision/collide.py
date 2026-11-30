"""Scene-level float64 collision: candidate pairs, bounding-sphere test, narrowphase dispatch.

Pairs are called in MuJoCo's argument order (lower geom type first) with margin + gap as the
pair margin, as mj_collision calls its collision table, and the contact's geom ids follow
that order, so normals point from the first to the second geom. Every pair function is a
port of MuJoCo 4.0.1 C. Pair types without a port raise NotImplementedError: no approximate
stand-in is used.
"""
from dataclasses import dataclass

import numpy as np

from . import primitives as pr
from .boxbox import box_box
from .capsule_box import capsule_box, sphere_box
from .convex_c import convex, plane_convex
from .cvec import make_frame as c_frame
from .geoms import BOX, CAPSULE, CYLINDER, MESH, PLANE, SPHERE
from .pairs import make_frame, sphere_overlap
from .plane import plane_box, plane_cylinder

CONVEX = {(SPHERE, MESH), (CAPSULE, CYLINDER), (CAPSULE, MESH), (CYLINDER, CYLINDER), (CYLINDER, BOX), (CYLINDER, MESH),
          (BOX, MESH), (MESH, MESH)}
PRIMITIVE = {(PLANE, SPHERE), (PLANE, CAPSULE), (SPHERE, SPHERE), (SPHERE, CAPSULE), (SPHERE, CYLINDER), (SPHERE, BOX),
             (CAPSULE, CAPSULE), (CAPSULE, BOX)}
PORTED = CONVEX | PRIMITIVE | {(PLANE, BOX), (PLANE, CYLINDER), (PLANE, MESH), (BOX, BOX)}


@dataclass(frozen=True)
class Contact:
    geom: tuple
    pair: int                 # index into PairParams
    dist: float
    pos: np.ndarray
    frame: np.ndarray


def _geom(cg, g, rot, pos):
    return int(cg.type[g]), pos[g], rot[g], cg.size[g], cg.mesh.get(g)


def _out(con):
    """(dist, pos, normal[, tangent]) lists -> (dist, pos, frame) arrays."""
    return [(float(c[0]), np.array(c[1]), np.array(c_frame(c[2], c[3] if len(c) > 3 else None))) for c in con]


def _primitive(t, a, b, reach):
    """MuJoCo C's closed-form pair functions; a, b = (pos, mat row-major, size) lists."""
    (p1, m1, s1), (p2, m2, s2) = a, b
    if t == (PLANE, SPHERE):
        return pr.plane_sphere(p1, m1, p2, s2[0], reach)
    if t == (PLANE, CAPSULE):
        return pr.plane_capsule(p1, m1, p2, m2, s2, reach)
    if t == (SPHERE, SPHERE):
        return pr.sphere_sphere(p1, m1, s1[0], p2, m2, s2[0], reach)
    if t == (SPHERE, CAPSULE):
        return pr.sphere_capsule(p1, m1, s1[0], p2, m2, s2, reach)
    if t == (SPHERE, CYLINDER):
        return pr.sphere_cylinder(p1, m1, s1[0], p2, m2, s2, reach)
    if t == (SPHERE, BOX):
        return sphere_box(p1, s1[0], p2, m2, s2, reach)
    if t == (CAPSULE, CAPSULE):
        return pr.capsule_capsule(p1, m1, s1, p2, m2, s2, reach)
    return capsule_box(p1, m1, s1, p2, m2, s2, reach)


def narrowphase(cg, g1, g2, rot, pos, margin, gap, tolerance=1e-6, iterations=35):
    """[(dist, pos, frame)] of geoms g1, g2 with type(g1) <= type(g2)."""
    t = (int(cg.type[g1]), int(cg.type[g2]))
    if t not in PORTED:
        raise NotImplementedError(f'narrowphase for geom types {t} is not ported')
    reach = margin + gap
    if t in PRIMITIVE:
        lists = lambda g: ([float(x) for x in pos[g]], [float(x) for x in rot[g].ravel()],  # noqa: E731
                           [float(x) for x in cg.size[g]])
        return _out(_primitive(t, lists(g1), lists(g2), reach))
    if t[0] == PLANE:
        n = rot[g1][:, 2]
        if t[1] == MESH:
            return _out(plane_convex(pos[g1], rot[g1], _geom(cg, g2, rot, pos), reach, cg.rbound[g2]))
        if t[1] == BOX:
            pts = plane_box(n, pos[g1], pos[g2], rot[g2], cg.size[g2], reach)
        else:
            pts = plane_cylinder(n, pos[g1], pos[g2], rot[g2][:, 2], cg.size[g2][0], cg.size[g2][1], rot[g2][:, 0])
        frame = make_frame(n)
        return [(d, x, frame) for d, x in pts]
    if t == (BOX, BOX):
        return [(d, x, make_frame(n)) for d, x, n in box_box(pos[g1], rot[g1], cg.size[g1], pos[g2], rot[g2], cg.size[g2], reach)]
    return _out(convex(_geom(cg, g1, rot, pos), _geom(cg, g2, rot, pos), reach, cg.rbound[g1], cg.rbound[g2],
                       tolerance, iterations))


def collide(cg, pp, rot, pos, tolerance=1e-6, iterations=35):
    """Contacts of all candidate pairs (PairParams pp) at geom poses rot (G, 3, 3), pos (G, 3)."""
    out = []
    for k in np.flatnonzero(sphere_overlap(cg, pp, pos)):
        g1, g2 = (int(g) for g in pp.geom[k])
        if cg.type[g1] > cg.type[g2]:
            g1, g2 = g2, g1
        for dist, x, frame in narrowphase(cg, g1, g2, rot, pos, pp.margin[k], pp.gap[k], tolerance, iterations):
            if dist < pp.margin[k] + pp.gap[k]:
                out.append(Contact((g1, g2), int(k), float(dist), x, frame))
    return out
