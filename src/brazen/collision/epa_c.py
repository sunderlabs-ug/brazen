# Ported from MuJoCo 3.10.0, src/engine/engine_collision_gjk.c (polytope2/3/4, attachFace,
# horizon, epa, epaWitness). Copyright 2024 DeepMind Technologies Limited. Licensed under the
# Apache License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0). Modified: translated
# to Python as the float64 golden for the GPU kernels; control flow and arithmetic order kept.
"""EPA of MuJoCo's native CCD: an initial polytope from the GJK simplex (a hexahedron around a
segment or triangle, or the tetrahedron), faces oriented outward from the polytope centre and
linked to their neighbours, then expansion towards the closest face over a horizon found by
recursion across visible faces. Status codes follow mjEPAStatus."""
import math
from dataclasses import dataclass, field

from .ccdobj import epa_support
from .cvec import MAX_LIMIT, MINVAL, add3, cross3, det3, dot3, lincomb, mat_vec, norm3, scl3, sub3
from .gjk_c import project_origin_plane, tri_areas, tri_minors

MINDIST2 = MINDIST3 = MINDIST4 = MINVAL * MINVAL
MINEPATOL = MINVAL
P2_NONCONVEX, P3_BAD_NORMAL, P3_INVALID_V4, P3_INVALID_V5, P3_MISSING_ORIGIN, P3_ORIGIN_ON_FACE, \
    P4_MISSING_ORIGIN = range(1, 8)


@dataclass
class Face:
    verts: tuple
    adj: list
    v: list = None
    dist2: float = None
    index: int = -1


@dataclass
class Polytope:
    max_faces: int
    verts: list = field(default_factory=list)
    faces: list = field(default_factory=list)
    map: list = field(default_factory=list)
    center: list = None
    horizon: list = field(default_factory=list)   # (face index, edge)
    w: list = None


def attach_face(pt, v1, v2, v3, adj1, adj2, adj3):
    face = Face((v1, v2, v3), [adj1, adj2, adj3])
    pt.faces.append(face)
    ret, proj = project_origin_plane(pt.verts[v3].vert, pt.verts[v2].vert, pt.verts[v1].vert)
    if ret:
        return 0.0
    if dot3(proj, sub3(pt.verts[v1].vert, pt.center)) < 0:
        proj = scl3(proj, -1)
    face.v, face.dist2, face.index = proj, dot3(proj, proj), -1
    return face.dist2


def _replace_simplex3(pt, status, v1, v2, v3):
    status.nsimplex = 3
    status.simplex = [pt.verts[v1], pt.verts[v2], pt.verts[v3], status.simplex[3]]
    pt.faces, pt.verts, pt.map = [], [], []


def _fill_map(pt, n):
    pt.map = pt.faces[:n]
    for i, f in enumerate(pt.map):
        f.index = i


def _rotmat(axis):
    n = norm3(axis)
    u1, u2, u3 = axis[0] / n, axis[1] / n, axis[2] / n
    s, c = 0.86602540378, -0.5
    return [c + u1 * u1 * (1 - c), u1 * u2 * (1 - c) - u3 * s, u1 * u3 * (1 - c) + u2 * s,
            u2 * u1 * (1 - c) + u3 * s, c + u2 * u2 * (1 - c), u2 * u3 * (1 - c) - u1 * s,
            u1 * u3 * (1 - c) - u2 * s, u2 * u3 * (1 - c) + u1 * s, c + u3 * u3 * (1 - c)]


def _ray_triangle(v1, v2, v3, v4, v5):
    d12, d13, d14, d15 = sub3(v2, v1), sub3(v3, v1), sub3(v4, v1), sub3(v5, v1)
    vol1, vol2, vol3 = det3(d13, d14, d12), det3(d14, d15, d12), det3(d15, d13, d12)
    if vol1 >= 0 and vol2 >= 0 and vol3 >= 0:
        return 1
    if vol1 <= 0 and vol2 <= 0 and vol3 <= 0:
        return -1
    return 0


HEXA2 = ((0, 2, 3, 1, 3, 2), (0, 4, 2, 2, 4, 0), (0, 3, 4, 0, 5, 1), (1, 3, 2, 5, 0, 4), (1, 2, 4, 3, 1, 5),
         (1, 4, 3, 4, 2, 3))


def polytope2(pt, status, obj1, obj2):
    v1, v2 = status.simplex[0].vert, status.simplex[1].vert
    pt.center = scl3(add3(v1, v2), 0.5)
    diff = sub3(v2, v1)
    value, index = MAX_LIMIT, 0
    for i in range(3):
        if abs(diff[i]) < value:
            value, index = abs(diff[i]), i
    e = [0.0, 0.0, 0.0]
    e[index] = 1.0
    d1 = cross3(e, diff)
    R = _rotmat(diff)
    d2 = mat_vec(R, d1)
    d3 = mat_vec(R, d2)
    pt.verts += [status.simplex[0], status.simplex[1]]
    for d in (d1, d2, d3):
        pt.verts.append(epa_support(obj1, obj2, d, norm3(d)))
    for a, b, c, j1, j2, j3 in HEXA2:
        if attach_face(pt, a, b, c, j1, j2, j3) < MINDIST2:
            _replace_simplex3(pt, status, a, b, c)
            return polytope3(pt, status, obj1, obj2)
    if not _ray_triangle(v1, v2, pt.verts[2].vert, pt.verts[3].vert, pt.verts[4].vert):
        return P2_NONCONVEX
    _fill_map(pt, 6)
    return 0


def tri_affine(v1, v2, v3, p):
    m, x, y = tri_minors(v1, v2, v3)
    c = tri_areas(p, v1, v2, v3, x, y)
    return [c[0] / m, c[1] / m, c[2] / m]


def _tri_point_intersect(v1, v2, v3, p):
    lam = tri_affine(v1, v2, v3, p)
    if lam[0] < 0 or lam[1] < 0 or lam[2] < 0:
        return False
    pr = [v1[i] * lam[0] + v2[i] * lam[1] + v3[i] * lam[2] for i in range(3)]
    return norm3(sub3(pr, p)) < MINVAL


def _same_side(p0, p1, p2, p3):
    n = cross3(sub3(p1, p0), sub3(p2, p0))
    dot1, dot2 = dot3(n, sub3(p3, p0)), dot3(n, scl3(p0, -1))
    return (dot1 > 0 and dot2 > 0) or (dot1 < 0 and dot2 < 0)


def test_tetra(p0, p1, p2, p3):
    return _same_side(p0, p1, p2, p3) and _same_side(p1, p2, p3, p0) and _same_side(p2, p3, p0, p1) \
        and _same_side(p3, p0, p1, p2)


HEXA3 = ((4, 0, 1, 1, 3, 2), (4, 2, 0, 2, 4, 0), (4, 1, 2, 0, 5, 1), (3, 1, 0, 5, 0, 4), (3, 0, 2, 3, 1, 5),
         (3, 2, 1, 4, 2, 3))   # vertex slots: 0-2 simplex, 3 = v5 (-n), 4 = v4 (+n)


def polytope3(pt, status, obj1, obj2):
    v1, v2, v3 = (status.simplex[i].vert for i in range(3))
    pt.center = scl3(add3(add3(v1, v2), v3), 1.0 / 3.0)
    n = cross3(sub3(v2, v1), sub3(v3, v1))
    n_norm = norm3(n)
    if n_norm < MINVAL:
        return P3_BAD_NORMAL
    n_neg = scl3(n, -1)
    pt.verts += [status.simplex[0], status.simplex[1], status.simplex[2]]
    pt.verts.append(epa_support(obj1, obj2, n_neg, n_norm))   # v5
    pt.verts.append(epa_support(obj1, obj2, n, n_norm))       # v4
    v5, v4 = pt.verts[3].vert, pt.verts[4].vert
    if _tri_point_intersect(v1, v2, v3, v4):
        return P3_INVALID_V4
    if _tri_point_intersect(v1, v2, v3, v5):
        return P3_INVALID_V5
    if status.dist > 10 * MINVAL and not test_tetra(v1, v2, v3, v4) and not test_tetra(v1, v2, v3, v5):
        return P3_MISSING_ORIGIN
    for a, b, c, j1, j2, j3 in HEXA3:
        if attach_face(pt, a, b, c, j1, j2, j3) < MINDIST3:
            return P3_ORIGIN_ON_FACE
    _fill_map(pt, 6)
    return 0


TETRA = ((0, 1, 2, 1, 3, 2), (0, 3, 1, 2, 3, 0), (0, 2, 3, 0, 3, 1), (3, 2, 1, 2, 0, 1))


def polytope4(pt, status, obj1, obj2):
    pt.verts += status.simplex[:4]
    p = [v.vert for v in pt.verts[:4]]
    pt.center = scl3(add3(add3(add3(p[0], p[1]), p[2]), p[3]), 0.25)
    for a, b, c, j1, j2, j3 in TETRA:
        if attach_face(pt, a, b, c, j1, j2, j3) < MINDIST4:
            _replace_simplex3(pt, status, a, b, c)
            return polytope3(pt, status, obj1, obj2)
    if not test_tetra(*p):
        return P4_MISSING_ORIGIN
    _fill_map(pt, 4)
    return 0


def _delete_face(pt, face):
    if face.index >= 0:
        last = pt.map.pop()
        if last is not face:
            pt.map[face.index] = last
            last.index = face.index
    face.index = -2


def _get_edge(face, vertex):
    return 0 if face.verts[0] == vertex else (1 if face.verts[1] == vertex else 2)


def _horizon_rec(pt, face, e):
    if dot3(face.v, pt.w) - face.dist2 > MINVAL:
        verts = face.verts
        _delete_face(pt, face)
        for k in (1, 2):
            i = (e + k) % 3
            adj = pt.faces[face.adj[i]]
            if adj.index > -2:
                adj_edge = _get_edge(adj, verts[(i + 1) % 3])
                if not _horizon_rec(pt, adj, adj_edge):
                    pt.horizon.append((face.adj[i], adj_edge))
        return True
    return False


def horizon(pt, face):
    _delete_face(pt, face)
    verts = face.verts
    for i, first in ((0, True), (1, False), (2, False)):
        adj = pt.faces[face.adj[i]]
        adj_edge = _get_edge(adj, verts[(i + 1) % 3])
        if (first or adj.index > -2) and not _horizon_rec(pt, adj, adj_edge):
            pt.horizon.append((face.adj[i], adj_edge))


def epa_witness(pt, face):
    v1, v2, v3 = (pt.verts[i] for i in face.verts)
    lam = tri_affine(v1.vert, v2.vert, v3.vert, face.v)
    return -math.sqrt(face.dist2), lincomb(lam, [v1.vert1, v2.vert1, v3.vert1]), lincomb(lam, [v1.vert2, v2.vert2, v3.vert2])
