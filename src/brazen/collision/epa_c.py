# Ported from MuJoCo 4.0.1, src/engine/engine_collision_gjk.c (polytope2/3/4, recoverHexa,
# replaceSimplex2/3, replaceBestSimplex3, originOnEdge, rayTriangle, attachFace, horizon,
# triAffineCoord, epaWitness, epa). Copyright 2024 DeepMind Technologies Limited. Licensed under
# the Apache License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0). Modified:
# translated to Python as the float64 golden for the GPU kernels; control flow and arithmetic
# order kept.
"""EPA of MuJoCo's native CCD: an initial polytope from the GJK simplex held on the objects (a
hexahedron around a segment or triangle, or the tetrahedron; degenerate simplices fall back to
a better-conditioned one), faces oriented outward from the polytope centre and linked to their
neighbours, then expansion towards the closest face over a horizon. Status codes follow
mjEPAStatus. The final face's support points go back onto the objects for multi-contact."""
import math
from dataclasses import dataclass, field

from .ccdobj import Vertex, epa_support
from .cvec import MAX_LIMIT, MINVAL, add3, cross3, det3, dot3, mat_vec, norm3, scl3, sub3
from .gjk_c import discrete_geom, lincomb, project_origin_line, project_origin_plane, s2d, tri_areas, tri_axes

MINDIST2 = MINDIST3 = MINDIST4 = MINVAL * MINVAL
MINEPATOL = MINVAL
MINEPATOL2 = MINEPATOL * MINEPATOL
NOCONTACT = -1
P2_INVALID_FACES, P2_NONCONVEX, P2_ORIGIN_ON_FACE, P3_BAD_NORMAL, P3_INVALID_V4, P3_INVALID_V5, \
    P3_MISSING_ORIGIN, P3_ORIGIN_ON_FACE, P4_MISSING_ORIGIN = range(1, 10)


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
    max_edges: int
    verts: list = field(default_factory=list)
    faces: list = field(default_factory=list)
    map: list = field(default_factory=list)
    center: list = None
    horizon: list = field(default_factory=list)   # (face index, edge)
    nedges: int = 0                               # edges found (can exceed max_edges)
    w: list = None


def make_polytope(iterations):
    return Polytope(max_faces=6 * iterations, max_edges=24 + max(0, iterations - 35))


def _reset(pt):
    pt.faces, pt.verts, pt.map = [], [], []


def insert_vertex(pt, obj1, obj2, i):
    v1, v2 = list(obj1.suppvert[i]), list(obj2.suppvert[i])
    pt.verts.append(Vertex(sub3(v1, v2), v1, v2, obj1.suppind[i], obj2.suppind[i]))
    return len(pt.verts) - 1


def _set_supp(obj1, obj2, verts):
    obj1.nsupp = obj2.nsupp = len(verts)
    for i, v in enumerate(verts):
        obj1.suppvert[i], obj2.suppvert[i] = list(v.vert1), list(v.vert2)
        obj1.suppind[i], obj2.suppind[i] = v.index1, v.index2


def _replace_simplex(pt, obj1, obj2, idx):
    _set_supp(obj1, obj2, [pt.verts[i] for i in idx])
    _reset(pt)


def _replace_best_simplex3(pt, obj1, obj2, v1i, v2i, vai, vbi):
    v1, v2, va, vb = (pt.verts[i].vert for i in (v1i, v2i, vai, vbi))
    n1, n2 = cross3(sub3(va, v1), sub3(vb, v1)), cross3(sub3(vb, v2), sub3(va, v2))
    nn1, nn2 = dot3(n1, n1), dot3(n2, n2)
    if nn1 < MINVAL <= nn2:
        return _replace_simplex(pt, obj1, obj2, (v2i, vbi, vai))
    if nn2 < MINVAL <= nn1:
        return _replace_simplex(pt, obj1, obj2, (v1i, vai, vbi))
    p1 = lincomb(s2d(v1, va, vb), 3, [v1, va, vb])
    p2 = lincomb(s2d(v2, vb, va), 3, [v2, vb, va])
    if dot3(p2, p2) < dot3(p1, p1):
        _replace_simplex(pt, obj1, obj2, (v2i, vbi, vai))
    else:
        _replace_simplex(pt, obj1, obj2, (v1i, vai, vbi))


def _origin_on_edge(v1, v2):
    if dot3(v1, v2) < 0:
        ret, p = project_origin_line(v1, v2)
        if not ret:
            return dot3(p, p) < MINEPATOL2
    return False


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


def _fill_map(pt):
    pt.map = list(pt.faces)
    for i, f in enumerate(pt.map):
        f.index = i


def _rotmat(axis):
    n = norm3(axis)
    u1, u2, u3 = axis[0] / n, axis[1] / n, axis[2] / n
    s, c = 0.86602540378, -0.5
    return [c + u1 * u1 * (1 - c), u1 * u2 * (1 - c) - u3 * s, u1 * u3 * (1 - c) + u2 * s,
            u2 * u1 * (1 - c) + u3 * s, c + u2 * u2 * (1 - c), u2 * u3 * (1 - c) - u1 * s,
            u1 * u3 * (1 - c) - u2 * s, u2 * u3 * (1 - c) + u1 * s, c + u3 * u3 * (1 - c)]


def ray_triangle(v1, v2, v3, v4, v5, tol):
    """(1 / -1 / 0 hit sign, signed volumes)."""
    d12, d13, d14, d15 = sub3(v2, v1), sub3(v3, v1), sub3(v4, v1), sub3(v5, v1)
    det = [det3(d13, d14, d12), det3(d14, d15, d12), det3(d15, d13, d12)]
    if det[0] >= tol and det[1] >= tol and det[2] >= tol:
        return 1, det
    if det[0] <= -tol and det[1] <= -tol and det[2] <= -tol:
        return -1, det
    return 0, det


HEXA2 = ((0, 2, 3, 1, 3, 2), (0, 4, 2, 2, 4, 0), (0, 3, 4, 0, 5, 1), (1, 3, 2, 5, 0, 4), (1, 2, 4, 3, 1, 5),
         (1, 4, 3, 4, 2, 3))
HEXA2_SIMPLEX = ((2, 3), (4, 2), (3, 4), (2, 3), (4, 2), (3, 4))   # replaceBestSimplex3's (va, vb) per face


def polytope2(pt, status, obj1, obj2):
    v1i, v2i = insert_vertex(pt, obj1, obj2, 0), insert_vertex(pt, obj1, obj2, 1)
    v1, v2 = pt.verts[v1i].vert, pt.verts[v2i].vert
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
    v3i, v4i, v5i = (epa_support(pt, obj1, obj2, d, norm3(d)) for d in (d1, d2, d3))
    diff2 = dot3(diff, diff)
    tol = MINVAL * diff2 * math.sqrt(diff2)
    hit, det = ray_triangle(v1, v2, pt.verts[v3i].vert, pt.verts[v4i].vert, pt.verts[v5i].vert, tol)
    if not hit:
        vai, vbi, vci = v5i, v3i, v4i
        if det[0] <= det[1] and det[0] <= det[2]:
            vai, vbi, vci = v3i, v4i, v5i
        elif det[1] <= det[0] and det[1] <= det[2]:
            vai, vbi, vci = v4i, v5i, v3i
        va, vb, vc = pt.verts[vai].vert, pt.verts[vbi].vert, pt.verts[vci].vert
        edge, d1c = sub3(vb, va), sub3(vc, v1)
        d4 = cross3(edge, diff)
        sign = 1e-3 if dot3(d1c, diff) >= 0.5 * diff2 else -1e-3
        s = sign * norm3(edge)
        d4 = [d4[0] + s * diff[0], d4[1] + s * diff[1], d4[2] + s * diff[2]]
        v6 = pt.verts[epa_support(pt, obj1, obj2, d4, norm3(d4))]
        pt.verts.pop()
        if ray_triangle(v1, v2, v6.vert, vb, vc, tol)[0]:
            pt.verts[vai] = v6
        elif ray_triangle(v1, v2, va, v6.vert, vc, tol)[0]:
            pt.verts[vbi] = v6
        elif ray_triangle(v1, v2, va, vb, v6.vert, tol)[0]:
            pt.verts[vci] = v6
    p = [v.vert for v in pt.verts[:5]]
    pt.center = [0.2 * (p[0][i] + p[1][i] + p[2][i] + p[3][i] + p[4][i]) for i in range(3)]
    for (a, b, c, j1, j2, j3), (sa, sb) in zip(HEXA2, HEXA2_SIMPLEX):
        if attach_face(pt, a, b, c, j1, j2, j3) < MINDIST2:
            _replace_best_simplex3(pt, obj1, obj2, v1i, v2i, sa, sb)
            return polytope3(pt, status, obj1, obj2, False)
    if not ray_triangle(v1, v2, pt.verts[v3i].vert, pt.verts[v4i].vert, pt.verts[v5i].vert, 0)[0]:
        for i in range(6):
            if pt.faces[i].dist2 < MINEPATOL2:
                sa = (v3i, v5i, v4i)[i % 3]
                sb = (v4i, v3i, v5i)[i % 3]
                _replace_best_simplex3(pt, obj1, obj2, v1i, v2i, sa, sb)
                return polytope3(pt, status, obj1, obj2, False)
        return P2_NONCONVEX
    _fill_map(pt)
    return 0


def tri_affine(v1, v2, v3, p):
    _, x, y = tri_axes(v1, v2, v3)
    c = tri_areas(p, v1, v2, v3, x, y)
    m_det = c[0] + c[1] + c[2]
    return [c[0] / m_det, c[1] / m_det, c[2] / m_det]


def _tri_point_intersect(v1, v2, v3, p):
    lam = tri_affine(v1, v2, v3, p)
    if lam[0] < 0 or lam[1] < 0 or lam[2] < 0:
        return False
    pr = [v1[i] * lam[0] + v2[i] * lam[1] + v3[i] * lam[2] for i in range(3)]
    return norm3(sub3(pr, p)) < MINVAL


def same_side(p0, p1, p2, p3):
    n = cross3(sub3(p1, p0), sub3(p2, p0))
    dot1, dot2 = dot3(n, sub3(p3, p0)), dot3(n, scl3(p0, -1))
    return (dot1 > 0 and dot2 > 0) or (dot1 < 0 and dot2 < 0)


def test_tetra(p0, p1, p2, p3):
    return same_side(p0, p1, p2, p3) and same_side(p1, p2, p3, p0) and same_side(p2, p3, p0, p1) \
        and same_side(p3, p0, p1, p2)


test_tetra.__test__ = False   # not a pytest test


def _recover_hexa(idx, det):
    i1, i2, i3, i4, i5 = idx
    if det[0] > 0 and det[1] < -MINVAL and det[2] < -MINVAL:
        return [i3, i5, i4, i1, i2], True
    if det[1] > 0 and det[2] < -MINVAL and det[0] < -MINVAL:
        return [i1, i5, i4, i2, i3], True
    if det[2] > 0 and det[0] < -MINVAL and det[1] < -MINVAL:
        return [i2, i5, i4, i3, i1], True
    if det[0] <= det[1] and det[0] <= det[2]:
        return [i1, i2, i3, i4, i5], False
    if det[1] <= det[0] and det[1] <= det[2]:
        return [i2, i3, i3, i4, i5], False
    return [i3, i1, i3, i4, i5], False


def polytope3(pt, status, obj1, obj2, allow_p2):
    v1i, v2i, v3i = (insert_vertex(pt, obj1, obj2, i) for i in range(3))
    v1, v2, v3 = (pt.verts[i].vert for i in (v1i, v2i, v3i))
    n = cross3(sub3(v2, v1), sub3(v3, v1))
    n_norm = norm3(n)
    if n_norm < MINVAL:
        return P3_BAD_NORMAL
    n_neg = scl3(n, -1)
    v5i = epa_support(pt, obj1, obj2, n_neg, n_norm)
    v4i = epa_support(pt, obj1, obj2, n, n_norm)
    v4, v5 = pt.verts[v4i].vert, pt.verts[v5i].vert
    if _tri_point_intersect(v1, v2, v3, v4):
        return P3_INVALID_V4
    if _tri_point_intersect(v1, v2, v3, v5):
        return P3_INVALID_V5
    if dot3(n, sub3(v4, v1)) < MINEPATOL * n_norm or dot3(n_neg, sub3(v5, v1)) < MINEPATOL * n_norm:
        return P3_ORIGIN_ON_FACE
    idx, is_hexa = [v1i, v2i, v3i, v4i, v5i], True
    hit, det = ray_triangle(v4, v5, v1, v2, v3, 0)
    if not hit:
        idx, is_hexa = _recover_hexa(idx, det)
    p1, p2, p3, p4, p5 = (pt.verts[i].vert for i in idx)
    dists = [MAX_LIMIT] * 6
    if is_hexa:
        pt.center = [0.2 * (p1[i] + p2[i] + p3[i] + p4[i] + p5[i]) for i in range(3)]
        for f, (a, b, c, j1, j2, j3) in enumerate(((3, 0, 1, 1, 3, 2), (3, 2, 0, 2, 4, 0), (3, 1, 2, 0, 5, 1),
                                                   (4, 1, 0, 5, 0, 4), (4, 0, 2, 3, 1, 5), (4, 2, 1, 4, 2, 3))):
            dists[f] = attach_face(pt, idx[a], idx[b], idx[c], j1, j2, j3)
    else:
        pt.center = scl3(add3(add3(add3(p1, p2), p4), p5), 0.25)
        for f, (a, b, c, j1, j2, j3) in enumerate(((0, 1, 3, 1, 3, 2), (0, 4, 1, 2, 3, 0), (0, 3, 4, 0, 3, 1),
                                                   (4, 3, 1, 2, 0, 1))):
            dists[f] = attach_face(pt, idx[a], idx[b], idx[c], j1, j2, j3)
    if any(d < MINDIST3 for d in dists):
        if allow_p2:
            for a, b in ((v1i, v2i), (v2i, v3i), (v3i, v1i)):
                if _origin_on_edge(pt.verts[a].vert, pt.verts[b].vert):
                    _replace_simplex(pt, obj1, obj2, (a, b))
                    return polytope2(pt, status, obj1, obj2)
        return P3_ORIGIN_ON_FACE
    tol2 = status.tolerance * status.tolerance
    if is_hexa:
        checks = ((p4, p1, p2, p3), (p4, p3, p1, p2), (p4, p2, p3, p1), (p5, p2, p1, p3), (p5, p1, p3, p2),
                  (p5, p3, p2, p1))
    else:
        checks = ((p1, p2, p4, p5), (p1, p5, p2, p4), (p1, p4, p5, p2), (p5, p4, p2, p1))
    if any(not same_side(*c) and d >= tol2 for c, d in zip(checks, dists)):
        return P3_MISSING_ORIGIN
    _fill_map(pt)
    return 0


TETRA = ((0, 1, 2, 1, 3, 2), (0, 3, 1, 2, 3, 0), (0, 2, 3, 0, 3, 1), (3, 2, 1, 2, 0, 1))


def polytope4(pt, status, obj1, obj2):
    for i in range(4):
        insert_vertex(pt, obj1, obj2, i)
    p = [v.vert for v in pt.verts[:4]]
    pt.center = scl3(add3(add3(add3(p[0], p[1]), p[2]), p[3]), 0.25)
    dists = []
    for a, b, c, j1, j2, j3 in TETRA:
        d = attach_face(pt, a, b, c, j1, j2, j3)
        if d < MINDIST4:
            _replace_simplex(pt, obj1, obj2, (a, b, c))
            return polytope3(pt, status, obj1, obj2, True)
        dists.append(d)
    if not test_tetra(*p):
        dmin, tri = dists[0], (0, 1, 2)
        for d, t in zip(dists[1:], ((0, 3, 1), (0, 2, 3), (3, 2, 1))):
            if d < dmin:
                dmin, tri = d, t
        if dmin < MINEPATOL2:
            _replace_simplex(pt, obj1, obj2, tri)
            return polytope3(pt, status, obj1, obj2, True)
        return P4_MISSING_ORIGIN
    _fill_map(pt)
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


def _add_edge(pt, index, edge):
    pt.nedges += 1
    if pt.nedges <= pt.max_edges:
        pt.horizon.append((index, edge))
        return True
    return False


def _horizon_rec(pt, face, e):
    tol = MINEPATOL * math.sqrt(face.dist2)
    if dot3(face.v, pt.w) - face.dist2 > (tol if tol > MINVAL else MINVAL):
        verts = face.verts
        _delete_face(pt, face)
        ret = 1
        for k in (1, 2):
            i = (e + k) % 3
            adj = pt.faces[face.adj[i]]
            if adj.index > -2:
                adj_edge = _get_edge(adj, verts[(i + 1) % 3])
                r = _horizon_rec(pt, adj, adj_edge)
                if r < 0 or (not r and not _add_edge(pt, face.adj[i], adj_edge)):
                    ret = -1
        return ret
    return 0


def horizon(pt, face):
    """0 on success, -1 when the horizon outgrows its edge capacity."""
    _delete_face(pt, face)
    ret = 0
    for i in range(3):
        adj = pt.faces[face.adj[i]]
        if adj.index > -2:
            adj_edge = _get_edge(adj, face.verts[(i + 1) % 3])
            r = _horizon_rec(pt, adj, adj_edge)
            if r < 0 or (not r and not _add_edge(pt, face.adj[i], adj_edge)):
                ret = -1
    return ret


def epa_witness(pt, face):
    v1, v2, v3 = (pt.verts[i] for i in face.verts)
    lam = tri_affine(v1.vert, v2.vert, v3.vert, face.v)
    return -math.sqrt(face.dist2), lincomb(lam, 3, [v1.vert1, v2.vert1, v3.vert1]), \
        lincomb(lam, 3, [v1.vert2, v2.vert2, v3.vert2])


def _store(pt, face, lower2, upper2):
    f = pt.faces[-1]
    if lower2 <= f.dist2 <= upper2:
        f.index = len(pt.map)
        pt.map.append(f)


def epa(status, pt, obj1, obj2):
    """The polytope face closest to the origin (None without contact); witness pair and the
    face's support points (onto the objects) on success."""
    upper = upper2 = MAX_LIMIT
    face = None
    discrete = discrete_geom(obj1) and discrete_geom(obj2)
    tolerance = MINEPATOL if discrete else status.tolerance
    kmax = min(status.max_iterations, 1000)
    k = 0
    while k < kmax:
        pface = face
        lower2 = MAX_LIMIT
        for f in pt.map:
            if f.dist2 < lower2:
                face, lower2 = f, f.dist2
        if lower2 > upper2 or face is None:
            face = pface
            break
        if lower2 <= 0:
            break
        lower = math.sqrt(lower2)
        wi = epa_support(pt, obj1, obj2, face.v, lower)
        w = pt.verts[wi]
        upper_k = dot3(face.v, w.vert) / lower
        if upper_k < upper:
            upper, upper2 = upper_k, upper_k * upper_k
        if upper_k - lower < tolerance:
            if k == 0 and upper < lower - tolerance:
                face = None
                status.epa_status = NOCONTACT
            break
        if discrete and any(w.index1 == v.index1 and w.index2 == v.index2 for v in pt.verts[:-1]):
            break
        pt.w = w.vert
        if horizon(pt, face) < 0:
            face = None
            break
        if pt.nedges < 3:
            face = None
            break
        nfaces, nedges = len(pt.faces), pt.nedges
        if nedges > pt.max_faces - nfaces:
            break
        first_degenerate = False
        for i, (h_index, h_edge) in enumerate(pt.horizon):
            cur, nxt = nfaces + i, nfaces + (i + 1) % nedges
            hf = pt.faces[h_index]
            v1, v2 = hf.verts[h_edge], hf.verts[(h_edge + 1) % 3]
            hf.adj[h_edge] = cur
            prev = nfaces + nedges - 1 if i == 0 else cur - 1
            if attach_face(pt, wi, v2, v1, prev, h_index, nxt) == 0:   # degenerate: keep the current face
                if i == 0:
                    first_degenerate = True
                else:
                    pt.map = []
                break
            _store(pt, face, lower2, upper2)
        if first_degenerate:
            break
        pt.horizon, pt.nedges = [], 0
        if not pt.map or face is None:
            break
        k += 1
    status.epa_iterations = k
    if face is not None:
        status.dist[0], x1, x2 = epa_witness(pt, face)
        status.x1[0], status.x2[0], status.nx = x1, x2, 1
        _set_supp(obj1, obj2, [pt.verts[i] for i in face.verts])
    else:
        status.nx, status.dist[0] = 0, 0.0
    return face
