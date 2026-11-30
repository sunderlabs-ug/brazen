# Ported from MuJoCo 3.10.0, src/engine/engine_collision_gjk.c (gjk, gjkIntersect and the
# signed-volume distance subalgorithm S1D/S2D/S3D). Copyright 2024 DeepMind Technologies
# Limited. Licensed under the Apache License, Version 2.0
# (http://www.apache.org/licenses/LICENSE-2.0). Modified: translated to Python as the float64
# golden for the GPU kernels; control flow and arithmetic order kept.
"""GJK of MuJoCo's native CCD. Without a distance cutoff (penetration queries) it stops as
soon as a separating plane is found, and once a triangle simplex exists it switches to
gjkIntersect, which walks a tetrahedron towards the origin by signed face distances."""
import math
from dataclasses import dataclass, field

from .ccdobj import gjk_support, support
from .cvec import MAX_LIMIT, MAXVAL2, MINVAL, MINVAL2, cross3, det3, dot3, lincomb, scl3, sub3


@dataclass
class CCDStatus:
    tolerance: float
    max_iterations: int
    max_contacts: int
    dist_cutoff: float
    dist: float = 0.0
    x1: list = field(default_factory=list)    # witness points on geom 1
    x2: list = field(default_factory=list)
    nx: int = 0
    gjk_iterations: int = 0
    epa_iterations: int = 0
    epa_status: int = 0
    simplex: list = field(default_factory=lambda: [None] * 4)
    nsimplex: int = 0


def discrete_geoms(obj1, obj2):
    if obj1.margin != 0 or obj2.margin != 0:
        return False
    return obj1.geom_type in (6, 7) and obj2.geom_type in (6, 7)


def gjk(status, obj1, obj2):
    get_dist = status.dist_cutoff > 0
    backup_gjk = not get_dist
    simplex = status.simplex
    n, k, kmax = 0, 0, status.max_iterations
    lam = [1.0, 0.0, 0.0, 0.0]
    cutoff2 = status.dist_cutoff * status.dist_cutoff
    tol2 = status.tolerance * status.tolerance
    discrete = discrete_geoms(obj1, obj2)
    epsilon = 0.0 if discrete else 0.5 * tol2
    min_norm2 = MINVAL2 if discrete else tol2
    x_k = sub3(status.x1[0], status.x2[0])
    x_norm = 0.0
    while k < kmax:
        x_norm = dot3(x_k, x_k)
        if x_norm < min_norm2:
            break
        x_norm = math.sqrt(x_norm)
        simplex[n] = gjk_support(obj1, obj2, x_k, x_norm)
        s_k = simplex[n].vert
        if dot3(x_k, sub3(x_k, s_k)) < epsilon:
            if not k:
                n = 1
            break
        if not get_dist:
            if dot3(x_k, s_k) > 0:
                status.gjk_iterations, status.nsimplex, status.nx, status.dist = k, 0, 0, MAX_LIMIT
                return
        elif status.dist_cutoff < MAX_LIMIT:
            vs, vv = dot3(x_k, s_k), dot3(x_k, x_k)
            if dot3(x_k, s_k) > 0 and (vs * vs / vv) >= cutoff2:
                status.gjk_iterations, status.nsimplex, status.nx, status.dist = k, 0, 0, MAX_LIMIT
                return
        if n == 3 and backup_gjk:
            status.gjk_iterations = k
            ret = gjk_intersect(status, obj1, obj2)
            if ret != -1:
                status.nx = 0
                status.dist = 0.0 if ret > 0 else MAX_LIMIT
                return
            k = status.gjk_iterations
            backup_gjk = False
        lam = subdistance(n + 1, simplex)
        n = 0
        for i in range(4):
            if not lam[i]:
                continue
            simplex[n] = simplex[i]
            lam[n] = lam[i]
            n += 1
        if n < 1:
            status.gjk_iterations, status.nsimplex, status.nx, status.dist = k, 0, 0, MAX_LIMIT
            return
        x_next = lincomb(lam, [s.vert for s in simplex[:n]])
        if all(abs(x_next[i] - x_k[i]) < MINVAL for i in range(3)):
            break
        x_k = x_next
        if n == 4:
            x_norm = 0.0
            break
        k += 1
    if n:   # C's lincomb leaves the witness points (the centres) as they are for n = 0
        status.x1 = [lincomb(lam, [s.vert1 for s in simplex[:n]])] + status.x1[1:]
        status.x2 = [lincomb(lam, [s.vert2 for s in simplex[:n]])] + status.x2[1:]
    status.nx, status.gjk_iterations, status.nsimplex, status.dist = 1, k, n, x_norm


def _signed_distance(v1, v2, v3):
    """(signed distance of the face plane to the origin, unit normal) or (MAX_LIMIT, None)."""
    normal = cross3(sub3(v3.vert, v1.vert), sub3(v2.vert, v1.vert))
    norm2 = dot3(normal, normal)
    if MINVAL2 < norm2 < MAXVAL2:
        normal = scl3(normal, 1 / math.sqrt(norm2))
        return dot3(normal, v1.vert), normal
    return MAX_LIMIT, normal


def gjk_intersect(status, obj1, obj2):
    """1 if the objects are in contact, 0 if not, -1 if inconclusive."""
    simplex = list(status.simplex)
    s = [0, 1, 2, 3]
    k, kmax = status.gjk_iterations, status.max_iterations
    while k < kmax:
        d0, n0 = _signed_distance(simplex[s[2]], simplex[s[1]], simplex[s[3]])
        d1, n1 = _signed_distance(simplex[s[0]], simplex[s[2]], simplex[s[3]])
        d2, n2 = _signed_distance(simplex[s[1]], simplex[s[0]], simplex[s[3]])
        d3, n3 = _signed_distance(simplex[s[0]], simplex[s[1]], simplex[s[2]])
        dist, normals = [d0, d1, d2, d3], [n0, n1, n2, n3]
        if not d3 or not d2 or not d1 or not d0:
            status.gjk_iterations = k
            return -1
        i = 0 if d0 < d1 else 1
        j = 2 if d2 < d3 else 3
        index = i if dist[i] < dist[j] else j
        if dist[index] > 0:
            status.nsimplex = 4
            status.simplex = [simplex[s[0]], simplex[s[1]], simplex[s[2]], simplex[s[3]]]
            status.gjk_iterations = k
            return 1
        nrm = normals[index]
        simplex[s[index]] = support(obj1, obj2, nrm, [-nrm[0], -nrm[1], -nrm[2]])
        if dot3(nrm, simplex[s[index]].vert) < 0:
            status.nsimplex = 0
            status.gjk_iterations = k
            return 0
        i, j = (index + 1) & 3, (index + 2) & 3
        s[i], s[j] = s[j], s[i]
        k += 1
    status.gjk_iterations = k
    return -1


def project_origin_plane(v1, v2, v3):
    """(1, None) if degenerate, else (0, projection of the origin onto the plane)."""
    d21, d31, d32 = sub3(v2, v1), sub3(v3, v1), sub3(v3, v2)
    for n, v in ((cross3(d32, d21), v2), (cross3(d21, d31), v1)):
        nv, nn = dot3(n, v), dot3(n, n)
        if nn == 0:
            return 1, None
        if nv != 0 and nn > MINVAL:
            return 0, scl3(n, nv / nn)
    n = cross3(d31, d32)
    return 0, scl3(n, dot3(n, v3) / dot3(n, n))


def _same_sign(a, b):
    return 1 if (a > 0 and b > 0) else (-1 if (a < 0 and b < 0) else 0)


def s1d(s1, s2):
    diff = sub3(s2, s1)
    scl = -(dot3(s2, diff) / dot3(diff, diff))
    p = [s2[0] + scl * diff[0], s2[1] + scl * diff[1], s2[2] + scl * diff[2]]
    mu_max, index = s1[0] - s2[0], 0
    for i in (1, 2):
        mu = s1[i] - s2[i]
        if abs(mu) >= abs(mu_max):
            mu_max, index = mu, i
    c1, c2 = p[index] - s2[index], s1[index] - p[index]
    same = _same_sign(mu_max, c1) and _same_sign(mu_max, c2)
    return [c1 / mu_max if same else 0.0, c2 / mu_max if same else 1.0]


def tri_minors(s1, s2, s3):
    """(M_max, x, y): the largest minor of the 2-simplex and the two kept axes (S2D)."""
    m14 = s2[1] * s3[2] - s2[2] * s3[1] - s1[1] * s3[2] + s1[2] * s3[1] + s1[1] * s2[2] - s1[2] * s2[1]
    m24 = s2[0] * s3[2] - s2[2] * s3[0] - s1[0] * s3[2] + s1[2] * s3[0] + s1[0] * s2[2] - s1[2] * s2[0]
    m34 = s2[0] * s3[1] - s2[1] * s3[0] - s1[0] * s3[1] + s1[1] * s3[0] + s1[0] * s2[1] - s1[1] * s2[0]
    mu1, mu2, mu3 = abs(m14), abs(m24), abs(m34)
    if mu1 >= mu2 and mu1 >= mu3:
        return m14, 1, 2
    if mu2 >= mu3:
        return m24, 0, 2
    return m34, 0, 1


def tri_areas(p, s1, s2, s3, x, y):
    c31 = p[x] * s2[y] + p[y] * s3[x] + s2[x] * s3[y] - p[x] * s3[y] - p[y] * s2[x] - s3[x] * s2[y]
    c32 = p[x] * s3[y] + p[y] * s1[x] + s3[x] * s1[y] - p[x] * s1[y] - p[y] * s3[x] - s1[x] * s3[y]
    c33 = p[x] * s1[y] + p[y] * s2[x] + s1[x] * s2[y] - p[x] * s2[y] - p[y] * s1[x] - s2[x] * s1[y]
    return c31, c32, c33


def s2d(s1, s2, s3):
    ret, p = project_origin_plane(s1, s2, s3)
    if ret:
        return s1d(s1, s2) + [0.0]
    m, x, y = tri_minors(s1, s2, s3)
    c = tri_areas(p, s1, s2, s3, x, y)
    comp = [_same_sign(m, ci) for ci in c]
    if all(comp):
        return [c[0] / m, c[1] / m, c[2] / m]
    lam, dmin = [0.0, 0.0, 0.0], MAX_LIMIT
    for k, (a, b, idx) in enumerate(((s2, s3, (1, 2)), (s1, s3, (0, 2)), (s1, s2, (0, 1)))):
        if comp[k]:
            continue
        sub = s1d(a, b)
        xv = lincomb(sub, [a, b])
        d = dot3(xv, xv)
        if k == 0 or d < dmin:
            lam = [0.0, 0.0, 0.0]
            lam[idx[0]], lam[idx[1]] = sub
            dmin = d
    return lam


def s3d(s1, s2, s3, s4):
    c = [-det3(s2, s3, s4), det3(s1, s3, s4), -det3(s1, s2, s4), det3(s1, s2, s3)]
    m = c[0] + c[1] + c[2] + c[3]
    comp = [_same_sign(m, ci) for ci in c]
    if all(comp):
        return [c[0] / m, c[1] / m, c[2] / m, c[3] / m]
    pts = (s1, s2, s3, s4)
    lam, dmin = [0.0] * 4, MAX_LIMIT
    for k in range(4):
        if comp[k]:
            continue
        idx = [i for i in range(4) if i != k]
        sub = s2d(*(pts[i] for i in idx))
        xv = lincomb(sub, [pts[i] for i in idx])
        d = dot3(xv, xv)
        if k == 0 or d < dmin:
            if k < 3:
                lam = [0.0] * 4
            for i, w in zip(idx, sub):   # as in C, the last face keeps lambda[3] of an earlier one
                lam[i] = w
            dmin = d
    return lam


def subdistance(n, simplex):
    if n == 4:
        return s3d(*(v.vert for v in simplex))
    if n == 3:
        return s2d(*(v.vert for v in simplex[:3])) + [0.0]
    if n == 2:
        return s1d(simplex[0].vert, simplex[1].vert) + [0.0, 0.0]
    return [1.0, 0.0, 0.0, 0.0]
