# Ported from MuJoCo 4.0.1, src/engine/engine_collision_gjk.c (gjk, discreteGeom, the
# signed-volume distance subalgorithm S1D/S2D/S3D, projectOriginPlane/Line, lincomb).
# Copyright 2024 DeepMind Technologies Limited. Licensed under the Apache License, Version 2.0
# (http://www.apache.org/licenses/LICENSE-2.0). Modified: translated to Python as the float64
# golden for the GPU kernels; control flow and arithmetic order kept.
"""GJK of MuJoCo's native CCD. The simplex's support points are kept on the two objects
(obj.suppvert, obj.suppind, obj.nsupp), as EPA and multi-contact read them. A penetration query
(no distance cutoff) stops at the first separating plane; a final support test decides
`separated` when the iteration stops early."""
import math
from dataclasses import dataclass, field

from .ccdobj import gjk_support
from .cvec import MAX_LIMIT, MINVAL, MINVAL2, cross3, det3, dot3, norm3, scl3, sub3

MAXCONPAIR = 50


@dataclass
class CCDStatus:
    tolerance: float
    max_iterations: int
    max_contacts: int
    dist_cutoff: float
    dist: list = field(default_factory=lambda: [0.0])   # per witness pair
    x1: list = field(default_factory=list)              # witness points on geom 1
    x2: list = field(default_factory=list)
    nx: int = 0
    gjk_iterations: int = 0
    epa_iterations: int = 0
    epa_status: int = -1
    separated: int = 0


def discrete_geom(obj):
    if obj.margin != 0:
        return False
    if obj.support_kind in ('point', 'line'):
        return True
    return obj.geom_type in (1, 6, 7)   # hfield, box, mesh


def lincomb(coef, n, vs):
    if n == 0:
        return [0.0, 0.0, 0.0]
    out = [coef[0] * vs[0][0], coef[0] * vs[0][1], coef[0] * vs[0][2]]
    for i in range(1, n):
        out = [out[0] + coef[i] * vs[i][0], out[1] + coef[i] * vs[i][1], out[2] + coef[i] * vs[i][2]]
    return out


def gjk(status, obj1, obj2):
    get_dist = status.dist_cutoff > 0
    simplex = [None] * 4
    s1, s2, i1, i2 = obj1.suppvert, obj2.suppvert, obj1.suppind, obj2.suppind
    n, k, kmax = 0, 0, status.max_iterations
    lam = [0.0] * 4
    tol2 = status.tolerance * status.tolerance
    status.separated = 0
    obj1.nsupp = obj2.nsupp = 0
    discrete = discrete_geom(obj1) and discrete_geom(obj2)
    epsilon = 0.0 if discrete else 0.5 * tol2
    min_norm = MINVAL if (discrete or get_dist) else status.tolerance
    x_k = sub3(status.x1[0], status.x2[0])
    x_norm = norm3(x_k)
    if x_norm < MINVAL:
        x_k, x_norm = [1.0, 0.0, 0.0], 1.0
    while k < kmax:
        v = gjk_support(obj1, obj2, x_k, x_norm)
        simplex[n], s1[n], s2[n], i1[n], i2[n] = v.vert, v.vert1, v.vert2, v.index1, v.index2
        s_k = simplex[n]
        lower = dot3(x_k, s_k)
        if not get_dist:
            if lower > 0:
                status.separated, status.gjk_iterations, status.nx, status.dist[0] = 1, k, 0, MAX_LIMIT
                return
        elif lower > 0:
            status.separated = 1
            if status.dist_cutoff < MAX_LIMIT and lower >= status.dist_cutoff * x_norm:
                status.gjk_iterations, status.nx, status.dist[0] = k, 0, MAX_LIMIT
                return
        if k > 0 and dot3(x_k, sub3(x_k, s_k)) < epsilon:
            break
        lam = subdistance(n + 1, simplex)
        n = 0
        for i in range(4):
            if not lam[i]:
                continue
            if n != i:
                simplex[n], s1[n], s2[n], i1[n], i2[n] = simplex[i], s1[i], s2[i], i1[i], i2[i]
            lam[n] = lam[i]
            n += 1
        if n < 1:
            status.gjk_iterations, status.nx, status.dist[0], status.separated = k, 0, MAX_LIMIT, 1
            return
        if n == 4:
            if not status.separated:
                x_norm = 0.0
            break
        fallback, x_next = 1, None
        if n == 3:
            fallback, x_next = project_origin_plane(simplex[0], simplex[1], simplex[2])
        elif n == 2:
            fallback, x_next = project_origin_line(simplex[0], simplex[1])
        if fallback:
            x_next = lincomb(lam, n, simplex)
        x_next_norm = norm3(x_next)
        tol = min_norm if n > 1 else MINVAL
        if x_next_norm < tol or (k > 0 and abs(x_next_norm - x_norm) < MINVAL):
            x_k, x_norm = x_next, x_next_norm
            break
        x_k, x_norm = x_next, x_next_norm
        k += 1
    if n > 0:
        status.x1[0], status.x2[0] = lincomb(lam, n, s1), lincomb(lam, n, s2)
    if not status.separated and n < 4 and x_norm >= MINVAL:
        if dot3(x_k, gjk_support(obj1, obj2, x_k, x_norm).vert) > 0:
            status.separated = 1
    status.nx, status.gjk_iterations = 1, k
    obj1.nsupp = obj2.nsupp = n
    status.dist[0] = x_norm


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
    nv, nn = dot3(n, v3), dot3(n, n)
    if nn == 0:
        return 1, None
    return 0, scl3(n, nv / nn)


def project_origin_line(v1, v2):
    diff = sub3(v2, v1)
    dd = dot3(diff, diff)
    if dd < MINVAL2:
        return 1, None
    scl = -(dot3(v2, diff) / dd)
    return 0, [v2[0] + scl * diff[0], v2[1] + scl * diff[1], v2[2] + scl * diff[2]]


def _same_sign(a, b):
    return 1 if (a > 0 and b > 0) else (-1 if (a < 0 and b < 0) else 0)


def s1d(s1, s2):
    ret, p = project_origin_line(s1, s2)
    if ret:
        return [0.0, 1.0]
    mu_max, index = s1[0] - s2[0], 0
    for i in (1, 2):
        mu = s1[i] - s2[i]
        if abs(mu) >= abs(mu_max):
            mu_max, index = mu, i
    c1, c2 = p[index] - s2[index], s1[index] - p[index]
    comp1, comp2 = _same_sign(mu_max, c1), _same_sign(mu_max, c2)
    if comp1 and comp2:
        return [c1 / mu_max, c2 / mu_max]
    return [1.0, 0.0] if comp1 else [0.0, 1.0]


def tri_axes(s1, s2, s3):
    """(M_max, x, y): the largest minor of the 2-simplex and the two kept axes (S2D)."""
    d21, d31 = sub3(s2, s1), sub3(s3, s1)
    m14 = d21[1] * d31[2] - d21[2] * d31[1]
    m24 = d21[0] * d31[2] - d21[2] * d31[0]
    m34 = d21[0] * d31[1] - d21[1] * d31[0]
    mu1, mu2, mu3 = abs(m14), abs(m24), abs(m34)
    if mu1 >= mu2 and mu1 >= mu3:
        return m14, 1, 2
    if mu2 >= mu3:
        return m24, 0, 2
    return m34, 0, 1


def tri_areas(p, s1, s2, s3, x, y):
    d1, d2, d3 = (s1[x] - p[x], s1[y] - p[y]), (s2[x] - p[x], s2[y] - p[y]), (s3[x] - p[x], s3[y] - p[y])
    return d2[0] * d3[1] - d3[0] * d2[1], d3[0] * d1[1] - d1[0] * d3[1], d1[0] * d2[1] - d2[0] * d1[1]


def s2d(s1, s2, s3):
    comp = [0, 0, 0]
    ret, p = project_origin_plane(s1, s2, s3)
    if not ret:
        m, x, y = tri_axes(s1, s2, s3)
        c = tri_areas(p, s1, s2, s3, x, y)
        comp = [_same_sign(m, ci) for ci in c]
        if all(comp):
            m_det = c[0] + c[1] + c[2]
            return [c[0] / m_det, c[1] / m_det, c[2] / m_det]
    lam, dmin = [0.0, 0.0, 0.0], MAX_LIMIT
    for k, (a, b, idx) in enumerate(((s2, s3, (1, 2)), (s1, s3, (0, 2)), (s1, s2, (0, 1)))):
        if comp[k]:
            continue
        sub = s1d(a, b)
        xv = lincomb(sub, 2, [a, b])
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
        xv = lincomb(sub, 3, [pts[i] for i in idx])
        d = dot3(xv, xv)
        if k == 0 or d < dmin:
            lam = [0.0] * 4
            for i, w in zip(idx, sub):
                lam[i] = w
            dmin = d
    return lam


def subdistance(n, simplex):
    if n == 4:
        return s3d(*simplex)
    if n == 3:
        return s2d(*simplex[:3]) + [0.0]
    if n == 2:
        return s1d(simplex[0], simplex[1]) + [0.0, 0.0]
    return [1.0, 0.0, 0.0, 0.0]
