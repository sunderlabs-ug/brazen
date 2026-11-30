# Ported from MuJoCo Warp 3.10 (mujoco/mjx/third_party/mujoco_warp/_src/collision_gjk.py: support,
# gjk, _S3D, _inflate, _tri_affine_coord, gjk_phase). Copyright 2025 The Newton Developers.
# Licensed under the Apache License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0).
# Modified: translated to Python as the float64 golden for the Metal heightfield kernel; control flow
# and arithmetic order kept.
"""MuJoCo Warp's GJK for a heightfield prism against a sphere or capsule. It differs from MuJoCo
C's (gjk_c.py) in its stopping tests (a separation certificate before the Frank-Wolfe gap, a
stalled-norm test, no gjkIntersect), in its witness points when it stops at once (the initial
centres), in S3D (no stale coordinate), and in `inflate`: when the GJK simplex mixes support points
of the prism's bottom and top (the geom lies beside the prism, not above it) the contact becomes
the vertical drop from the prism's top triangle to the geom's lowest point, always penetrating."""
from dataclasses import dataclass, field

import numpy as np

from .gjk_c import s1d, s2d

FLOAT_MIN, FLOAT_MAX, MINVAL = -1e30, 1e30, 1e-15
SPHERE, CAPSULE, HFIELD = 2, 3, 1


@dataclass
class WGeom:
    kind: int
    pos: np.ndarray
    rot: np.ndarray = field(default_factory=lambda: np.eye(3))
    size: np.ndarray = field(default_factory=lambda: np.zeros(3))
    margin: float = 0.0
    prism: np.ndarray = None   # (6, 3) for HFIELD


def support(g, d):
    """(point, vertex_index): Warp's support; for a prism the vertex index only says whether the
    direction pointed down (-2) or not (-3)."""
    if g.kind == SPHERE:
        return g.pos + (g.size[0] + 0.5 * g.margin) * d, -1
    if g.kind == HFIELD:
        best, p = FLOAT_MIN, np.zeros(3)
        for v in g.prism:
            t = v @ d
            if t > best:
                best, p = t, v.copy()
        idx = -2 if d[2] < 0 else -3
    else:   # capsule
        ld = g.rot.T @ d
        res = ld * g.size[0]
        res[2] += (-1.0 if ld[2] < 0 else 1.0) * g.size[1]
        p, idx = g.rot @ res + g.pos, -1
    if g.margin > 0:
        p = p + d * (0.5 * g.margin)
    return p, idx


def s3d(s1, s2, s3, s4):
    c = [-np.dot(s2, np.cross(s3, s4)), np.dot(s1, np.cross(s3, s4)), -np.dot(s1, np.cross(s2, s4)),
         np.dot(s1, np.cross(s2, s3))]
    m = c[0] + c[1] + c[2] + c[3]
    same = [(1 if (m > 0 and ci > 0) else (-1 if (m < 0 and ci < 0) else 0)) for ci in c]
    if all(same):
        return [ci / m for ci in c]
    pts, lam, dmin = (s1, s2, s3, s4), [0.0] * 4, FLOAT_MAX
    first = True
    for k in range(4):
        if same[k]:
            continue
        idx = [i for i in range(4) if i != k]
        sub = s2d(*(list(pts[i]) for i in idx))
        x = sum(w * pts[i] for w, i in zip(sub, idx))
        dd = x @ x
        if first or dd < dmin:
            lam = [0.0] * 4
            for i, w in zip(idx, sub):
                lam[i] = w
            dmin = dd
        first = False
    return lam


def _subdistance(n, s):
    if n == 4:
        return s3d(*s[:4])
    if n == 3:
        return list(s2d(*(list(v) for v in s[:3]))) + [0.0]
    if n == 2:
        return list(s1d(list(s[0]), list(s[1]))) + [0.0, 0.0]
    return [1.0, 0.0, 0.0, 0.0]


@dataclass
class GJKResult:
    dist: float = 0.0
    x1: np.ndarray = field(default_factory=lambda: np.zeros(3))
    x2: np.ndarray = field(default_factory=lambda: np.zeros(3))
    dim: int = 0
    index1: list = field(default_factory=lambda: [0, 0, 0, 0])


def gjk(tol, iterations, g1, g2, x1_0, x2_0, cutoff, discrete=False):
    cutoff2, tol2 = cutoff * cutoff, tol * tol
    eps = 0.0 if discrete else 0.5 * tol2
    S, S1, S2, I1 = [np.zeros(3)] * 4, [np.zeros(3)] * 4, [np.zeros(3)] * 4, [0, 0, 0, 0]
    n, coords = 0, [0.0] * 4
    x_k, xnorm_old = x1_0 - x2_0, FLOAT_MAX
    for _ in range(iterations):
        xnorm = x_k @ x_k
        if xnorm < tol2 or abs(xnorm_old - xnorm) < tol2:
            break
        xnorm_old = xnorm
        dn = x_k / np.sqrt(xnorm)
        S1[n], I1[n] = support(g1, -dn)
        S2[n], _ = support(g2, dn)
        S[n] = S1[n] - S2[n]
        if cutoff == 0.0:
            if x_k @ S[n] > 0:
                return GJKResult(dist=FLOAT_MAX)
        elif cutoff < FLOAT_MAX:
            vs = x_k @ S[n]
            if vs > 0 and vs * vs / xnorm >= cutoff2:
                return GJKResult(dist=FLOAT_MAX)
        if x_k @ (x_k - S[n]) < eps:
            break
        coords = _subdistance(n + 1, S)
        n = 0
        for i in range(4):
            if coords[i] == 0.0:
                continue
            S[n], S1[n], S2[n], I1[n], coords[n] = S[i], S1[i], S2[i], I1[i], coords[i]
            n += 1
        if n < 1:
            break
        x_next = sum(coords[i] * S[i] for i in range(n))
        if np.all(np.abs(x_next - x_k) < MINVAL):
            break
        x_k = x_next
        if n == 4:
            break
    r = GJKResult(dim=n, index1=list(I1))
    r.x1 = x1_0.copy() if n == 0 else sum(coords[i] * S1[i] for i in range(n))
    r.x2 = x2_0.copy() if n == 0 else sum(coords[i] * S2[i] for i in range(n))
    r.dist = float(np.sqrt(x_k @ x_k))
    return r


def tri_affine(v1, v2, v3, p):
    m14 = v2[1] * v3[2] - v2[2] * v3[1] - v1[1] * v3[2] + v1[2] * v3[1] + v1[1] * v2[2] - v1[2] * v2[1]
    m24 = v2[0] * v3[2] - v2[2] * v3[0] - v1[0] * v3[2] + v1[2] * v3[0] + v1[0] * v2[2] - v1[2] * v2[0]
    m34 = v2[0] * v3[1] - v2[1] * v3[0] - v1[0] * v3[1] + v1[1] * v3[0] + v1[0] * v2[1] - v1[1] * v2[0]
    mu1, mu2, mu3 = abs(m14), abs(m24), abs(m34)
    if mu1 >= mu2 and mu1 >= mu3:
        mm, x, y = m14, 1, 2
    elif mu2 >= mu3:
        mm, x, y = m24, 0, 2
    else:
        mm, x, y = m34, 0, 1
    c31 = p[x] * v2[y] + p[y] * v3[x] + v2[x] * v3[y] - p[x] * v3[y] - p[y] * v2[x] - v3[x] * v2[y]
    c32 = p[x] * v3[y] + p[y] * v1[x] + v3[x] * v1[y] - p[x] * v1[y] - p[y] * v3[x] - v1[x] * v3[y]
    c33 = p[x] * v1[y] + p[y] * v2[x] + v1[x] * v2[y] - p[x] * v2[y] - p[y] * v1[x] - v2[x] * v1[y]
    return np.array([c31 / mm, c32 / mm, c33 / mm])


def inflate(r, g1, g2, margin1, margin2):
    """(dist, x1, x2) of a shallow contact; the heightfield's side case is a vertical drop."""
    if g1.kind == HFIELD and any(r.index1[i] != r.index1[0] for i in range(r.dim)):
        n = np.array([0.0, 0.0, 1.0])
        x2 = support(g2, r.x2)[0] - margin2 * n
        a, b, c = g1.prism[3], g1.prism[4], g1.prism[5]
        w = tri_affine(a, b, c, x2)
        if w[0] > 0 and w[1] > 0 and w[2] > 0:
            x1 = w[0] * a + w[1] * b + w[2] * c
        else:
            p = c
            p = b if w[1] > 0 else p
            p = a if w[0] > 0 else p
            x1 = x2 - ((x2 - p) @ n) * n
        return -float(np.linalg.norm(x1 - x2)), x1, x2
    d = r.x2 - r.x1
    ln = np.linalg.norm(d)
    n = d / ln if ln > 0 else np.zeros(3)
    x1, x2 = r.x1.copy(), r.x2.copy()
    if margin1 > 0:
        x1 = x1 + margin1 * n
    if margin2 > 0:
        x2 = x2 - margin2 * n
    return r.dist - (margin1 + margin2), x1, x2
