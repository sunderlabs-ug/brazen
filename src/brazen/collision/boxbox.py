# Ported from MuJoCo 4.0.1, src/engine/engine_collision_box.c (mjraw_BoxBox, clipHalfPlane,
# mjc_BoxBox). Copyright 2021 DeepMind Technologies Limited. Licensed under the Apache License,
# Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0). Modified: translated to Python as the
# float64 golden for the GPU kernels; control flow and arithmetic order kept.
"""MuJoCo's box-box collider (the separating-axis rewrite of MuJoCo 3.12). Stage 1: the axis
of maximum separation among 3 + 3 face normals and 9 edge crosses, faces preferred on near-ties.
Stage 2: an edge axis gives one contact at the midpoint of the closest points of the supporting
edges; a face axis clips the incident face against the reference face's sides and keeps every
vertex within the margin band (at most 8). Contacts are (dist, pos, normal)."""
import math

MINVAL, MAXVAL = 1e-15, 1e10
SEPEPS, PAREPS, SGNEPS, DUPEPS, EDGEBIAS, MAXVERT = 1e-13, 1e-16, 1e-9, 1e-14, 1e-6, 12
CORNERS = ((1, 1), (-1, 1), (-1, -1), (1, -1))


def _clip(x, lo, hi):
    return lo if x < lo else (hi if x > hi else x)


def _mat_t_vec(m, v):
    return [m[0][0] * v[0] + m[1][0] * v[1] + m[2][0] * v[2], m[0][1] * v[0] + m[1][1] * v[1] + m[2][1] * v[2],
            m[0][2] * v[0] + m[1][2] * v[1] + m[2][2] * v[2]]


def _mat_vec(m, v):
    return [m[i][0] * v[0] + m[i][1] * v[1] + m[i][2] * v[2] for i in range(3)]


def _clip_half_plane(poly, coord, sign, limit):
    d = [sign * p[coord] - limit for p in poly]
    if all(x <= 0 for x in d):
        return poly
    out, n = [], len(poly)
    for k in range(n):
        p, k1 = poly[k], (0 if k + 1 == n else k + 1)
        dp, dq = d[k], d[k1]
        if dp <= 0 and len(out) < MAXVERT:
            out.append(list(p))
        if ((dp < 0 < dq) or (dp > 0 > dq)) and len(out) < MAXVERT:
            q, t = poly[k1], dp / (dp - dq)
            out.append([p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1]), p[2] + t * (q[2] - p[2])])
    return out


def _edge_axis(rot, i, j):
    i1, i2 = (i + 1) % 3, (i + 2) % 3
    axis = [0.0, 0.0, 0.0]
    axis[i1], axis[i2] = -rot[i2][j], rot[i1][j]
    n = math.sqrt(axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2])
    if n < MINVAL:
        return [1.0, 0.0, 0.0]
    return [axis[0] / n, axis[1] / n, axis[2] / n]


def box_box(pos1, mat1, size1, pos2, mat2, size2, margin):
    """mjraw_BoxBox: [(dist, pos, normal)]; mat as 3x3 arrays (rows), normal from box 1 to 2."""
    m1 = [[float(x) for x in r] for r in mat1]
    m2 = [[float(x) for x in r] for r in mat2]
    s1, s2 = [float(x) for x in size1], [float(x) for x in size2]
    p1, p2 = [float(x) for x in pos1], [float(x) for x in pos2]
    pos21 = _mat_t_vec(m1, [p2[k] - p1[k] for k in range(3)])
    pos12 = _mat_t_vec(m2, [p1[k] - p2[k] for k in range(3)])
    rot = [[m1[0][r] * m2[0][c] + m1[1][r] * m2[1][c] + m1[2][r] * m2[2][c] for c in range(3)] for r in range(3)]
    ra = [[abs(x) for x in r] for r in rot]
    septol = margin + SEPEPS * (s1[0] + s1[1] + s1[2] + s2[0] + s2[1] + s2[2])
    sep_best, code = -MAXVAL, -1
    for i in range(3):
        sep = abs(pos21[i]) - s1[i] - (ra[i][0] * s2[0] + ra[i][1] * s2[1] + ra[i][2] * s2[2])
        if sep > septol:
            return []
        if sep > sep_best:
            sep_best, code = sep, i
    for j in range(3):
        sep = abs(pos12[j]) - s2[j] - (ra[0][j] * s1[0] + ra[1][j] * s1[1] + ra[2][j] * s1[2])
        if sep > septol:
            return []
        if sep > sep_best:
            sep_best, code = sep, 3 + j
    sep_face, code_face = sep_best, code
    for i in range(3):
        for j in range(3):
            i1, i2 = (i + 1) % 3, (i + 2) % 3
            ax1, ax2 = -rot[i2][j], rot[i1][j]
            norm2 = ax1 * ax1 + ax2 * ax2
            if norm2 < PAREPS:
                continue
            inv = 1 / math.sqrt(norm2)
            ax1, ax2 = ax1 * inv, ax2 * inv
            radius1 = s1[i1] * abs(ax1) + s1[i2] * abs(ax2)
            j1, j2 = (j + 1) % 3, (j + 2) % 3
            a2_1 = ax1 * rot[i1][j1] + ax2 * rot[i2][j1]
            a2_2 = ax1 * rot[i1][j2] + ax2 * rot[i2][j2]
            radius2 = s2[j1] * abs(a2_1) + s2[j2] * abs(a2_2)
            sep = abs(ax1 * pos21[i1] + ax2 * pos21[i2]) - radius1 - radius2
            if sep > septol:
                return []
            if sep - EDGEBIAS * abs(sep) > sep_best and sep > sep_face:
                sep_best, code = sep, 6 + 3 * i + j
    if code < 0:
        return []
    if code >= 6:
        axis = _edge_axis(rot, (code - 6) // 3, (code - 6) % 3)
        if code_face < 3:
            face_dot = abs(axis[code_face])
        else:
            f = code_face - 3
            face_dot = abs(axis[0] * rot[0][f] + axis[1] * rot[1][f] + axis[2] * rot[2][f])
        if face_dot > 0.99 and sep_best < sep_face + 0.05 * abs(sep_face) + MINVAL:
            code, sep_best = code_face, sep_face
    if code >= 6:
        return _edge_contact(code, rot, pos21, m1, p1, s1, s2, septol)
    return _face_contacts(code, rot, pos21, pos12, m1, m2, p1, p2, s1, s2, margin)


def _edge_contact(code, rot, pos21, m1, p1, s1, s2, septol):
    i, j = (code - 6) // 3, (code - 6) % 3
    i1, i2, j1, j2 = (i + 1) % 3, (i + 2) % 3, (j + 1) % 3, (j + 2) % 3
    axis = _edge_axis(rot, i, j)
    if axis[0] * pos21[0] + axis[1] * pos21[1] + axis[2] * pos21[2] < 0:
        axis = [-axis[0], -axis[1], -axis[2]]
    a2 = [axis[0] * rot[0][c] + axis[1] * rot[1][c] + axis[2] * rot[2][c] for c in range(3)]
    amb1 = i1 if abs(axis[i1]) < SGNEPS else (i2 if abs(axis[i2]) < SGNEPS else -1)
    amb2 = j1 if abs(a2[j1]) < SGNEPS else (j2 if abs(a2[j2]) < SGNEPS else -1)
    d2 = [rot[0][j], rot[1][j], rot[2][j]]
    b = d2[i]
    denom = 1 - b * b
    best, w1, w2 = MAXVAL, None, None
    for v1 in range(2 if amb1 >= 0 else 1):
        for v2 in range(2 if amb2 >= 0 else 1):
            c1 = [0.0, 0.0, 0.0]
            c1[i1] = s1[i1] if axis[i1] >= 0 else -s1[i1]
            c1[i2] = s1[i2] if axis[i2] >= 0 else -s1[i2]
            if amb1 >= 0 and v1:
                c1[amb1] = -c1[amb1]
            cc = [0.0, 0.0, 0.0]
            cc[j1] = -s2[j1] if a2[j1] >= 0 else s2[j1]
            cc[j2] = -s2[j2] if a2[j2] >= 0 else s2[j2]
            if amb2 >= 0 and v2:
                cc[amb2] = -cc[amb2]
            c2 = _mat_vec(rot, cc)
            c2 = [c2[k] + pos21[k] for k in range(3)]
            e = [c2[k] - c1[k] for k in range(3)]
            d1e, d2e = e[i], d2[0] * e[0] + d2[1] * e[1] + d2[2] * e[2]
            s = 0.0 if denom < MINVAL else (d1e - b * d2e) / denom
            s = _clip(s, -s1[i], s1[i])
            t = _clip(b * s - d2e, -s2[j], s2[j])
            s = _clip(d1e + b * t, -s1[i], s1[i])
            q1 = list(c1)
            q1[i] += s
            q2 = [c2[k] + d2[k] * t for k in range(3)]
            g = [q2[k] - q1[k] for k in range(3)]
            gap2 = g[0] * g[0] + g[1] * g[1] + g[2] * g[2]
            if gap2 < best:
                best, w1, w2 = gap2, q1, q2
    g = [w2[k] - w1[k] for k in range(3)]
    dist = g[0] * axis[0] + g[1] * axis[1] + g[2] * axis[2]
    if dist > septol:
        return []
    mid = [0.5 * (w1[k] + w2[k]) for k in range(3)]
    pos = _mat_vec(m1, mid)
    return [(dist, [pos[k] + p1[k] for k in range(3)], _mat_vec(m1, axis))]


def _face_contacts(code, rot, pos21, pos12, m1, m2, p1, p2, s1, s2, margin):
    ref1 = code < 3
    a = code if ref1 else code - 3
    sref, sinc = (s1, s2) if ref1 else (s2, s1)
    pref, mref = (p1, m1) if ref1 else (p2, m2)
    posoi = pos21 if ref1 else pos12
    rinc = rot if ref1 else [[rot[c][r] for c in range(3)] for r in range(3)]
    sgn = 1.0 if posoi[a] >= 0 else -1.0
    binc = 0
    for k in (1, 2):
        if abs(rinc[a][k]) > abs(rinc[a][binc]):
            binc = k
    tinc = -1.0 if sgn * rinc[a][binc] > 0 else 1.0
    ax, ay = (a + 1) % 3, (a + 2) % 3
    bu, bv = (binc + 1) % 3, (binc + 2) % 3
    cx, du, dv = [0.0] * 3, [0.0] * 3, [0.0] * 3
    for r in range(3):
        c = ax if r == 0 else (ay if r == 1 else a)
        cx[r] = posoi[c] + tinc * sinc[binc] * rinc[c][binc]
        du[r] = sinc[bu] * rinc[c][bu]
        dv[r] = sinc[bv] * rinc[c][bv]
    cx[2] = sgn * cx[2] - sref[a]
    du[2] *= sgn
    dv[2] *= sgn
    poly = [[cx[k] + su * du[k] + sv * dv[k] for k in range(3)] for su, sv in CORNERS]
    poly = _clip_half_plane(poly, 0, 1, sref[ax])
    poly = _clip_half_plane(poly, 0, -1, sref[ax])
    poly = _clip_half_plane(poly, 1, 1, sref[ay])
    poly = _clip_half_plane(poly, 1, -1, sref[ay])
    dupe2 = DUPEPS * (sref[ax] * sref[ax] + sref[ay] * sref[ay])
    accepted = []
    for v in poly:
        if v[2] > margin:
            continue
        if any((q[0] - v[0]) * (q[0] - v[0]) + (q[1] - v[1]) * (q[1] - v[1]) < dupe2 for q in accepted):
            continue
        accepted.append(v)
    nsign = sgn if ref1 else -sgn
    normal = [nsign * mref[0][a], nsign * mref[1][a], nsign * mref[2][a]]
    out = []
    for v in accepted:
        posc = [0.0, 0.0, 0.0]
        posc[ax], posc[ay], posc[a] = v[0], v[1], sgn * (sref[a] + 0.5 * v[2])
        w = _mat_vec(mref, posc)
        out.append((v[2], [w[k] + pref[k] for k in range(3)], list(normal)))
    return out
