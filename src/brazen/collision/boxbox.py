# Ported from MuJoCo 3.10.0, src/engine/engine_collision_box.c (_boxbox, mjc_BoxBox).
# Copyright 2016 Svetoslav Kolev. Licensed under the Apache License, Version 2.0
# (http://www.apache.org/licenses/LICENSE-2.0). Modified: translated to Python/NumPy as the
# float64 golden for the GPU kernels; control flow and arithmetic order kept.
"""MuJoCo's box-box primitive: separating-axis test over 6 face and 9 edge axes, then contact
points on the reference face (face case, below) or the edge-edge construction (boxbox_edge).
mjc_BoxBox drops contacts outside either box (1 % removal band) and duplicates, keeping 8."""
import numpy as np

from .boxbox_edge import edge_edge

MINVAL, MAXCONPAIR = 1e-15, 50

# rotmore and the (index, sign) permutation applying it, per face code 0..5 (C's switch blocks)
ROTMORE = {0: ((0, 2, -1), (1, 1, 1), (2, 0, 1)), 1: ((0, 0, 1), (1, 2, -1), (2, 1, 1)),
           2: ((0, 0, 1), (1, 1, 1), (2, 2, 1)), 3: ((0, 2, 1), (1, 1, 1), (2, 0, -1)),
           4: ((0, 0, 1), (1, 2, 1), (2, 1, -1)), 5: ((0, 0, -1), (1, 1, 1), (2, 2, -1))}
PERM = {0: ((2, -1.0), (1, 1.0), (0, 1.0)), 1: ((0, 1.0), (2, -1.0), (1, 1.0)), 2: ((0, 1.0), (1, 1.0), (2, 1.0)),
        3: ((2, 1.0), (1, 1.0), (0, -1.0)), 4: ((0, 1.0), (2, 1.0), (1, -1.0)), 5: ((0, -1.0), (1, 1.0), (2, -1.0))}


def rotmore(q):
    r = np.zeros((3, 3))
    for i, j, v in ROTMORE[q]:
        r[i, j] = v
    return r


def rotaxis(q, v):
    return np.array([v[i] * f for i, f in PERM[q]])


def rotmatx(q, mat):
    return np.array([mat[i] * f for i, f in PERM[q]])


def _axes(pos1, mat1, size1, pos2, mat2, size2, margin):
    """Separating-axis pass: None if separated, else the state the contact paths need."""
    pos21 = mat1.T @ (pos2 - pos1)
    pos12 = mat2.T @ (pos1 - pos2)
    rot = mat1.T @ mat2
    rott = rot.T
    rotabs, rottabs = np.abs(rot), np.abs(rott)
    plen2 = rotabs @ size2
    plen1 = rotabs.T @ size1
    penetration = margin
    for i in range(3):
        penetration += size1[i] * 3 + size2[i] * 3
    code = -1
    for i in range(3):
        c1 = -abs(pos21[i]) + size1[i] + plen2[i]
        c2 = -abs(pos12[i]) + size2[i] + plen1[i]
        if c1 < -margin or c2 < -margin:
            return None
        if c1 < penetration:
            penetration, code = c1, i + 3 * (pos21[i] < 0)
        if c2 < penetration:
            penetration, code = c2, i + 3 * (pos12[i] < 0) + 6
    edge = None
    for i in range(3):
        for j in range(3):
            tmp2 = np.zeros(3)
            if i == 0:
                tmp2[1], tmp2[2] = -rott[j, 2], rott[j, 1]
            elif i == 1:
                tmp2[0], tmp2[2] = rott[j, 2], -rott[j, 0]
            else:
                tmp2[0], tmp2[1] = -rott[j, 1], rott[j, 0]
            c1 = np.sqrt(tmp2 @ tmp2)
            if c1 < MINVAL:
                continue
            tmp2 = tmp2 * (1 / c1)
            c2 = pos21 @ tmp2
            c3 = 0.0
            for k in range(3):
                if k != i:
                    c3 += size1[k] * abs(tmp2[k])
            for k in range(3):
                if k != j:
                    c3 += size2[k] * rotabs[i, 3 - k - j] / c1
            c3 -= abs(c2)
            if c3 < -margin:
                return None
            if c3 < penetration * (1 - 1e-12):
                penetration = c3
                cle1 = sum(1 << k for k in range(3) if k != i and ((tmp2[k] > 0) ^ (c2 < 0)))
                cle2 = sum(1 << k for k in range(3) if k != j and
                           ((rot[i, 3 - k - j] > 0) ^ (c2 < 0) ^ ((k - j + 3) % 3 == 1)))
                code = 12 + i * 3 + j
                edge = (cle1, cle2, tmp2.copy(), c2 < 0)
    return dict(code=code, pos21=pos21, pos12=pos12, rot=rot, rotabs=rotabs, rottabs=rottabs, edge=edge)


def _face(a, pos1, mat1, size1, pos2, mat2, size2, margin):
    q1, q2 = a['code'] % 6, a['code'] // 6
    rm = rotmore(q1)
    if q2:
        r, p, tmp1, s = rm @ a['rot'].T, rotaxis(q1, a['pos12']), rotaxis(q1, size2), size1.copy()
    else:
        r, p, tmp1, s = rotmatx(q1, a['rot']), rotaxis(q1, a['pos21']), rotaxis(q1, size1), size2.copy()
    rt = r.T
    ss = np.abs(tmp1)
    lx, ly, hz = ss
    p[2] -= hz
    clcorner = sum(1 << i for i in range(3) if r[2, i] < 0)
    lp = p.copy()
    for i in range(3):
        lp = lp + rt[i] * (s[i] * (1 if clcorner & (1 << i) else -1))
    pts = np.zeros((6, 3))
    pts[0], m = lp, 1
    for i in range(3):
        if abs(r[2, i]) < 0.5:
            pts[m] = rt[i] * (s[i] * (-2 if clcorner & (1 << i) else 2))
            m += 1
    pts[3], pts[4] = pts[0] + pts[1], pts[0] + pts[2]
    pts[5] = pts[3] + pts[2]
    lines = []
    if m > 1:
        lines.append((pts[0], pts[1]))
    if m > 2:
        lines += [(pts[0], pts[2]), (pts[3], pts[2]), (pts[4], pts[1])]
    points = []
    for start, dirn in lines:
        for q in range(2):
            a_, b, c, d = start[q], dirn[q], start[1 - q], dirn[1 - q]
            if abs(b) > MINVAL:
                for j in (-1, 1):
                    l = ss[q] * j  # noqa: E741 (C name)
                    c1 = (l - a_) * (1 / b)
                    if c1 < 0 or c1 > 1:
                        continue
                    c2 = c + d * c1
                    if abs(c2) > ss[1 - q]:
                        continue
                    if len(points) < MAXCONPAIR:
                        points.append(start + dirn * c1)
    a_, b, c, d = pts[1][0], pts[2][0], pts[1][1], pts[2][1]
    c1 = a_ * d - b * c
    if m > 2:
        for i in range(4):
            llx, lly = (lx if i // 2 else -lx), (ly if i % 2 else -ly)
            x, y = llx - pts[0][0], lly - pts[0][1]
            u, v = (x * d - y * b) * (1 / c1), (y * a_ - x * c) * (1 / c1)
            if u <= 0 or v <= 0 or u >= 1 or v >= 1:
                continue
            if len(points) < MAXCONPAIR:
                points.append(np.array([llx, lly, pts[0][2] + u * pts[1][2] + v * pts[2][2]]))
    for i in range(1 << (m - 1)):
        tmp = pts[0 if i == 0 else i + 2].copy()
        if i and (tmp[0] <= -lx or tmp[0] >= lx or tmp[1] <= -ly or tmp[1] >= ly):
            continue
        if len(points) < MAXCONPAIR:
            points.append(tmp)
    kept = [pt.copy() for pt in points if not pt[2] > margin]
    r = (mat2 if q2 else mat1) @ rm.T
    p = pos2 if q2 else pos1
    normal = (-1 if q2 else 1) * r[:, 2]
    out = []
    for pt in kept:
        dist = 2 * (pt[2] * 0.5)
        pt[2] = pt[2] * 0.5 + hz
        out.append((dist, r @ pt + p, normal))
    return out


def boxbox_raw(pos1, mat1, size1, pos2, mat2, size2, margin):
    """C's _boxbox: [(dist, pos, normal)] before the outside/duplicate filter."""
    a = _axes(pos1, mat1, size1, pos2, mat2, size2, margin)
    if a is None or a['code'] == -1:
        return []
    if a['code'] < 12:
        return _face(a, pos1, mat1, size1, pos2, mat2, size2, margin)
    return edge_edge(a, pos1, mat1, size1, size2, margin)


def outside_box(point, pos, mat, size, inflate):
    """mju_outsideBox: 1 outside the inflated box, -1 inside the deflated one, else 0."""
    vec = mat.T @ (point - pos)
    big = size * inflate
    if np.any(vec > big) or np.any(vec < -big):
        return 1
    small = size / inflate
    if np.all(vec < small) and np.all(vec > -small):
        return -1
    return 0


def box_box(pos1, mat1, size1, pos2, mat2, size2, margin):
    """mjc_BoxBox: [(dist, pos, normal)], at most 8."""
    tmp = boxbox_raw(pos1, mat1, size1, pos2, mat2, size2, margin)
    bad = [False] * len(tmp)
    for i, (_, x, _) in enumerate(tmp):
        out1 = outside_box(x, pos1, mat1, size1 + margin, 1.01)
        out2 = outside_box(x, pos2, mat2, size2 + margin, 1.01)
        bad[i] = (out1 == 1 and out2 != -1) or (out2 == 1 and out1 != -1)
    for i in range(len(tmp) - 1):
        if bad[i]:
            continue
        for j in range(i + 1, len(tmp)):
            if not bad[j] and np.array_equal(tmp[i][1], tmp[j][1]):
                bad[i] = True
                break
    return [c for c, b in zip(tmp, bad) if not b][:8]


def axis_gap(pos1, mat1, size1, pos2, mat2, size2):
    """Separation along the best separating axis minus the runner-up's (for validation: C's
    choice between two axes closer than float32 resolution decides the contact set)."""
    pos21, pos12, rot = mat1.T @ (pos2 - pos1), mat2.T @ (pos1 - pos2), mat1.T @ mat2
    ra = np.abs(rot)
    vals = [-abs(pos21[k]) + size1[k] + ra[k] @ size2 for k in range(3)]
    vals += [-abs(pos12[k]) + size2[k] + ra[:, k] @ size1 for k in range(3)]
    for i in range(3):
        for j in range(3):
            t = np.cross(np.eye(3)[i], rot[:, j])
            c1 = np.sqrt(t @ t)
            if c1 >= MINVAL:
                t = t / c1
                vals.append(sum(size1[k] * abs(t[k]) for k in range(3) if k != i)
                            + sum(size2[k] * ra[i, 3 - k - j] / c1 for k in range(3) if k != j) - abs(pos21 @ t))
    vals.sort()
    return vals[1] - vals[0]
