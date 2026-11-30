# Ported from MuJoCo 3.10.0, src/engine/engine_collision_box.c (_boxbox, label edgeedge).
# Copyright 2016 Svetoslav Kolev. Licensed under the Apache License, Version 2.0
# (http://www.apache.org/licenses/LICENSE-2.0). Modified: translated to Python/NumPy as the
# float64 golden for the GPU kernels; control flow and arithmetic order kept.
"""Edge-edge case of MuJoCo's box-box primitive: box 2's closest edge face (4 points) is
projected along the separating edge normal onto box 1's clipping face, then clipped.
Kept as in C: the determinant c1 of the corner test is overwritten by each accepted corner's
squared distance and reused by the next corner."""
import numpy as np

MINVAL, MAXCONPAIR = 1e-15, 50


def edge_edge(a, pos1, mat1, size1, size2, margin):
    from .boxbox import rotaxis, rotmatx, rotmore
    cle1, cle2, clnorm, inside = a['edge']
    rotabs, rottabs = a['rotabs'], a['rottabs']
    code = a['code'] - 12
    q1, q2 = code // 3, code % 3
    ax1, ax2 = {0: (1, 2), 1: (0, 2), 2: (1, 0)}[q2]
    pax1, pax2 = {0: (1, 2), 1: (0, 2), 2: (1, 0)}[q1]
    if rotabs[q1, ax1] < rotabs[q1, ax2]:
        ax1 = ax2
        ax2 = 3 - q2 - ax1
    if rottabs[q2, pax1] < rottabs[q2, pax2]:
        pax1 = pax2
        pax2 = 3 - q1 - pax1
    clface = pax2 if cle1 & (1 << pax2) else pax2 + 3
    rm = rotmore(clface)
    p, rnorm, r = rotaxis(clface, a['pos21']), rotaxis(clface, clnorm), rotmatx(clface, a['rot'])
    s = np.abs(rm.T @ size1)
    rt = r.T
    lx, ly, hz = s
    p[2] -= hz
    points = []
    for flip in (False, True):
        sa = 1 if (cle2 & (1 << ax1)) else -1
        sb = 1 if (cle2 & (1 << ax2)) else -1
        base = p + rt[ax1] * (size2[ax1] * (-sa if flip else sa))
        base = base + rt[ax2] * (size2[ax2] * sb)
        points.append(base + rt[q2] * size2[q2])
        points.append(base + rt[q2] * -size2[q2])
    axi = [points[0], points[1] - points[0], points[2] - points[0]]
    if abs(rnorm[2]) < MINVAL:
        return []
    innorm = (1 / rnorm[2]) * (-1 if inside else 1)
    pu, ppts2 = [], []
    for i in range(4):
        c1 = -points[i][2] * (1 / rnorm[2])
        pu.append(points[i])
        points[i] = points[i] + rnorm * c1
        ppts2.append(points[i][:2].copy())
    pts = [points[0], points[1] - points[0], points[2] - points[0]]
    lines = [(pts[0], pts[1], axi[0], axi[1]), (pts[0], pts[2], axi[0], axi[2]),
             (pts[0] + pts[1], pts[2], axi[0] + axi[1], axi[2]), (pts[0] + pts[2], pts[1], axi[0] + axi[2], axi[1])]
    out, depth = [], []
    for start, dirn, ustart, udir in lines:
        for q in range(2):
            a_, b, c, d = start[q], dirn[q], start[1 - q], dirn[1 - q]
            if abs(b) > MINVAL:
                for j in (-1, 1):
                    if len(out) < MAXCONPAIR:
                        l = s[q] * j  # noqa: E741 (C name)
                        c1 = (l - a_) * (1 / b)
                        if c1 < 0 or c1 > 1:
                            continue
                        c2 = c + d * c1
                        if abs(c2) > s[1 - q]:
                            continue
                        if (ustart[2] + udir[2] * c1) * innorm > margin:
                            continue
                        pt = ustart * 0.5 + udir * (0.5 * c1)
                        pt[q] += 0.5 * l
                        pt[1 - q] += 0.5 * c2
                        out.append(pt)
                        depth.append(pt[2] * innorm * 2)
    nl = len(out)
    a_, b, c, d = pts[1][0], pts[2][0], pts[1][1], pts[2][1]
    c1 = a_ * d - b * c
    margin2 = margin * margin
    for i in range(4):
        if len(out) < MAXCONPAIR:
            llx, lly = (lx if i // 2 else -lx), (ly if i % 2 else -ly)
            x, y = llx - pts[0][0], lly - pts[0][1]
            u, v = (x * d - y * b) * (1 / c1), (y * a_ - x * c) * (1 / c1)
            if nl == 0:
                if (u < 0 or u > 1) and (v < 0 or v > 1):
                    continue
            elif u < 0 or u > 1 or v < 0 or v > 1:
                continue
            u, v = min(max(u, 0.0), 1.0), min(max(v, 0.0), 1.0)
            tmp1 = pu[0] * (1 - u - v) + pu[1] * u
            tmp1 = tmp1 + pu[2] * v
            pt = np.array([llx, lly, 0.0])
            tmp2 = pt - tmp1
            c1 = tmp2 @ tmp2
            if tmp1[2] > 0 and c1 > margin2:
                continue
            out.append((pt + tmp1) * 0.5)
            depth.append(np.sqrt(c1) * (-1 if tmp1[2] < 0 else 1))
    nf = len(out)
    for i in range(4):
        if len(out) < MAXCONPAIR:
            x, y = ppts2[i]
            if nl == 0:
                if nf != 0 and (x < -lx or x > lx) and (y < -ly or y > ly):
                    continue
            elif x < -lx or x > lx or y < -ly or y > ly:
                continue
            c1 = 0.0
            for j in range(2):
                if ppts2[i][j] < -s[j]:
                    c1 += (ppts2[i][j] + s[j]) * (ppts2[i][j] + s[j])
                elif ppts2[i][j] > s[j]:
                    c1 += (ppts2[i][j] - s[j]) * (ppts2[i][j] - s[j])
            c1 += pu[i][2] * innorm * pu[i][2] * innorm
            if pu[i][2] > 0 and c1 > margin2:
                continue
            tmp1 = np.array([ppts2[i][0] * 0.5, ppts2[i][1] * 0.5, 0.0])
            for j in range(2):
                if ppts2[i][j] < -s[j]:
                    tmp1[j] = -s[j] * 0.5
                elif ppts2[i][j] > s[j]:
                    tmp1[j] = s[j] * 0.5
            out.append(tmp1 + pu[i] * 0.5)
            depth.append(np.sqrt(c1) * (-1 if pu[i][2] < 0 else 1))
    r = mat1 @ rm.T
    normal = (r @ rnorm) * (-1 if inside else 1)
    res = []
    for pt, dist in zip(out, depth):
        pt = pt.copy()
        pt[2] += hz
        res.append((dist, r @ pt + pos1, normal))
    return res
