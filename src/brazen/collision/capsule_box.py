# Ported from MuJoCo 3.10.0, src/engine/engine_collision_box.c (mjraw_SphereBox,
# mjraw_CapsuleBox). Copyright 2016 Svetoslav Kolev. Licensed under the Apache License,
# Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0). Modified: translated to Python as
# the float64 golden for the GPU kernels; control flow and arithmetic order kept (C's dead
# 2D block for j == 2 in the capsule-box edge loop has no effect and is left out).
"""Sphere-box, and capsule-box as one or two sphere-box tests: the capsule point closest to
the box (face or edge test), plus a second point along the capsule when it lies along a box
face or edge."""
from .cvec import MINVAL, fdiv, mat_t_vec, mat_vec, normalize3, sub3


def sphere_box(pos1, r1, pos2, mat2, size2, margin):
    center = mat_t_vec(mat2, sub3(pos1, pos2))
    clamped = [min(max(center[i], -size2[i]), size2[i]) if size2[i] > 0 else center[i] for i in range(3)]
    dist, tmp = normalize3(sub3(clamped, center))
    if dist - r1 > margin:
        return []
    if dist <= MINVAL:
        closest, k = (size2[0] + size2[1] + size2[2]) * 2, 0
        for i in range(6):
            c = abs((1 if i % 2 else -1) * size2[i // 2] - center[i // 2])
            if closest > c:
                closest, k = c, i
        nearest = [0.0, 0.0, 0.0]
        nearest[k // 2] = -1.0 if k % 2 else 1.0
        s = (r1 - closest) / 2
        pos = [center[i] + nearest[i] * s for i in range(3)]
        normal = mat_vec(mat2, nearest)
        dist = -closest
    else:
        deepest = [center[i] + tmp[i] * r1 for i in range(3)]
        pos = [0.0 + clamped[i] * 0.5 for i in range(3)]
        pos = [pos[i] + deepest[i] * 0.5 for i in range(3)]
        normal = mat_vec(mat2, tmp)
    g = mat_vec(mat2, pos)
    return [(dist - r1, [g[i] + pos2[i] for i in range(3)], normal, None)]


def _edge_search(pos, halfaxis, size1, size2, best):
    """Closest box edge to the capsule segment: (bestdist, segpos, boxpos, corner, edge, type)."""
    found = None
    for j in range(3):
        for i in range(8):
            if i & (1 << j):
                continue
            tmp3 = [(1 if i & 1 else -1) * size2[0], (1 if i & 2 else -1) * size2[1], (1 if i & 4 else -1) * size2[2]]
            tmp3[j] = 0.0
            dif = sub3(tmp3, pos)
            ma, mb, mc = size2[j] * size2[j], -size2[j] * halfaxis[j], size1[1] * size1[1]
            u, v = -size2[j] * dif[j], halfaxis[0] * dif[0] + halfaxis[1] * dif[1] + halfaxis[2] * dif[2]
            det = ma * mc - mb * mb
            if abs(det) < MINVAL:
                continue
            idet = 1 / det
            x1, x2 = (mc * u - mb * v) * idet, (ma * v - mb * u) * idet
            s1 = s2 = 1
            if x1 > 1:
                x1, s1, x2 = 1.0, 2, (v - mb) * (1 / mc)
            elif x1 < -1:
                x1, s1, x2 = -1.0, 0, (v + mb) * (1 / mc)
            if x2 > 1 or x2 < -1:
                x2, s2 = (1.0, 2) if x2 > 1 else (-1.0, 0)
                x1 = (u - mb) * (1 / ma) if s2 == 2 else (u + mb) * (1 / ma)
                if x1 > 1:
                    x1, s1 = 1.0, 2
                elif x1 < -1:
                    x1, s1 = -1.0, 0
            dif = sub3(tmp3, pos)
            dif = [dif[k] + halfaxis[k] * -x2 for k in range(3)]
            dif[j] += size2[j] * x1
            d2 = dif[0] * dif[0] + dif[1] * dif[1] + dif[2] * dif[2]
            c1 = s1 * 3 + s2
            if d2 < best - MINVAL:
                best = d2
                found = (x2, x1, i + (1 << j) * (c1 // 6), j, c1)
    return best, found


def capsule_box(pos1, mat1, size1, pos2, mat2, size2, margin):
    """[(dist, pos, normal, tangent)] of capsule (pos1, mat1, size1) and box (pos2, mat2, size2)."""
    halflength = size1[1]
    secondpos = -4.0
    pos = mat_t_vec(mat2, sub3(pos1, pos2))
    axis = mat_t_vec(mat2, [mat1[2], mat1[5], mat1[8]])
    halfaxis = [axis[0] * halflength, axis[1] * halflength, axis[2] * halflength]
    axisdir = (1 if halfaxis[0] > 0 else 0) + (2 if halfaxis[1] > 0 else 0) + (4 if halfaxis[2] > 0 else 0)
    bestdistmax = margin + 2 * (size1[0] + halflength + size2[0] + size2[1] + size2[2])
    bestdist, bestsegmentpos, cltype, clface = bestdistmax, 0.0, -4, -1
    for i in (-1, 1):
        t1 = [pos[k] + halfaxis[k] * i for k in range(3)]
        t2 = list(t1)
        c1, c2 = 0, -1
        for j in range(3):
            if t1[j] < -size2[j]:
                c1, c2, t1[j] = c1 + 1, j, -size2[j]
            elif t1[j] > size2[j]:
                c1, c2, t1[j] = c1 + 1, j, size2[j]
        if c1 > 1:
            continue
        t1 = sub3(t1, t2)
        dist = t1[0] * t1[0] + t1[1] * t1[1] + t1[2] * t1[2]
        if dist < bestdist:
            bestdist, bestsegmentpos, cltype, clface = dist, float(i), -2 + i, c2
    bestdist, edge = _edge_search(pos, halfaxis, size1, size2, bestdist)
    if edge is not None:
        bestsegmentpos, bestboxpos, clcorner, cledge, cltype = edge
    if cltype == -4:
        return []
    if cltype >= 0 and cltype // 3 != 1:          # closest to a box corner
        c1 = axisdir ^ clcorner
        if c1 not in (0, 7):
            if c1 in (1, 2, 4):
                mul, de, dp = 1, 1 - bestsegmentpos, 1 + bestsegmentpos
            else:
                mul, c1, dp, de = -1, 7 - c1, 1 - bestsegmentpos, 1 + bestsegmentpos
            ax, ax1, ax2 = {1: (0, 1, 2), 2: (1, 2, 0), 4: (2, 0, 1)}[c1]
            if axis[ax] * axis[ax] > 0.5:
                secondpos = de
                e1 = fdiv(2 * size2[ax], abs(halfaxis[ax]))
                if e1 < secondpos:
                    secondpos = e1
                secondpos *= mul
            else:
                secondpos = dp
                for a in (ax1, ax2):
                    e1 = fdiv(2 * size2[a], abs(halfaxis[a]))
                    if e1 < secondpos:
                        secondpos = e1
                secondpos *= -mul
    elif cltype >= 0:                               # on a box edge
        c1 = (axisdir ^ clcorner) & (7 - (1 << cledge))
        if c1 in (1, 2, 4):
            ax = cledge
            ax1, ax2 = {0: (1, 2), 1: (2, 0), 2: (0, 1)}[cledge]
            if abs(axis[ax1]) > abs(axis[ax2]):
                ax1 = ax2
            ax2 = 3 - ax - ax1
            if c1 & (1 << ax2):
                mul, secondpos = 1, 1 - bestsegmentpos
            else:
                mul, secondpos = -1, 1 + bestsegmentpos
            e1 = fdiv(2 * size2[ax2], abs(halfaxis[ax2]))
            if e1 < secondpos:
                secondpos = e1
            e2 = 1 - bestboxpos if (((axisdir & (1 << ax)) != 0) == ((c1 & (1 << ax2)) != 0)) else 1 + bestboxpos
            e1 = fdiv(size2[ax] * e2, abs(halfaxis[ax]))
            if e1 < secondpos:
                secondpos = e1
            secondpos *= mul
    elif clface != -1:                              # a capsule end closest to a box face
        mul = 1 if cltype == -3 else -1
        secondpos = 2.0
        t1 = [pos[k] + halfaxis[k] * -mul for k in range(3)]
        for i in range(3):
            if i != clface:
                for bound in (size2[i], -size2[i]):
                    e1 = fdiv(bound - t1[i], halfaxis[i]) * mul
                    if e1 > 0 and e1 < secondpos:
                        secondpos = e1
        secondpos *= mul
    t1 = [pos[k] + halfaxis[k] * bestsegmentpos for k in range(3)]
    g = mat_vec(mat2, t1)
    out = sphere_box([g[k] + pos2[k] for k in range(3)], size1[0], pos2, mat2, size2, margin)
    if secondpos > -3:
        t1 = [pos[k] + halfaxis[k] * (secondpos + bestsegmentpos) for k in range(3)]
        g = mat_vec(mat2, t1)
        out += sphere_box([g[k] + pos2[k] for k in range(3)], size1[0], pos2, mat2, size2, margin)
    return out

