# Ported from MuJoCo 4.0.1, src/engine/engine_collision_primitive.c (mjraw_PlaneSphere,
# mjc_PlaneCapsule, mjraw_SphereSphere, mjraw_SphereCapsule, mjc_SphereCylinder,
# mjraw_CapsuleCapsule, mjc_segWeights, clampSeg). Copyright 2021 DeepMind Technologies Limited. Licensed under the
# Apache License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0). Modified: translated
# to Python as the float64 golden for the GPU kernels; arithmetic order kept.
"""Closed-form pairs of planes, spheres, capsules and cylinders. Each returns
[(dist, pos, normal, tangent)]; tangent seeds the contact frame (None: MuJoCo's default)."""
import math

from .cvec import MINVAL, cross3, dot3, normalize3, sub3


def _col(mat, k):
    return [mat[k], mat[3 + k], mat[6 + k]]


def plane_sphere(pos1, mat1, pos2, r2, margin):
    n = _col(mat1, 2)
    tmp = sub3(pos2, pos1)
    cdist = dot3(tmp, n)
    if cdist > margin + r2:
        return []
    dist = cdist - r2
    s = -dist / 2 - r2
    return [(dist, [pos2[i] + n[i] * s for i in range(3)], n, None)]


def plane_capsule(pos1, mat1, pos2, mat2, size2, margin):
    axis = _col(mat2, 2)
    seg = [size2[1] * axis[0], size2[1] * axis[1], size2[1] * axis[2]]
    out = plane_sphere(pos1, mat1, [pos2[i] + seg[i] for i in range(3)], size2[0], margin)
    out += plane_sphere(pos1, mat1, [pos2[i] - seg[i] for i in range(3)], size2[0], margin)
    return [(d, x, n, axis) for d, x, n, _ in out]


def sphere_sphere(pos1, mat1, r1, pos2, mat2, r2, margin):
    dif = sub3(pos1, pos2)
    cdist_sqr = dot3(dif, dif)
    min_dist = margin + r1 + r2
    if cdist_sqr > min_dist * min_dist:
        return []
    dist = math.sqrt(cdist_sqr) - r1 - r2
    length, normal = normalize3(sub3(pos2, pos1))
    if length < MINVAL:
        _, normal = normalize3(cross3(_col(mat1, 2), _col(mat2, 2)))
    s = r1 + dist / 2
    return [(dist, [normal[i] * s + pos1[i] for i in range(3)], normal, None)]


def sphere_capsule(pos1, mat1, r1, pos2, mat2, size2, margin):
    axis = _col(mat2, 2)
    x = min(max(dot3(axis, sub3(pos1, pos2)), -size2[1]), size2[1])
    vec = [axis[i] * x + pos2[i] for i in range(3)]
    return sphere_sphere(pos1, mat1, r1, vec, mat2, size2[0], margin)


def sphere_cylinder(pos1, mat1, r1, pos2, mat2, size2, margin):
    radius, height = size2[0], size2[1]
    axis = _col(mat2, 2)
    vec = sub3(pos1, pos2)
    x = dot3(axis, vec)
    a_proj = [axis[0] * x, axis[1] * x, axis[2] * x]
    p_proj = sub3(vec, a_proj)
    p_sqr = dot3(p_proj, p_proj)
    side, cap = abs(x) < height, p_sqr < radius * radius
    if side and cap:
        if height - abs(x) < radius - math.sqrt(p_sqr):
            side = False
        else:
            cap = False
    if side:
        return sphere_sphere(pos1, mat1, r1, [a_proj[i] + pos2[i] for i in range(3)], mat2, radius, margin)
    if cap:
        if x > 0:
            pos_cap, mat_cap = [pos2[i] + axis[i] * height for i in range(3)], mat2
        else:
            pos_cap = [pos2[i] + axis[i] * -height for i in range(3)]
            mat_cap = [-mat2[0], mat2[1], -mat2[2], -mat2[3], mat2[4], -mat2[5], -mat2[6], mat2[7], -mat2[8]]
        out = plane_sphere(pos_cap, mat_cap, pos1, r1, margin)
        return [(d, p, [-1 * n[0], -1 * n[1], -1 * n[2]], t) for d, p, n, t in out]
    s = size2[0] / math.sqrt(p_sqr)
    p_proj = [p_proj[0] * s, p_proj[1] * s, p_proj[2] * s]
    h = height if x > 0 else -height
    vec = [axis[i] * h + p_proj[i] + pos2[i] for i in range(3)]
    return sphere_sphere(pos1, mat1, r1, vec, mat2, 0.0, margin)


def _clip(v, lo, hi):
    return lo if v < lo else (hi if v > hi else v)


def _clamp_seg(s, t, s0, s1):
    if t < 0:
        return [_clip(s0, 0, 1), 0.0]
    if t > 1:
        return [_clip(s1, 0, 1), 1.0]
    return [s, t]


def seg_weights(a, b, c, d):
    """mjc_segWeights: barycentric weights (s on ab, t on cd) of the closest points; two pairs
    for near-parallel segments (sin^2 of the angle below 1e-8)."""
    ab, cd, ca = sub3(b, a), sub3(d, c), sub3(a, c)
    dot1, dot2, dot3_, dot4, dot5 = dot3(ab, ab), dot3(cd, cd), dot3(cd, ca), dot3(ab, ca), dot3(ab, cd)
    if dot1 <= MINVAL and dot2 <= MINVAL:
        return [[0.0, 0.0]]
    if dot1 <= MINVAL:
        return [[0.0, _clip(dot3_ / dot2, 0, 1)]]
    if dot2 <= MINVAL:
        return [[_clip(-dot4 / dot1, 0, 1), 0.0]]
    s0, s1 = -dot4 / dot1, (dot5 - dot4) / dot1
    cross = cross3(ab, cd)
    det = dot3(cross, cross)
    if det > 1e-8 * dot1 * dot2:
        s = _clip(dot3(cross, cross3(cd, ca)) / det, 0, 1)
        return [_clamp_seg(s, (dot5 * s + dot3_) / dot2, s0, s1)]
    return [_clamp_seg(0.0, dot3_ / dot2, s0, s1), _clamp_seg(1.0, (dot5 + dot3_) / dot2, s0, s1)]


def capsule_capsule(pos1, mat1, size1, pos2, mat2, size2, margin):
    axis1 = [mat1[2] * size1[1], mat1[5] * size1[1], mat1[8] * size1[1]]
    axis2 = [mat2[2] * size2[1], mat2[5] * size2[1], mat2[8] * size2[1]]
    p1, p2 = sub3(pos1, axis1), [pos1[i] + axis1[i] for i in range(3)]
    q1, q2 = sub3(pos2, axis2), [pos2[i] + axis2[i] for i in range(3)]
    out = []
    for w0, w1 in seg_weights(p1, p2, q1, q2):
        v1 = [p1[k] + w0 * (p2[k] - p1[k]) for k in range(3)]
        v2 = [q1[k] + w1 * (q2[k] - q1[k]) for k in range(3)]
        out += sphere_sphere(v1, mat1, size1[0], v2, mat2, size2[0], margin)
    return out
