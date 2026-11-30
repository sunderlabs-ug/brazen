# Ported from MuJoCo Warp 3.10 (mujoco/mjx/third_party/mujoco_warp/_src/collision_convex.py:
# _hfield_filter, ccd_hfield_kernel; collision_gjk.py: ccd, gjk_phase). Copyright 2025 The Newton
# Developers. Licensed under the Apache License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0).
# Modified: translated to Python as the float64 golden for the Metal heightfield kernel.
"""Heightfield against a sphere or capsule as MuJoCo Warp 3.10 does it (the physics the dog
policies of 14-15 October were trained in). Same prism walk as MuJoCo C (hfield.prisms), but:

* every tested prism enters a candidate list, also when apart: a finite positive distance with its
  witness points, or (when GJK finds a separating plane beyond the radius) distance 1e30 at the
  heightfield frame's origin (the zero witness points of an empty GJK result);
* prisms beside the geom become vertical contacts from the top triangle (gjk_warp.inflate);
* at most four contacts are written: the deepest, the candidate farthest from it, the one
  farthest from the line through those two (perpendicular to the deepest normal), and the one
  farthest from the triangle; each only if it penetrates (dist < margin). Candidates at the
  heightfield origin take part in the selection, so the choice depends on where the robot is
  relative to the heightfield frame.

Deep penetration (the geom's core inside a prism) runs EPA on the full shapes; Warp's EPA is a port
of MuJoCo C's, and this golden uses C's (ccd_c.mjc_ccd). Such pairs are counted by the gates."""
import numpy as np

from .ccd_c import mjc_ccd
from .ccdobj import make_obj
from .gjk_warp import CAPSULE, FLOAT_MAX, HFIELD, SPHERE, WGeom, gjk, inflate, support
from .hfield import MAXCONPAIR, make_prism, prisms, subgrid

MAXVAL = 1e10
MIN_DIST_TO_NEXT = 1e-3
DEEP = {'count': 0}


def warp_filter(hf, gtype, lpos, lrot, size, rbound, margin):
    """_hfield_filter: None when apart, else the geom's support box in the heightfield frame."""
    s = hf.size
    for i in range(2):
        if s[i] < lpos[i] - rbound - margin or -s[i] > lpos[i] + rbound + margin:
            return None
    if s[2] < lpos[2] - rbound - margin or -s[3] > lpos[2] + rbound + margin:
        return None
    g = WGeom(gtype, lpos, lrot, np.asarray(size, float))
    box = []
    for axis in range(3):
        for sign in (-1.0, 1.0):
            d = np.zeros(3)
            d[axis] = sign
            box.append(support(g, d)[0][axis])
    xmin, xmax, ymin, ymax, zmin, zmax = box
    if (xmin - margin > s[0] or xmax + margin < -s[0] or ymin - margin > s[1] or ymax + margin < -s[1] or
            zmin - margin > s[2] or zmax + margin < -s[3]):
        return None
    return box


def warp_subgrid(hf, box):
    nrow, ncol = hf.data.shape
    xs, ys = 0.5 * (ncol - 1) / hf.size[0], 0.5 * (nrow - 1) / hf.size[1]
    xmin, xmax, ymin, ymax = box[:4]
    return (max(0, int(np.floor((xmin + hf.size[0]) * xs))), min(ncol - 1, int(np.ceil((xmax + hf.size[0]) * xs))),
            max(0, int(np.floor((ymin + hf.size[1]) * ys))), min(nrow - 1, int(np.ceil((ymax + hf.size[1]) * ys))))


def ccd(prism, gtype, lpos, lrot, size, margin, tol, iterations):
    """(dist, ncontact, x1, x2) of Warp's ccd for one prism (geom 1) and the geom (geom 2)."""
    g1 = WGeom(HFIELD, np.zeros(3), prism=np.asarray(prism, float))
    g2 = WGeom(gtype, lpos.copy(), lrot, np.asarray(size, float).copy(), margin)
    x1 = sum(g1.prism) * (1.0 / 6.0)
    full2 = g2.size[0] + 0.5 * g2.margin
    g2.margin, g2.size = 0.0, np.r_[0.0, g2.size[1:]]
    r = gjk(tol, iterations, g1, g2, x1, g2.pos, full2)
    if r.dist > tol:
        if r.dist == FLOAT_MAX:
            return FLOAT_MAX, 1, r.x1, r.x2
        dist, a, b = inflate(r, g1, g2, 0.0, full2)
        return dist, 1, a, b
    g2.margin, g2.size = full2 - size[0], np.asarray(size, float)
    r = gjk(tol, iterations, g1, g2, x1, g2.pos, 0.0)
    if r.dist > tol or r.dim < 2:
        return r.dist, 1, r.x1, r.x2
    DEEP['count'] += 1
    o1 = make_prism()
    o1.prism = [list(map(float, v)) for v in prism]
    o1.pos = list(map(float, x1))
    o2 = make_obj(gtype, lpos, lrot, size, margin)
    dist, st = mjc_ccd(o1, o2, tol, iterations, 1, 0.0)
    if not st.nx:
        return dist, 0, np.zeros(3), np.zeros(3)
    return dist, 1, np.array(st.x1[0]), np.array(st.x2[0])


def hfield_warp(hf, gtype, pos, mat, size, rbound, margin=0.0, gap=0.0, tolerance=1e-6, iterations=35, ties=None):
    """Contacts MuJoCo Warp writes for one heightfield pair: [(dist, pos (3,), normal (3,))], world."""
    if gtype not in (SPHERE, CAPSULE):
        raise NotImplementedError('the Warp heightfield golden covers spheres and capsules')
    lpos = hf.mat.T @ (np.asarray(pos, float) - hf.pos)
    lrot = hf.mat.T @ np.asarray(mat, float).reshape(3, 3)
    box = warp_filter(hf, gtype, lpos, lrot, size, rbound, margin)
    if box is None:
        return []
    cmin, cmax, rmin, rmax = warp_subgrid(hf, box)
    cand = []
    for prism in prisms(hf, cmin, cmax, rmin, rmax, box[4], margin):
        if len(cand) >= MAXCONPAIR:
            continue
        dist, nc, w1, w2 = ccd(np.array(prism), gtype, lpos, lrot, size, margin, tolerance, iterations)
        if nc == 0:
            continue
        d = w1 - w2
        ln = np.linalg.norm(d)
        normal = hf.mat @ (d / ln if ln > 0 else np.zeros(3))
        cand.append((dist, hf.mat @ (0.5 * (w1 + w2)) + hf.pos, normal))
    return reduce(cand, margin, gap, ties)


def _argmax(scores, skip, cand):
    """Warp's strict-greater scan: first index of the maximum; also whether a different candidate
    (another depth or place) ties it within float32 resolution, so that Warp's own float32
    rounding decides which of them is taken."""
    arg, best = -1, -FLOAT_MAX
    for i, sc in enumerate(scores):
        if i not in skip and sc > best:
            arg, best = i, sc
    tie = False
    for i, sc in enumerate(scores):
        if i in skip or i == arg or best - sc > 1e-5 * max(abs(best), 1e-9):
            continue
        if cand[i][0] != cand[arg][0] or np.linalg.norm(cand[i][1] - cand[arg][1]) > 1e-9:
            tie = True
    return arg, best, tie


def reduce(cand, margin, gap, ties=None):
    """Warp's four-contact selection over the candidates; only penetrating ones are written.
    ties (list): receives True when a selection had a float32 tie among candidates."""
    out = []
    tie_any = False
    min_id, min_dist, min_pos, min_n = -1, MAXVAL, np.full(3, MAXVAL), np.full(3, MAXVAL)
    for i, (dist, p, n) in enumerate(cand):
        if dist < min_dist:
            min_id, min_dist, min_pos, min_n = i, dist, p, n
    if min_id >= 0 and cand[min_id][0] < margin + gap:
        out.append(cand[min_id])
    chosen = [min_id]
    pos = [c[1] for c in cand]
    id1, d1, t = _argmax([np.linalg.norm(p - min_pos) for p in pos], chosen, cand)
    tie_any |= t
    if id1 != -1 and not (0.0 < d1 < MIN_DIST_TO_NEXT):
        if cand[id1][0] < margin + gap:
            out.append(cand[id1])
        chosen.append(id1)
        pos1 = pos[id1]
        v = np.cross(min_n, min_pos - pos1)
        id2, d2, t = _argmax([abs((p - min_pos) @ v) for p in pos], chosen, cand)
        tie_any |= t
        if id2 != -1 and not (0.0 < d2 < MIN_DIST_TO_NEXT):
            if cand[id2][0] < margin + gap:
                out.append(cand[id2])
            chosen.append(id2)
            pos2 = pos[id2]
            vm2, v12 = np.cross(min_n, min_pos - pos2), np.cross(min_n, pos1 - pos2)
            id3, d3, t = _argmax([abs((p - min_pos) @ vm2) + abs((pos1 - p) @ v12) for p in pos], chosen, cand)
            tie_any |= t
            if id3 != -1 and not (0.0 < d3 < MIN_DIST_TO_NEXT) and cand[id3][0] < margin + gap:
                out.append(cand[id3])
    if ties is not None:
        ties.append(tie_any)
    return out


__all__ = ['hfield_warp', 'reduce', 'DEEP', 'subgrid']
