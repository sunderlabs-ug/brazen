# Ported from MuJoCo 3.10.0, src/engine/engine_collision_convex.c (mjc_ConvexHField, addPrismVert,
# mjc_prism_support, mjc_center of a prism) and the hfield path of MuJoCo Warp 3.10
# (mujoco/mjx/third_party/mujoco_warp/_src/collision_convex.py: _hfield_filter). Copyright 2021-2025
# DeepMind Technologies Limited. Licensed under the Apache License, Version 2.0
# (http://www.apache.org/licenses/LICENSE-2.0). Modified: translated to Python as the float64 golden
# for the Metal heightfield kernel; control flow and arithmetic order kept.
"""Heightfield against a convex geom, as MuJoCo C 3.10 does it (`hfield_c`): the geom is taken
into the heightfield frame, its support-function bounding box picks a sub-grid, and every grid
triangle is extruded down to the base into a 6-vertex prism; each prism that reaches above the
geom's lowest point goes through mjc_penetration (native CCD: GJK, inflate, EPA), one contact per
penetrating prism, at most mjMAXCONPAIR (50) per pair. Contacts come back in world coordinates.

The prism walk is shared with MuJoCo Warp's variant (hfield_warp.py)."""
from dataclasses import dataclass

import numpy as np

from .ccd_c import mjc_ccd
from .ccdobj import CCDObj, geom_support, make_obj
from .cvec import normalize3

MAXCONPAIR = 50
HFIELD = 1


@dataclass(frozen=True)
class HField:
    pos: np.ndarray       # (3,) geom frame
    mat: np.ndarray       # (3, 3)
    size: np.ndarray      # (4,) x half, y half, z top, base thickness
    data: np.ndarray      # (nrow, ncol) normalized [0, 1] (MuJoCo hfield_data)

    @classmethod
    def of(cls, m, d, geom):
        h = int(m.geom_dataid[geom])
        nrow, ncol, adr = int(m.hfield_nrow[h]), int(m.hfield_ncol[h]), int(m.hfield_adr[h])
        return cls(d.geom_xpos[geom].copy(), d.geom_xmat[geom].reshape(3, 3).copy(), m.hfield_size[h].copy(),
                   m.hfield_data[adr:adr + nrow * ncol].reshape(nrow, ncol).astype(np.float64))


def make_prism():
    obj = CCDObj(HFIELD, [0.0, 0.0, 0.0], [1.0, 0, 0, 0, 1.0, 0, 0, 0, 1.0], [0.0, 0.0, 0.0], 0.0)
    obj.support_kind = 'prism'
    obj.prism = [[0.0, 0.0, 0.0] for _ in range(6)]
    return obj


def add_prism_vert(prism, hf, r, c, i, dx, dy, margin):
    """addPrismVert: shift the window and append the vertex of grid point (r + 1 - i, c)."""
    prism[0], prism[1], prism[3], prism[4] = list(prism[1]), list(prism[2]), list(prism[4]), list(prism[5])
    dr = 1 - i
    x, y = dx * c - hf.size[0], dy * (r + dr) - hf.size[1]
    prism[2][0] = prism[5][0] = x
    prism[2][1] = prism[5][1] = y
    prism[5][2] = hf.data[r + dr, c] * hf.size[2] + margin


def local_geom(hf, pos, mat):
    """Geom pose in the heightfield frame (mju_mulMatTVec3 / mji_mulMatTMat3)."""
    return hf.mat.T @ (np.asarray(pos) - hf.pos), hf.mat.T @ np.asarray(mat).reshape(3, 3)


def support_box(obj):
    """(xmin, xmax, ymin, ymax, zmin, zmax) from the geom's support function along the axes."""
    out = []
    for axis in range(3):
        for sign in (-1.0, 1.0):
            d = [0.0, 0.0, 0.0]
            d[axis] = sign
            out.append(geom_support(obj, d)[axis])
    return out


def subgrid(hf, box):
    nrow, ncol = hf.data.shape
    xmin, xmax, ymin, ymax = box[:4]
    s0, s1 = hf.size[0], hf.size[1]
    cmin = int(np.floor((xmin + s0) / (2.0 * s0) * (ncol - 1)))
    cmax = int(np.ceil((xmax + s0) / (2.0 * s0) * (ncol - 1)))
    rmin = int(np.floor((ymin + s1) / (2.0 * s1) * (nrow - 1)))
    rmax = int(np.ceil((ymax + s1) / (2.0 * s1) * (nrow - 1)))
    return max(0, cmin), min(ncol - 1, cmax), max(0, rmin), min(nrow - 1, rmax)


def prisms(hf, cmin, cmax, rmin, rmax, zmin, margin):
    """Yield the prisms (6 vertices, hfield frame) the sub-grid walk tests, in MuJoCo's order,
    skipping those whose top lies wholly below zmin (both C and Warp walk this way)."""
    nrow, ncol = hf.data.shape
    dx, dy = 2.0 * hf.size[0] / (ncol - 1), 2.0 * hf.size[1] / (nrow - 1)
    prism = [[0.0, 0.0, 0.0] for _ in range(6)]
    prism[0][2] = prism[1][2] = prism[2][2] = -hf.size[3]
    for r in range(rmin, rmax):
        add_prism_vert(prism, hf, r, cmin, 0, dx, dy, margin)
        add_prism_vert(prism, hf, r, cmin, 1, dx, dy, margin)
        for c in range(cmin + 1, cmax + 1):
            for i in range(2):
                add_prism_vert(prism, hf, r, c, i, dx, dy, margin)
                if prism[3][2] < zmin and prism[4][2] < zmin and prism[5][2] < zmin:
                    continue
                yield prism


def hfield_c(hf, gtype, pos, mat, size, rbound, margin=0.0, mesh=None, tolerance=1e-6, iterations=35):
    """mjc_ConvexHField: [(dist, pos (3,), normal (3,))] in world coordinates."""
    lpos, lmat = local_geom(hf, pos, mat)
    radius = rbound + margin
    s = hf.size
    if (s[0] < lpos[0] - radius or -s[0] > lpos[0] + radius or s[1] < lpos[1] - radius or
            -s[1] > lpos[1] + radius or s[2] < lpos[2] - radius or -s[3] > lpos[2] + radius):
        return []
    obj2 = make_obj(gtype, lpos, lmat, size, 0.0, mesh)
    box = support_box(obj2)
    xmin, xmax, ymin, ymax, zmin, zmax = box
    if (xmin - margin > s[0] or xmax + margin < -s[0] or ymin - margin > s[1] or ymax + margin < -s[1] or
            zmin - margin > s[2] or zmax + margin < -s[3]):
        return []
    cmin, cmax, rmin, rmax = subgrid(hf, box)
    obj2.margin = margin
    out = []
    obj1 = make_prism()
    for prism in prisms(hf, cmin, cmax, rmin, rmax, zmin, margin):
        obj1.prism = prism
        obj1.pos = [sum(v[k] for v in prism) * (1.0 / 6.0) for k in range(3)]   # mjc_center
        o2 = make_obj(gtype, lpos, lmat, size, margin, mesh)
        dist, st = mjc_ccd(obj1, o2, tolerance, iterations, 1, 0.0)
        if dist < 0 and st.nx:
            x1, x2 = np.array(st.x1[0]), np.array(st.x2[0])
            _, n = normalize3(list(x1 - x2))
            out.append((margin + dist, hf.mat @ (0.5 * (x1 + x2)) + hf.pos, hf.mat @ np.array(n)))
            if len(out) >= MAXCONPAIR:
                break
    return out
