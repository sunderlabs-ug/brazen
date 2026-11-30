# Ported from MuJoCo 4.0.1, src/engine/engine_collision_convex.c (mjc_initCCDObj and the
# support functions) and engine_collision_gjk.c (support, gjkSupport, epaSupport).
# Copyright 2021 DeepMind Technologies Limited. Licensed under the Apache License, Version 2.0
# (http://www.apache.org/licenses/LICENSE-2.0). Modified: translated to Python as the float64
# golden for the GPU kernels; arithmetic order kept.
"""Convex objects for MuJoCo's native CCD: support points of spheres, capsules, cylinders,
boxes and meshes (exhaustive search below 10 vertices or without a graph, else hill-climbing
from the cached vertex), and the Minkowski-difference support with half the pair margin."""
import math
from dataclasses import dataclass, field

from .cvec import MINVAL, MINVAL2, local_to_global, mat_t_vec, sub3
from .geoms import BOX, CAPSULE, CYLINDER, MESH, SPHERE

HILLCLIMB_MIN = 10


@dataclass
class CCDObj:
    geom_type: int
    pos: list
    mat: list            # row-major 9
    size: list
    margin: float
    mesh: object = None  # geoms.Mesh
    vertindex: int = -1
    meshindex: int = -1
    support_kind: str = ''
    nsupp: int = 0                                                   # simplex / EPA face support points
    suppvert: list = field(default_factory=lambda: [None] * 4)       # on this object
    suppind: list = field(default_factory=lambda: [-1] * 4)          # their vertex ids (box corner, mesh vertex, cylinder cap)


def make_obj(geom_type, pos, mat, size, margin, mesh=None):
    """mjc_initCCDObj for a geom at pos, mat (3x3 array or row-major 9)."""
    mat = [float(x) for x in (mat.ravel() if hasattr(mat, 'ravel') else mat)]
    obj = CCDObj(int(geom_type), [float(x) for x in pos], mat, [float(x) for x in size], float(margin), mesh)
    if obj.geom_type == MESH:
        obj.support_kind = 'mesh' if (len(mesh.graph) == 0 or len(mesh.vert) < HILLCLIMB_MIN) else 'hillclimb'
    else:
        obj.support_kind = {SPHERE: 'sphere', CAPSULE: 'capsule', CYLINDER: 'cylinder', BOX: 'box'}[obj.geom_type]
    return obj


def _mesh_exhaustive(obj, ld):
    vert = obj.mesh.vert
    best, imax = -3.4028234663852886e38, 0   # -FLT_MAX
    if obj.vertindex >= 0:
        imax = obj.vertindex
        v = vert[imax]
        best = ld[0] * v[0] + ld[1] * v[1] + ld[2] * v[2]
    for i, v in enumerate(vert):
        d = ld[0] * v[0] + ld[1] * v[1] + ld[2] * v[2]
        if d > best:
            best, imax = d, i
    obj.vertindex = imax
    return [float(x) for x in vert[imax]]


def _mesh_hillclimb(obj, ld):
    g, vert = obj.mesh.graph, obj.mesh.vert
    numvert = int(g[0])
    edgeadr, globalid, localid = 2, 2 + numvert, 2 + 2 * numvert
    dot = lambda i: ld[0] * vert[i][0] + ld[1] * vert[i][1] + ld[2] * vert[i][2]   # noqa: E731
    cell = [int(x > 0.4) - int(x < -0.4) + 1 for x in ld]
    seed = int(obj.mesh.extrema[cell[0] * 9 + cell[1] * 3 + cell[2]])
    if obj.meshindex >= 0:
        imax = seed if dot(int(g[globalid + seed])) > dot(int(g[globalid + obj.meshindex])) else obj.meshindex
    else:
        imax = seed
    best, prev = dot(int(g[globalid + imax])), -1
    while imax != prev:
        prev = imax
        i = int(g[edgeadr + imax])
        while True:
            sub = int(g[localid + i])
            if sub < 0:
                break
            d = dot(int(g[globalid + sub]))
            if d > best:
                best, imax = d, sub
            i += 1
    obj.meshindex = imax
    obj.vertindex = int(g[globalid + imax])
    return [float(x) for x in vert[obj.vertindex]]


def geom_support(obj, d):
    """obj->support(res, obj, dir): support point along unit direction d (no margin)."""
    k, mat, pos, size = obj.support_kind, obj.mat, obj.pos, obj.size
    if k == 'prism':   # mjc_prism_support: best vertex of the bottom (d_z < 0) or the top triangle
        start = 0 if d[2] < 0 else 3
        best_i, best = start, None
        for i in range(start, start + 3):
            v = obj.prism[i]
            t = v[0] * d[0] + v[1] * d[1] + v[2] * d[2]
            if best is None or t > best:
                best, best_i = t, i
        return list(obj.prism[best_i])
    if k == 'point':
        return list(pos)
    if k == 'line':
        dot = mat[2] * d[0] + mat[5] * d[1] + mat[8] * d[2]
        scl = size[1] if dot >= 0 else -size[1]
        return [mat[2] * scl + pos[0], mat[5] * scl + pos[1], mat[8] * scl + pos[2]]
    if k == 'sphere':
        r = size[0]
        return [r * d[0] + pos[0], r * d[1] + pos[1], r * d[2] + pos[2]]
    ld = mat_t_vec(mat, d)
    if k == 'capsule':
        loc = [ld[0] * size[0], ld[1] * size[0], ld[2] * size[0]]
        loc[2] += size[1] if ld[2] >= 0 else -size[1]
    elif k == 'cylinder':
        n2 = ld[0] * ld[0] + ld[1] * ld[1]
        scl = size[0] / math.sqrt(n2) if n2 >= MINVAL2 else 0.0
        loc = [scl * ld[0], scl * ld[1], size[1] if ld[2] >= 0 else -size[1]]
        obj.vertindex = 0 if ld[2] >= 0 else 1
    elif k == 'box':
        loc = [size[i] if ld[i] >= 0 else -size[i] for i in range(3)]
        obj.vertindex = (1 if loc[0] > 0 else 0) | (2 if loc[1] > 0 else 0) | (4 if loc[2] > 0 else 0)
    elif k == 'mesh':
        loc = _mesh_exhaustive(obj, ld)
    else:
        loc = _mesh_hillclimb(obj, ld)
    return local_to_global(mat, loc, pos)


@dataclass
class Vertex:
    vert: list
    vert1: list
    vert2: list
    index1: int
    index2: int


def support(obj1, obj2, d, dneg):
    """Minkowski-difference support S_1(d) - S_2(-d), each inflated by half its margin."""
    v1 = geom_support(obj1, d)
    if obj1.margin > 0:
        m = 0.5 * obj1.margin
        v1 = [v1[0] + d[0] * m, v1[1] + d[1] * m, v1[2] + d[2] * m]
    v2 = geom_support(obj2, dneg)
    if obj2.margin > 0:
        m = 0.5 * obj2.margin
        v2 = [v2[0] + dneg[0] * m, v2[1] + dneg[1] * m, v2[2] + dneg[2] * m]
    return Vertex(sub3(v1, v2), v1, v2, obj1.vertindex, obj2.vertindex)


def gjk_support(obj1, obj2, x_k, x_norm):
    inv = 1 / x_norm
    dneg = [inv * x_k[0], inv * x_k[1], inv * x_k[2]]
    return support(obj1, obj2, [-1 * dneg[0], -1 * dneg[1], -1 * dneg[2]], dneg)


def epa_support(pt, obj1, obj2, d, dnorm):
    """Support point along d appended to the polytope; returns its index."""
    dr, dneg = [1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]
    if dnorm > MINVAL:
        dr = [d[0] / dnorm, d[1] / dnorm, d[2] / dnorm]
        dneg = [-1 * dr[0], -1 * dr[1], -1 * dr[2]]
    pt.verts.append(support(obj1, obj2, dr, dneg))
    return len(pt.verts) - 1
