# Ported from MuJoCo 3.10.0, src/engine/engine_collision_convex.c (mjc_penetration,
# maxContacts, mjc_Convex, mju_rotateFrame, mjc_isDistinctContact, mjc_PlaneConvex,
# addplanemesh). Copyright 2021 DeepMind Technologies Limited. Licensed under the Apache
# License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0). Modified: translated to
# Python as the float64 golden for the GPU kernels; control flow and arithmetic order kept.
"""Convex pairs by native CCD (mjc_Convex) and plane-mesh (mjc_PlaneConvex).

mjc_Convex: box/mesh pairs take up to 4 contacts from one CCD pass (polygon clipping); other
pairs without margin (cylinders, capsules against non-spheres) search for more contacts by
rotating both geoms by +-1e-3 rad about the two tangent axes of the first contact, keeping
new points farther than 1e-3 of the smaller bounding radius from earlier ones, at the first
contact's depth. Contacts are (dist, pos, normal)."""
import math

from .ccd_c import mjc_ccd
from .ccdobj import make_obj
from .cvec import add3, dot3, local_to_global, mat_mat, mat_t_vec, mat_vec, normalize3, sub3, make_frame
from .geoms import BOX, MESH, SPHERE

MAXPLANEMESH, TOLPLANEMESH = 3, 0.3


def penetration(obj1, obj2, ncon, margin, tolerance, iterations):
    dist, st = mjc_ccd(obj1, obj2, tolerance, iterations, ncon, 0.0)
    if dist >= 0:
        return []
    out = []
    for i in range(st.nx):
        x1, x2 = st.x1[i], st.x2[i]
        out.append((margin + dist, [0.5 * (x1[k] + x2[k]) for k in range(3)], normalize3(sub3(x1, x2))[1]))
    return out


def max_contacts(obj1, obj2):
    if obj1.margin > 0 or obj2.margin > 0:
        return 1
    if obj1.geom_type == BOX and obj2.geom_type == BOX:
        return 8
    if obj1.geom_type in (BOX, MESH) and obj2.geom_type in (BOX, MESH):
        return 4
    return 1


def _axis_quat_mat(axis, angle):
    s = math.sin(angle * 0.5)
    q = [math.cos(angle * 0.5), axis[0] * s, axis[1] * s, axis[2] * s]
    q00, q01, q02, q03 = q[0] * q[0], q[0] * q[1], q[0] * q[2], q[0] * q[3]
    q11, q12, q13, q22, q23, q33 = q[1] * q[1], q[1] * q[2], q[1] * q[3], q[2] * q[2], q[2] * q[3], q[3] * q[3]
    return [q00 + q11 - q22 - q33, 2 * (q12 - q03), 2 * (q13 + q02),
            2 * (q12 + q03), q00 - q11 + q22 - q33, 2 * (q23 - q01),
            2 * (q13 - q02), 2 * (q23 + q01), q00 - q11 - q22 + q33]


def _rotate_frame(origin, rot, obj):
    obj.mat = mat_mat(rot, obj.mat)
    rel = sub3(origin, obj.pos)
    vec = sub3(mat_vec(rot, rel), rel)
    obj.pos = sub3(obj.pos, vec)


def convex(g1, g2, margin, rbound1, rbound2, tolerance=1e-6, iterations=35):
    """mjc_Convex for two geoms given as (type, pos, mat, size, mesh); [(dist, pos, normal)]."""
    obj1, obj2 = make_obj(*g1[:4], margin, g1[4]), make_obj(*g2[:4], margin, g2[4])
    ncon_max = max_contacts(obj1, obj2)
    con = penetration(obj1, obj2, ncon_max, margin, tolerance, iterations)
    if ncon_max > 1:
        return con
    if len(con) == 1 and g1[0] != SPHERE and g2[0] != SPHERE:
        frame = make_frame(con[0][2])
        tol = 1e-3 * min(rbound1, rbound2)
        for axis in (frame[1], frame[2]):
            for angle in (-1e-3, 1e-3):
                rot = _axis_quat_mat(axis, angle)
                _rotate_frame(con[0][1], rot, obj1)
                invrot = [rot[0], rot[3], rot[6], rot[1], rot[4], rot[7], rot[2], rot[5], rot[8]]
                _rotate_frame(con[0][1], invrot, obj2)
                new = penetration(obj1, obj2, 1, margin, tolerance, iterations)
                if new and all(_dist3(c[1], new[0][1]) > tol for c in con):   # warm starts carry over
                    con.append((con[0][0], new[0][1], new[0][2]))
                obj1.pos, obj1.mat = list(map(float, g1[1])), [float(x) for x in g1[2].ravel()]
                obj2.pos, obj2.mat = list(map(float, g2[1])), [float(x) for x in g2[2].ravel()]
    return con


def plane_convex(plane_pos, plane_mat, g2, margin, rbound2):
    """mjc_PlaneConvex: the deepest vertex, then up to 2 more vertices around it within the
    margin band, at least 0.3 rbound from the first; g2 = (type, pos, mat, size, mesh)."""
    pm = [float(x) for x in plane_mat.ravel()]
    normal = [pm[2], pm[5], pm[8]]
    obj = make_obj(*g2[:4], 0.0, g2[4])
    d = [-pm[2], -pm[5], -pm[8]]
    first = _ccd_support_mesh(obj, d)
    dist = dot3(normal, sub3(first, list(plane_pos)))
    if dist > margin:
        return []
    pos = [first[i] + normal[i] * (-0.5 * dist) for i in range(3)]
    con = [(dist, pos, normal)]
    vert = obj.mesh.vert
    locdir = mat_t_vec(obj.mat, d)
    threshold = dot3(normal, sub3(obj.pos, list(plane_pos))) - margin
    g = obj.mesh.graph

    def add(v):
        pnt = local_to_global(obj.mat, [float(x) for x in v], obj.pos)
        if _dist3(pnt, con[0][1]) < TOLPLANEMESH * rbound2:
            return
        dd = dot3(normal, sub3(pnt, list(plane_pos)))
        con.append((dd, [pnt[i] + normal[i] * (-0.5 * dd) for i in range(3)], normal))

    if len(g) == 0:
        for i in range(len(vert)):
            if len(con) >= MAXPLANEMESH:
                break
            if locdir[0] * vert[i][0] + locdir[1] * vert[i][1] + locdir[2] * vert[i][2] > threshold and i != obj.meshindex:
                add(vert[i])
    elif obj.meshindex >= 0:
        numvert = int(g[0])
        i = int(g[2 + obj.meshindex])
        while int(g[2 + 2 * numvert + i]) >= 0 and len(con) < MAXPLANEMESH:
            v = vert[int(g[2 + numvert + int(g[2 + 2 * numvert + i])])]
            if locdir[0] * v[0] + locdir[1] * v[1] + locdir[2] * v[2] > threshold:
                add(v)
            i += 1
    return con


def _dist3(a, b):
    d = sub3(a, b)
    return math.sqrt(dot3(d, d))


def _ccd_support_mesh(obj, d):
    """mjccd_support for a mesh (margin 0): exhaustive search without a graph or below 10
    vertices (records the vertex id in meshindex), else hill-climbing from the first hull
    vertex (records the graph-local id)."""
    ld = mat_t_vec(obj.mat, d)
    vert, g = obj.mesh.vert, obj.mesh.graph
    if obj.support_kind == 'mesh':
        best, ibest = -1e10, -1
        for i, v in enumerate(vert):
            vd = ld[0] * v[0] + ld[1] * v[1] + ld[2] * v[2]
            if vd > best:
                best, ibest = vd, i
        obj.meshindex = ibest
    else:
        numvert = int(g[0])
        ibest = obj.meshindex if obj.meshindex >= 0 else 0
        v = vert[int(g[2 + numvert + ibest])]
        best = ld[0] * v[0] + ld[1] * v[1] + ld[2] * v[2]
        change = True
        while change:
            change = False
            i = int(g[2 + ibest])
            while int(g[2 + 2 * numvert + i]) >= 0:
                loc = int(g[2 + 2 * numvert + i])
                v = vert[int(g[2 + numvert + loc])]
                vd = ld[0] * v[0] + ld[1] * v[1] + ld[2] * v[2]
                if vd > best:
                    best, ibest, change = vd, loc, True
                i += 1
        obj.meshindex = ibest
        ibest = int(g[2 + numvert + ibest])
    return add3(mat_vec(obj.mat, [float(x) for x in vert[ibest]]), obj.pos)
