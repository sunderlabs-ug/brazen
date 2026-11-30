# Ported from MuJoCo 4.0.1, src/engine/engine_collision_convex.c (mjc_penetration,
# maxContacts, mjc_Convex, mju_rotateFrame, mjc_isDistinctContact, mjc_PlaneConvex, hull4f,
# area4f). Copyright 2021 DeepMind Technologies Limited. Licensed under the Apache License,
# Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0). Modified: translated to Python as
# the float64 golden for the GPU kernels; control flow and arithmetic order kept.
"""Convex pairs by native CCD (mjc_Convex) and plane-mesh (mjc_PlaneConvex), with MuJoCo 4's
default flags (native CCD, multiccd on).

mjc_Convex: pairs of flat-faced geoms (boxes, meshes, cylinders) take up to 4 contacts, and a
capsule against those up to 2, from one CCD pass (polygon clipping, multi_c.py). Only the
remaining pairs without spheres or ellipsoids (capsule-capsule) search for more contacts by
rotating both geoms by +-1e-3 rad about the two tangent axes of the first contact, keeping new
points farther than 1e-3 of the smaller bounding radius from earlier ones, at the first
contact's depth. Contacts are (dist, pos, normal)."""
import math

from .ccd_c import mjc_ccd
from .ccdobj import geom_support, make_obj
from .cvec import cross3, dot3, local_to_global, mat_mat, mat_t_vec, mat_vec, normalize3, norm3, sub3, make_frame
from .geoms import BOX, CAPSULE, CYLINDER, ELLIPSOID, MESH, SPHERE


def penetration(obj1, obj2, ncon, margin, tolerance, iterations):
    dist, st = mjc_ccd(obj1, obj2, tolerance, iterations, ncon, 0.0)
    if dist >= 0:
        return []
    out = []
    for i in range(st.nx):
        x1, x2 = st.x1[i], st.x2[i]
        out.append((margin + st.dist[i], [0.5 * (x1[k] + x2[k]) for k in range(3)], normalize3(sub3(x1, x2))[1]))
    return out


def max_contacts(obj1, obj2):
    """maxContacts with native CCD and multiccd enabled (MuJoCo 4 defaults)."""
    t1, t2 = obj1.geom_type, obj2.geom_type
    if t1 == BOX and t2 == BOX:
        return 8
    face1, face2 = t1 in (BOX, MESH, CYLINDER), t2 in (BOX, MESH, CYLINDER)
    if face1 and face2:
        return 4
    edge1, edge2 = t1 == CAPSULE, t2 == CAPSULE
    if (edge1 and face2) or (face1 and edge2) or (edge1 and edge2):
        return 2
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
    ell1, ell2 = g1[0] in (SPHERE, ELLIPSOID), g2[0] in (SPHERE, ELLIPSOID)
    con = penetration(obj1, obj2, ncon_max, margin, tolerance, iterations)
    if ncon_max > 1 or ell1 or ell2:
        return con
    if len(con) == 1:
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


def _hull4f(vert, idx, a):
    """hull4f: up to 4 polygon positions of maximum area, anchored at position a."""
    n = len(idx)
    b, c, d = (a + 1) % n, (a + 2) % n, (a + 3) % n
    res = [a, b, c, d]
    if n <= 4:
        return res[:n]
    area = lambda a_, b_, c_, d_: 0.5 * norm3(cross3(sub3(vert[idx[a_]], vert[idx[c_]]),   # noqa: E731
                                                     sub3(vert[idx[b_]], vert[idx[d_]])))
    m = area(a, b, c, d)
    while True:
        d_next = (d + 1) % n
        m_next = area(a, b, c, d_next)
        if m_next <= m:
            break
        d, m = d_next, m_next
        res = [a, b, c, d]
        while True:
            c_next = (c + 1) % n
            m_next = area(a, b, c_next, d)
            if m_next <= m:
                break
            c, m = c_next, m_next
            res = [a, b, c, d]
        while True:
            b_next = (b + 1) % n
            m_next = area(a, b_next, c, d)
            if m_next <= m:
                break
            b, m = b_next, m_next
            res = [a, b, c, d]
    return res


def plane_convex(plane_pos, plane_mat, g2, margin, rbound2):
    """mjc_PlaneConvex: the deepest vertex, then the other vertices (at most 4 in all, the
    largest-area quadrilateral) of the mesh polygon facing the plane most directly, within the
    margin and below the mesh centre; g2 = (type, pos, mat, size, mesh)."""
    pm = [float(x) for x in plane_mat.ravel()]
    normal, pos1 = [pm[2], pm[5], pm[8]], [float(x) for x in plane_pos]
    obj = make_obj(*g2[:4], 0.0, g2[4])
    v = geom_support(obj, [-pm[2], -pm[5], -pm[8]])
    dist = dot3(normal, sub3(v, pos1))
    if dist > margin:
        return []
    con = [(dist, [v[i] + normal[i] * (-0.5 * dist) for i in range(3)], normal)]
    mesh = obj.mesh
    if not len(mesh.polyvert) or obj.vertindex < 0:
        return con
    local_normal = mat_t_vec(obj.mat, normal)
    best_poly, best_dot = -1, 1.0
    for idx in mesh.polymap[obj.vertindex]:
        ndot = dot3(list(mesh.polynormal[idx]), local_normal)
        if ndot < best_dot:
            best_dot, best_poly = ndot, int(idx)
    if best_poly < 0:
        return con
    pv = [int(x) for x in mesh.polyvert[best_poly]]
    a = next((i for i, x in enumerate(pv) if x == obj.vertindex), 0)
    verts = [[float(x) for x in mesh.vert[i]] for i in range(len(mesh.vert))]
    for k in _hull4f(verts, pv, a)[1:]:
        pnt = local_to_global(obj.mat, verts[pv[k]], obj.pos)
        vdist = dot3(normal, sub3(pnt, pos1))
        if vdist > margin or dot3(normal, sub3(pnt, obj.pos)) > 0:
            continue
        con.append((vdist, [pnt[i] + normal[i] * (-0.5 * vdist) for i in range(3)], normal))
    return con


def _dist3(a, b):
    d = sub3(a, b)
    return math.sqrt(dot3(d, d))
