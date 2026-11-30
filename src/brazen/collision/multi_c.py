# Ported from MuJoCo 4.0.1, src/engine/engine_collision_gjk.c (mjc_multicontact, polygonClip,
# hull4, area4, planeNormal, halfspace, witnessOnFace, geomEdgeNormals, inflate). Copyright 2024
# DeepMind Technologies Limited. Licensed under the Apache License, Version 2.0
# (http://www.apache.org/licenses/LICENSE-2.0). Modified: translated to Python as the float64
# golden for the GPU kernels; control flow and arithmetic order kept.
"""Multi-contact of MuJoCo's native CCD: from the support points behind the first contact, the
features (face, edge, vertex) of both geoms, a facing face pair (or an edge against a face), and
the incident polygon clipped against the reference face; points beyond the margin are dropped,
more than four pruned to the quadrilateral of largest area. Boxes, meshes, cylinders (16-gon caps,
side lines) and capsules (their axis)."""
from .cvec import MINVAL, cross3, dot3, norm3, normalize3, scl3, sub3
from .features_c import (FACE_TOL, aligned_face_edge, aligned_faces, box_edge_normals, box_face, box_normals,
                         capsule_edge_normals, cylinder_edge, cylinder_edge_normals, cylinder_face, cylinder_normals,
                         mesh_edge_normals, mesh_face, mesh_normals, simplex_dim)
from .geoms import BOX, CAPSULE, CYLINDER, MESH


def inflate(nx, x1, x2, dist, margin1, margin2, normal=None):
    """Witness pairs moved apart by the margins along normal (x2 - x1 of the first when None)."""
    if not margin1 and not margin2:
        return
    n = list(normal) if normal is not None else normalize3(sub3(x2[0], x1[0]))[1]
    for i in range(nx):
        if margin1:
            x1[i] = [x1[i][k] + n[k] * margin1 for k in range(3)]
        if margin2:
            x2[i] = [x2[i][k] + n[k] * -margin2 for k in range(3)]
        if dist is not None:
            dist[i] -= margin1 + margin2


def _area4(h, a, b, c, d):
    return 0.5 * norm3(cross3(sub3(h[a], h[c]), sub3(h[b], h[d])))


def hull4(h):
    """Indices of the maximum-area quadrilateral of a convex polygon (C's rotating search)."""
    n = len(h)
    a, b, c, d = 0, 1, 2, 3
    res = [0, 1, 2, 3]
    m = _area4(h, a, b, c, d)
    while a < n:
        while True:
            d_next = (d + 1) % n
            m_next = _area4(h, a, b, c, d_next)
            if m_next <= m:
                break
            d, m = d_next, m_next
            res = [a, b, c, d]
            while True:
                c_next = (c + 1) % n
                m_next = _area4(h, a, b, c_next, d)
                if m_next <= m:
                    break
                c, m = c_next, m_next
                res = [a, b, c, d]
            while True:
                b_next = (b + 1) % n
                m_next = _area4(h, a, b_next, c, d)
                if m_next <= m:
                    break
                b, m = b_next, m_next
                res = [a, b, c, d]
        if b == a:
            b = (b + 1) % n
            if c == b:
                c = (c + 1) % n
                if d == c:
                    d = (d + 1) % n
        a += 1
    return res


def _plane_normal(v1, v2, n):
    _, res = normalize3(cross3(sub3(v2, v1), sub3([v1[0] + n[0], v1[1] + n[1], v1[2] + n[2]], v1)))
    return res, dot3(res, v1)


def _halfspace(a, n, p):
    return dot3(sub3(p, a), n) > -MINVAL


def _witness(v, p, n, d):
    """witnessOnFace: (w1 on the face, w2 = w1 - dist d, dist)."""
    s = -dot3(sub3(v, p), n)
    w1 = [v[i] + n[i] * s for i in range(3)]
    dist = dot3(sub3(w1, v), d)
    return w1, [w1[i] + d[i] * -dist for i in range(3)], dist


def polygon_clip(face1, face2, n, d, nconmax, margin):
    """Clip polygon face2 by face1 (normal n; no vertices: a plane); [(w1, w2, dist)]."""
    nface1, nface2 = len(face1), len(face2)
    if nface1 != 0 and nface1 < 3:
        return []
    planes = [_plane_normal(face1[i], face1[(i + 1) % nface1], n) for i in range(nface1)]
    polygon = [list(p) for p in face2]
    for e in range(nface1):
        pn, _ = planes[e]
        clipped = []
        npoly = len(polygon)
        for i in range(npoly):
            P, Q = polygon[i], polygon[i + 1] if i < npoly - 1 else polygon[0]
            in1, in2 = _halfspace(face1[e], pn, P), _halfspace(face1[e], pn, Q)
            if not in1 and not in2:
                continue
            if in1 and in2:
                clipped.append(list(Q))
                continue
            distP, distQ = dot3(sub3(P, face1[e]), pn), dot3(sub3(Q, face1[e]), pn)
            denom = distP - distQ
            if denom != 0.0:
                t = distP / denom
                if 0.0 <= t <= 1.0:
                    pq = sub3(Q, P)
                    clipped.append([P[k] + pq[k] * t for k in range(3)])
            if in2:
                clipped.append(list(Q))
        polygon = clipped
    anchor = face1[0]
    polygon = [p for p in polygon if dot3(sub3(p, anchor), n) <= margin]
    if len(polygon) < 1:
        return []
    if nconmax < 5 and len(polygon) > 4:
        return [_witness(polygon[i], anchor, n, d) for i in hull4(polygon)]
    if nface2 == 2 and len(polygon) > 2:
        best1, best2, dmax = 0, 1, 0.0
        for i in range(len(polygon)):
            for j in range(i + 1, len(polygon)):
                diff = sub3(polygon[j], polygon[i])
                d2 = dot3(diff, diff)
                if d2 > dmax:
                    dmax, best1, best2 = d2, i, j
        return [_witness(polygon[best1], anchor, n, d), _witness(polygon[best2], anchor, n, d)]
    return [_witness(p, anchor, n, d) for p in polygon[:nconmax]]


def _normals(obj, dim, vi, d):
    t = obj.geom_type
    if t == BOX:
        return box_normals(obj, dim, vi, d)
    if t == MESH:
        return mesh_normals(obj, dim, vi)
    if t == CYLINDER:
        return cylinder_normals(obj, dim, vi)
    return [], []


def _edges(obj, dim, v, vi, x):
    t = obj.geom_type
    if t == BOX:
        return box_edge_normals(obj, dim, v, vi)
    if t == MESH:
        return mesh_edge_normals(obj, dim, v, vi)
    if t == CYLINDER:
        return cylinder_edge_normals(obj, dim)
    if t == CAPSULE:
        return capsule_edge_normals(obj, v, x)
    return [], []


def _face(obj, idx):
    t = obj.geom_type
    if t == BOX:
        return box_face(obj, idx)
    if t == MESH:
        return mesh_face(obj, idx)
    return cylinder_face(obj, idx)


def _triface(obj):
    s1, s2 = (1 if obj.nsupp > 1 else 0), (2 if obj.nsupp > 2 else 0)
    vi = [obj.suppind[0], obj.suppind[s1], obj.suppind[s2]]
    v = [list(obj.suppvert[0]), list(obj.suppvert[s1]), list(obj.suppvert[s2])]
    return vi, v, simplex_dim(vi, v)


def multicontact(obj1, obj2, st):
    """mjc_multicontact on the first witness pair in st (planes do not reach it: plane pairs have
    their own colliders); replaces st's witness pairs when it finds more contacts."""
    if obj1.nsupp < 1 or obj2.nsupp < 1:
        return
    for o in (obj1, obj2):
        if o.geom_type == MESH and not len(o.mesh.polyvert):
            return
    vi1, v1, nface1 = _triface(obj1)
    vi2, v2, nface2 = _triface(obj2)
    x1, x2 = st.x1[0], st.x2[0]
    d, dir_neg = sub3(x2, x1), sub3(x1, x2)
    n1, idx1 = _normals(obj1, nface1, vi1, dir_neg)
    n2, idx2 = _normals(obj2, nface2, vi2, d)
    edgecon1 = edgecon2 = False
    res = aligned_faces(n1, n2, d, FACE_TOL)
    if res is None:
        order = (1, 2)
        if (nface2 < nface1 or not n2) and nface2 < 3 and n1:
            order = (2, 1)
        for k in order:
            if k == 1 and nface1 < 3 and n2:
                edge, ends1 = _edges(obj1, nface1, v1, vi1, x1)
                res = aligned_face_edge(edge, n2, d)
                if res is not None:
                    edgecon1 = True
                    break
            elif k == 2 and nface2 < 3 and n1:
                edge, ends2 = _edges(obj2, nface2, v2, vi2, x2)
                res = aligned_face_edge(edge, n1, dir_neg)
                if res is not None:
                    edgecon2 = True
                    break
        if not edgecon1 and not edgecon2:
            return
    i, j = res
    if edgecon1:
        f1 = cylinder_edge(obj1, n2[j]) if obj1.geom_type == CYLINDER else [list(v1[0]), ends1[i]]
        if not f1:
            return
    else:
        f1 = _face(obj1, idx1[j] if edgecon2 else idx1[i])
    if edgecon2:
        f2 = cylinder_edge(obj2, n1[j]) if obj2.geom_type == CYLINDER else [list(v2[0]), ends2[i]]
        if not f2:
            return
    else:
        f2 = _face(obj2, idx2[j])
    margin1 = 0.5 * obj1.margin if obj1.geom_type != CAPSULE else 0.0
    margin2 = 0.5 * obj2.margin if obj2.geom_type != CAPSULE else 0.0
    margin = margin1 + margin2
    if edgecon1:   # face2 is the reference: witnesses come back as (x2, x1)
        normal = scl3(n2[j], -1.0)
        out = [(b, a, dist) for a, b, dist in polygon_clip(f2, f1, n2[j], normal, st.max_contacts, margin)]
    elif edgecon2:
        normal = n1[j]
        out = polygon_clip(f1, f2, n1[j], scl3(n1[j], -1.0), st.max_contacts, margin)
    else:
        normal = scl3(n2[j], -1.0)
        out = polygon_clip(f1, f2, n1[i], list(n2[j]), st.max_contacts, margin)
    if not out:
        return
    st.x1 = [a for a, _, _ in out]
    st.x2 = [b for _, b, _ in out]
    st.dist = [dist for _, _, dist in out]
    st.nx = len(out)
    inflate(st.nx, st.x1, st.x2, st.dist, margin1, margin2, normal)
