# Ported from MuJoCo 3.10.0, src/engine/engine_collision_gjk.c (multicontact, polygonClip,
# polygonQuad and helpers). Copyright 2024 DeepMind Technologies Limited. Licensed under the
# Apache License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0). Modified: translated
# to Python as the float64 golden for the GPU kernels; control flow and arithmetic order kept.
"""Multi-contact of MuJoCo's native CCD for box and mesh pairs: the features (face, edge,
vertex) behind the EPA face, a matching face pair (or edge and face), and the incident
polygon clipped against the reference face; more than four points are pruned to the
quadrilateral of largest area."""
from .cvec import MAX_LIMIT, MINVAL, add3, cross3, dot3, norm3, normalize3, scl3, sub3
from .features_c import (aligned_face_edge, aligned_faces, box_edge_normals, box_face, box_normals,
                         mesh_edge_normals, mesh_face, mesh_normals, simplex_dim)
from .geoms import BOX, MESH

MAXCONPAIR = 50


def _area4(a, b, c, d):
    ad, db, bc, ca = sub3(d, a), sub3(b, d), sub3(c, b), sub3(a, c)
    return 0.5 * norm3(add3(cross3(ad, db), cross3(bc, ca)))


def polygon_quad(poly):
    """Indices of the maximum-area quadrilateral (C's rotating search)."""
    n = len(poly)
    nxt = lambda i: 0 if i == n - 1 else i + 1   # noqa: E731
    a, b, c, d = 0, 1, 2, 3
    res = [a, b, c, d]
    m = _area4(poly[a], poly[b], poly[c], poly[d])
    while a < n:
        while True:
            m_next = _area4(poly[a], poly[b], poly[c], poly[nxt(d)])
            if m_next <= m:
                break
            m, d = m_next, nxt(d)
            res = [a, b, c, d]
            while True:
                m_next = _area4(poly[a], poly[b], poly[nxt(c)], poly[d])
                if m_next <= m:
                    break
                m, c = m_next, nxt(c)
                res = [a, b, c, d]
            while True:
                m_next = _area4(poly[a], poly[nxt(b)], poly[c], poly[d])
                if m_next <= m:
                    break
                m, b = m_next, nxt(b)
                res = [a, b, c, d]
        if b == a:
            b = nxt(b)
            if c == b:
                c = nxt(c)
                if d == c:
                    d = nxt(d)
        a += 1
    return res


def _plane_normal(v1, v2, n):
    _, res = normalize3(cross3(sub3(v2, v1), sub3(add3(v1, n), v1)))
    return res, dot3(res, v1)


def polygon_clip(status, face1, face2, n, d):
    """Clip polygon face2 against face1 (normal n); witness pairs (x2 on the clipped polygon,
    x1 = x2 - d) into status."""
    nface1, nface2 = len(face1), len(face2)
    if nface1 < 3:
        return
    planes = [_plane_normal(face1[i], face1[(i + 1) % nface1], n) for i in range(nface1)]
    polygon = [list(p) for p in face2]
    for e in range(nface1):
        pn, pd = planes[e]
        clipped = []
        npoly = len(polygon)
        for i in range(npoly):
            P, Q = polygon[i], polygon[i + 1] if i < npoly - 1 else polygon[0]
            in1 = dot3(sub3(P, face1[e]), pn) > -MINVAL
            in2 = dot3(sub3(Q, face1[e]), pn) > -MINVAL
            if not in1 and not in2:
                continue
            if in1 and in2:
                clipped.append(list(Q))
                continue
            ab = sub3(Q, P)
            temp = dot3(pn, ab)
            t = MAX_LIMIT if temp == 0.0 else (pd - dot3(pn, P)) / temp
            if 0.0 <= t <= 1.0:
                clipped.append([P[0] + t * ab[0], P[1] + t * ab[1], P[2] + t * ab[2]])
            if in2:
                clipped.append(list(Q))
        polygon = clipped
    if len(polygon) < 1:
        return
    if status.max_contacts < 5 and len(polygon) > 4:
        pts = [polygon[i] for i in polygon_quad(polygon)]
    elif len(polygon) > MAXCONPAIR:
        pts = polygon[:MAXCONPAIR]
    elif nface2 == 2 and len(polygon) > 2:
        best1, best2, dmax = 0, 1, 0.0
        for i in range(len(polygon)):
            for j in range(i + 1, len(polygon)):
                diff = sub3(polygon[j], polygon[i])
                d2 = dot3(diff, diff)
                if d2 > dmax:
                    dmax, best1, best2 = d2, i, j
        pts = [polygon[best1], polygon[best2]]
    else:
        pts = polygon
    status.x2 = [list(p) for p in pts]
    status.x1 = [sub3(p, d) for p in pts]
    status.nx = len(pts)


def _normals(obj, dim, ids, d):
    if obj.geom_type == BOX:
        return box_normals(obj, dim, ids[0], ids[1], ids[2], d)
    if obj.geom_type == MESH:
        return mesh_normals(obj, dim, ids[0], ids[1], ids[2])
    return [], []


def _edges(obj, dim, pts, ids):
    if obj.geom_type == BOX:
        return box_edge_normals(obj, dim, pts[0], pts[1], ids[0])
    if obj.geom_type == MESH:
        return mesh_edge_normals(obj, dim, pts[0], pts[1], ids[0])
    return [], []


def _face(obj, idx):
    return box_face(obj, idx) if obj.geom_type == BOX else mesh_face(obj, idx)


def multicontact(pt, face, status, obj1, obj2):
    for o in (obj1, obj2):
        if o.geom_type == MESH and not len(o.mesh.polyvert):
            return
    vs = [pt.verts[i] for i in face.verts]
    nface1, ids1, p1 = simplex_dim([v.index1 for v in vs], [v.vert1 for v in vs])
    nface2, ids2, p2 = simplex_dim([v.index2 for v in vs], [v.vert2 for v in vs])
    d = sub3(status.x2[0], status.x1[0])
    dneg = sub3(status.x1[0], status.x2[0])
    n1, idx1 = _normals(obj1, nface1, ids1, dneg)
    n2, idx2 = _normals(obj2, nface2, ids2, d)
    edgecon1 = edgecon2 = False
    res = aligned_faces(n1, n2)
    if res is None:
        if nface1 < 3 and nface1 <= nface2:
            n1, ends = _edges(obj1, nface1, p1, ids1)
            res = aligned_face_edge(n1, n2)
            if res is None:
                return
            edgecon1 = True
        elif nface2 < 3:
            n2, ends = _edges(obj2, nface2, p2, ids2)
            res = aligned_face_edge(n2, n1)
            if res is None:
                return
            edgecon2 = True
        else:
            return
    i, j = res
    if edgecon1:
        f1 = [list(vs[0].vert1), ends[i]]
    else:
        f1 = _face(obj1, idx1[j] if edgecon2 else idx1[i])
    if edgecon2:
        f2 = [list(vs[0].vert2), ends[i]]
    else:
        f2 = _face(obj2, idx2[j])
    if edgecon1:
        polygon_clip(status, f2, f1, n2[j], scl3(n2[j], -norm3(d)))
        status.x1, status.x2 = status.x2, status.x1
        return
    if edgecon2:
        polygon_clip(status, f1, f2, n1[j], scl3(n1[j], -norm3(d)))
        return
    polygon_clip(status, f1, f2, n1[i], scl3(n2[j], norm3(d)))
