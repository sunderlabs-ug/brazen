# Ported from MuJoCo 3.10.0, src/engine/engine_collision_gjk.c (meshNormals, meshEdgeNormals,
# boxNormals, boxNormals2, boxEdgeNormals, boxFace, meshFace, alignedFaces, alignedFaceEdge,
# simplexDim). Copyright 2024 DeepMind Technologies Limited. Licensed under the Apache
# License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0). Modified: translated to
# Python as the float64 golden for the GPU kernels; control flow and arithmetic order kept.
"""Contact features of boxes and meshes for multi-contact: candidate face normals and edge
directions from the EPA face's vertex ids, and face polygons in world coordinates."""
import math

from .cvec import dot3, local_to_global, mat_vec, normalize3, sub3

MAX_POLYVERT = 150
FACE_TOL = 0.99999872
EDGE_TOL = 0.00159999931


def _intersect(a, b, n, m):
    out = []
    for i in range(n):
        for j in range(m):
            if a[i] == b[j]:
                out.append(a[i])
                if len(out) == 2:
                    return out
    return out


def mesh_normals(obj, dim, v1, v2, v3):
    """(normals, polygon ids)."""
    mesh = obj.mesh
    pm = mesh.polymap
    if dim == 3:
        edge = _intersect(pm[v1], pm[v2], len(pm[v1]), len(pm[v2]))
        if not edge:
            return [], []
        face = _intersect(edge, pm[v3], len(edge), len(pm[v3]))
        if not face:
            return [], []
        return [mat_vec(obj.mat, list(mesh.polynormal[face[0]]))], [face[0]]
    if dim == 2:
        edge = _intersect(pm[v1], pm[v2], len(pm[v1]), len(pm[v2]))
        return [mat_vec(obj.mat, list(mesh.polynormal[e])) for e in edge], list(edge)
    if dim == 1:
        ids = [int(x) for x in pm[v1][:MAX_POLYVERT]]
        return [mat_vec(obj.mat, list(mesh.polynormal[i])) for i in ids], ids
    return [], []


def mesh_edge_normals(obj, dim, v1, v2, v1i):
    """(unit edge directions, edge end points) at an edge (dim 2) or vertex (dim 1)."""
    if dim == 2:
        return [normalize3(sub3(v2, v1))[1]], [list(v2)]
    if dim == 1:
        mesh = obj.mesh
        res, ends = [], []
        for idx in mesh.polymap[v1i][:MAX_POLYVERT]:
            pv = mesh.polyvert[idx]
            for j in range(len(pv)):
                if pv[j] == v1i:
                    k = len(pv) - 1 if j == 0 else j - 1
                    end = local_to_global(obj.mat, [float(x) for x in mesh.vert[pv[k]]], obj.pos)
                    ends.append(end)
                    res.append(normalize3(sub3(end, v1))[1])
                    break
        return res, ends
    return [], []


def _box_normals2(mat, n):
    local = [mat[0] * n[0] + mat[3] * n[1] + mat[6] * n[2], mat[1] * n[0] + mat[4] * n[1] + mat[7] * n[2],
             mat[2] * n[0] + mat[5] * n[1] + mat[8] * n[2]]
    s = 1 / math.sqrt(dot3(local, local))
    local = [s * local[0], s * local[1], s * local[2]]
    for i, nrm in enumerate(([1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1])):
        if dot3(local, nrm) > FACE_TOL:
            return [mat_vec(mat, [float(x) for x in nrm])], [i]
    return [], []


def box_normals(obj, dim, v1, v2, v3, d):
    mat = obj.mat
    if dim == 3:
        b = [int(bool(v1 & m) and bool(v2 & m) and bool(v3 & m)) - int(not (v1 & m) and not (v2 & m) and not (v3 & m))
             for m in (1, 2, 4)]
        res = [mat_vec(mat, [float(x) for x in b])]
        ind = [2 * a for a in range(3) if b[a]]
        if b[0] + b[1] + b[2] == -1:
            ind[0] += 1
        return (res, ind[:1]) if len(ind) == 1 else _box_normals2(mat, d)
    if dim == 2:
        b = [int(bool(v1 & m) and bool(v2 & m)) - int(not (v1 & m) and not (v2 & m)) for m in (1, 2, 4)]
        res, ind = [], []
        for a in range(3):
            if b[a]:
                e = [0.0, 0.0, 0.0]
                e[a] = float(b[a])
                if a == 2:   # C writes the z normal at res + 3 whatever c is
                    while len(res) < 2:
                        res.append(None)
                    res[1] = mat_vec(mat, e)
                else:
                    res.append(mat_vec(mat, e))
                ind.append(2 * a + (0 if b[a] > 0 else 1))
        return (res[:2], ind) if len(ind) == 2 else _box_normals2(mat, d)
    if dim == 1:
        s = [1.0 if v1 & m else -1.0 for m in (1, 2, 4)]
        res = [mat_vec(mat, [s[0], 0.0, 0.0]), mat_vec(mat, [0.0, s[1], 0.0]), mat_vec(mat, [0.0, 0.0, s[2]])]
        return res, [0 if s[0] > 0 else 1, 2 if s[1] > 0 else 3, 4 if s[2] > 0 else 5]
    return [], []


def box_edge_normals(obj, dim, v1, v2, v1i):
    if dim == 2:
        return [normalize3(sub3(v2, v1))[1]], [list(v2)]
    if dim == 1:
        sz = obj.size
        x, y, z = (sz[0] if v1i & 1 else -sz[0]), (sz[1] if v1i & 2 else -sz[1]), (sz[2] if v1i & 4 else -sz[2])
        ends = [local_to_global(obj.mat, p, obj.pos) for p in ([-x, y, z], [x, -y, z], [x, y, -z])]
        return [normalize3(sub3(e, v1))[1] for e in ends], ends
    return [], []


BOX_FACES = (((1, 1, 1), (1, 1, -1), (1, -1, -1), (1, -1, 1)), ((-1, 1, -1), (-1, 1, 1), (-1, -1, 1), (-1, -1, -1)),
             ((-1, 1, -1), (1, 1, -1), (1, 1, 1), (-1, 1, 1)), ((-1, -1, 1), (1, -1, 1), (1, -1, -1), (-1, -1, -1)),
             ((-1, 1, 1), (1, 1, 1), (1, -1, 1), (-1, -1, 1)), ((1, 1, -1), (-1, 1, -1), (-1, -1, -1), (1, -1, -1)))


def box_face(obj, idx):
    sz = obj.size
    return [local_to_global(obj.mat, [s[0] * sz[0], s[1] * sz[1], s[2] * sz[2]], obj.pos) for s in BOX_FACES[idx]]


def mesh_face(obj, idx):
    pv = obj.mesh.polyvert[idx][:MAX_POLYVERT]
    return [local_to_global(obj.mat, [float(x) for x in obj.mesh.vert[pv[i]]], obj.pos) for i in range(len(pv) - 1, -1, -1)]


def aligned_faces(v, w):
    for i in range(len(v)):
        for j in range(len(w)):
            if dot3(v[i], w[j]) < -FACE_TOL:
                return i, j
    return None


def aligned_face_edge(edge, face):
    for i in range(len(face)):
        for j in range(len(edge)):
            if abs(dot3(edge[j], face[i])) < EDGE_TOL:
                return j, i
    return None


def simplex_dim(ids, pts):
    """C's simplexDim on (ids, points) lists; may move the third vertex into the second slot."""
    a, b, c = ids
    if a != b:
        return (2 if (c == a or c == b) else 3), ids, pts
    if a != c:
        return 2, [a, c, c], [pts[0], pts[2], pts[2]]
    return 1, ids, pts
