# Ported from MuJoCo 4.0.1, src/engine/engine_collision_gjk.c (meshNormals, meshEdgeNormals,
# cylinderNormals, boxNormals, boxNormals2, boxEdgeNormals, cylinderEdgeNormals, cylinderEdge,
# capsuleEdgeNormals, cylinderFace, boxFace, meshFace, planeNormals, alignedFaces,
# alignedFaceEdge, simplexDim). Copyright 2024 DeepMind Technologies Limited. Licensed under the
# Apache License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0). Modified: translated
# to Python as the float64 golden for the GPU kernels; control flow and arithmetic order kept.
"""Contact features for multi-contact: candidate face normals and edge directions from the
support points' vertex ids (box corners, mesh vertices, cylinder caps), and face polygons in
world coordinates (a cylinder cap as a 16-gon)."""
import math

from .cvec import MINVAL, dot3, local_to_global, mat_vec, norm3, normalize3, sub3

FACE_TOL = 0.996
EDGE_TOL = 0.0888

COS16 = (1.000000000000000, 0.923879532511287, 0.707106781186548, 0.382683432365090, 0.000000000000000,
         -0.382683432365090, -0.707106781186547, -0.923879532511287, -1.000000000000000, -0.923879532511287,
         -0.707106781186548, -0.382683432365090, 0.000000000000000, 0.382683432365090, 0.707106781186547,
         0.923879532511287)
SIN16 = (0.000000000000000, 0.382683432365090, 0.707106781186547, 0.923879532511287, 1.000000000000000,
         0.923879532511287, 0.707106781186548, 0.382683432365090, 0.000000000000000, -0.382683432365090,
         -0.707106781186547, -0.923879532511287, -1.000000000000000, -0.923879532511287, -0.707106781186548,
         -0.382683432365090)


def _intersect(a, b):
    out = []
    for x in a:
        for y in b:
            if x == y:
                out.append(x)
                if len(out) == 2:
                    return out
    return out


def mesh_normals(obj, dim, vi):
    """(normals, polygon ids)."""
    mesh, pm = obj.mesh, obj.mesh.polymap
    if dim == 3:
        edge = _intersect(pm[vi[0]], pm[vi[1]])
        if not edge:
            return [], []
        face = _intersect(edge, pm[vi[2]])
        if not face:
            return [], []
        return [mat_vec(obj.mat, list(mesh.polynormal[face[0]]))], [face[0]]
    if dim == 2:
        edge = _intersect(pm[vi[0]], pm[vi[1]])
        return [mat_vec(obj.mat, list(mesh.polynormal[e])) for e in edge], list(edge)
    if dim == 1:
        ids = [int(x) for x in pm[vi[0]]]
        return [mat_vec(obj.mat, list(mesh.polynormal[i])) for i in ids], ids
    return [], []


def _gvert(obj, i):
    return local_to_global(obj.mat, [float(x) for x in obj.mesh.vert[i]], obj.pos)


def mesh_edge_normals(obj, dim, v, vi):
    """(unit edge directions, edge end points); v[0] (and v[1]) become the vertices' world points."""
    v[0] = _gvert(obj, vi[0])
    if dim == 2:
        v[1] = _gvert(obj, vi[1])
        return [normalize3(sub3(v[1], v[0]))[1]], [list(v[1])]
    if dim == 1:
        mesh, res, ends = obj.mesh, [], []
        for idx in mesh.polymap[vi[0]]:
            pv = mesh.polyvert[idx]
            for j in range(len(pv)):
                if pv[j] == vi[0]:
                    end = _gvert(obj, pv[len(pv) - 1 if j == 0 else j - 1])
                    ends.append(end)
                    res.append(normalize3(sub3(end, v[0]))[1])
                    break
        return res, ends
    return [], []


def cylinder_normals(obj, dim, vi):
    if dim == 1:
        return [mat_vec(obj.mat, [0.0, 0.0, -1.0 if vi[0] else 1.0])], [vi[0]]
    return [], []


def _box_normals2(mat, n):
    local = [mat[0] * n[0] + mat[3] * n[1] + mat[6] * n[2], mat[1] * n[0] + mat[4] * n[1] + mat[7] * n[2],
             mat[2] * n[0] + mat[5] * n[1] + mat[8] * n[2]]
    s = 1 / math.sqrt(dot3(local, local))
    local = [local[0] * s, local[1] * s, local[2] * s]
    for i, nrm in enumerate(([1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1])):
        if dot3(local, nrm) > FACE_TOL:
            return [mat_vec(mat, [float(x) for x in nrm])], [i]
    return [], []


def box_normals(obj, dim, vi, d):
    mat = obj.mat
    if dim == 3:
        b = [int(bool(vi[0] & m) and bool(vi[1] & m) and bool(vi[2] & m))
             - int(not (vi[0] & m) and not (vi[1] & m) and not (vi[2] & m)) for m in (1, 2, 4)]
        ind = [2 * a for a in range(3) if b[a]]
        if len(ind) != 1:
            return _box_normals2(mat, d)
        if b[0] + b[1] + b[2] == -1:
            ind[0] += 1
        return [mat_vec(mat, [float(x) for x in b])], ind
    if dim == 2:
        b = [int(bool(vi[0] & m) and bool(vi[1] & m)) - int(not (vi[0] & m) and not (vi[1] & m)) for m in (1, 2, 4)]
        res, ind = [], []
        for a in range(3):
            if b[a]:
                e = [0.0, 0.0, 0.0]
                e[a] = float(b[a])
                res.append(mat_vec(mat, e))
                ind.append(2 * a + (0 if b[a] > 0 else 1))
        return (res, ind) if ind else _box_normals2(mat, d)
    if dim == 1:
        s = [1.0 if vi[0] & m else -1.0 for m in (1, 2, 4)]
        res = [mat_vec(mat, [s[0], 0.0, 0.0]), mat_vec(mat, [0.0, s[1], 0.0]), mat_vec(mat, [0.0, 0.0, s[2]])]
        return res, [0 if s[0] > 0 else 1, 2 if s[1] > 0 else 3, 4 if s[2] > 0 else 5]
    return [], []


def _corner(obj, i):
    sz = obj.size
    return [sz[0] if i & 1 else -sz[0], sz[1] if i & 2 else -sz[1], sz[2] if i & 4 else -sz[2]]


def box_edge_normals(obj, dim, v, vi):
    x, y, z = _corner(obj, vi[0])
    v[0] = local_to_global(obj.mat, [x, y, z], obj.pos)
    if dim == 2:
        v[1] = local_to_global(obj.mat, _corner(obj, vi[1]), obj.pos)
        return [normalize3(sub3(v[1], v[0]))[1]], [list(v[1])]
    if dim == 1:
        ends = [local_to_global(obj.mat, p, obj.pos) for p in ([-x, y, z], [x, -y, z], [x, y, -z])]
        return [normalize3(sub3(e, v[0]))[1] for e in ends], ends
    return [], []


def _axis(obj):
    return [obj.mat[2], obj.mat[5], obj.mat[8]]


def cylinder_edge_normals(obj, dim):
    return ([_axis(obj)], []) if dim in (1, 2) else ([], [])


def cylinder_edge(obj, normal):
    """The cylinder's side line facing the colliding face (normal); [] when the face normal is
    along the axis."""
    radius, halflen, axis = obj.size[0], obj.size[1], _axis(obj)
    a = -dot3(normal, axis)
    proj = [normal[i] + a * axis[i] for i in range(3)]
    n = norm3(proj)
    if n < MINVAL:
        return []
    scl = -radius / n
    center = [obj.pos[i] + scl * proj[i] for i in range(3)]
    return [[center[i] - halflen * axis[i] for i in range(3)], [center[i] + halflen * axis[i] for i in range(3)]]


def capsule_edge_normals(obj, v, w):
    """The capsule axis through witness w: (axis, [end]); v[0] becomes the other end."""
    res = _axis(obj)
    pr = dot3(sub3(w, obj.pos), res)
    length = obj.size[1]
    v[0] = [w[i] + res[i] * (-pr - length) for i in range(3)]
    return [res], [[w[i] + res[i] * (-pr + length) for i in range(3)]]


def cylinder_face(obj, idx):
    sgn = -1.0 if idx else 1.0
    r, h = obj.size[0], obj.size[1]
    return [local_to_global(obj.mat, [COS16[i] * r, -SIN16[i] * r * sgn, sgn * h], obj.pos) for i in range(16)]


BOX_FACES = (((1, 1, 1), (1, 1, -1), (1, -1, -1), (1, -1, 1)), ((-1, 1, -1), (-1, 1, 1), (-1, -1, 1), (-1, -1, -1)),
             ((-1, 1, -1), (1, 1, -1), (1, 1, 1), (-1, 1, 1)), ((-1, -1, 1), (1, -1, 1), (1, -1, -1), (-1, -1, -1)),
             ((-1, 1, 1), (1, 1, 1), (1, -1, 1), (-1, -1, 1)), ((1, 1, -1), (-1, 1, -1), (-1, -1, -1), (1, -1, -1)))


def box_face(obj, idx):
    sz = obj.size
    return [local_to_global(obj.mat, [s[0] * sz[0], s[1] * sz[1], s[2] * sz[2]], obj.pos) for s in BOX_FACES[idx]]


def mesh_face(obj, idx):
    pv = obj.mesh.polyvert[idx]
    return [_gvert(obj, pv[i]) for i in range(len(pv) - 1, -1, -1)]


def aligned_faces(v, w, d, face_tol):
    """Most anti-parallel pair (i, j) of normals facing each other along d, or None."""
    found, best = None, -face_tol
    dir_tol = EDGE_TOL * norm3(d)
    for i in range(len(v)):
        if dot3(v[i], d) >= -dir_tol:
            continue
        for j in range(len(w)):
            if dot3(w[j], d) <= dir_tol:
                continue
            tmp = dot3(v[i], w[j])
            if tmp < best:
                best, found = tmp, (i, j)
    return found


def aligned_face_edge(edge, face, d):
    """(edge j, face i) of an edge perpendicular to a face facing along d, or None."""
    for i in range(len(face)):
        if dot3(face[i], d) <= MINVAL:
            continue
        for j in range(len(edge)):
            if abs(dot3(edge[j], face[i])) < EDGE_TOL:
                return j, i
    return None


def simplex_dim(vi, v):
    """C's simplexDim on (ids, points); may move the third vertex into the second slot (in place)."""
    if vi[0] != vi[1]:
        return 2 if (vi[2] == vi[0] or vi[2] == vi[1]) else 3
    if vi[0] != vi[2]:
        vi[1], v[1] = vi[2], v[2]
        return 2
    return 1
