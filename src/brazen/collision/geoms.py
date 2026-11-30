"""Collision geometry and contact parameters of every geom, exported from a compiled MjModel.

Mesh geoms keep MuJoCo's own collision data: the vertices of the compiled (convex) mesh in
the geom frame, the vertex adjacency graph used for hill-climbing support queries, and the
polygon faces used for multi-contact.
"""
from dataclasses import dataclass

import mujoco as mj
import numpy as np

PLANE, HFIELD, SPHERE, CAPSULE, ELLIPSOID, CYLINDER, BOX, MESH = range(8)   # mjtGeom
SUPPORTED = (PLANE, HFIELD, SPHERE, CAPSULE, CYLINDER, BOX, MESH)   # HFIELD pairs: rc_hfield.metal


@dataclass(frozen=True)
class Mesh:
    vert: np.ndarray          # (n, 3) in the geom frame
    graph: np.ndarray         # MuJoCo mesh_graph block (empty when MuJoCo stores none)
    polynormal: np.ndarray    # (P, 3)
    polyvert: tuple           # P arrays of vertex indices
    polymap: tuple            # n arrays: polygons around each vertex
    extrema: np.ndarray       # (27,) hill-climb seeds: graph-local vertex per 3x3x3 direction cell


@dataclass(frozen=True)
class CollisionGeoms:
    type: np.ndarray
    size: np.ndarray          # (G, 3)
    rbound: np.ndarray
    aabb: np.ndarray          # (G, 6) centre, half extents in the geom frame
    contype: np.ndarray
    conaffinity: np.ndarray
    condim: np.ndarray
    priority: np.ndarray
    solmix: np.ndarray
    solref: np.ndarray        # (G, 2)
    solimp: np.ndarray        # (G, 5)
    friction: np.ndarray      # (G, 3)
    margin: np.ndarray
    gap: np.ndarray
    mesh: dict                # geom index -> Mesh (shared objects for geoms on one mesh)


def _mesh(m, i):
    a, n = m.mesh_vertadr[i], m.mesh_vertnum[i]
    g = m.mesh_graphadr[i]
    graph = np.array([], int) if g < 0 else m.mesh_graph[g:g + 2 + 3 * m.mesh_graph[g] + 6 * m.mesh_graph[g + 1]]
    pa, pn = m.mesh_polyadr[i], m.mesh_polynum[i]
    polyvert = tuple(m.mesh_polyvert[m.mesh_polyvertadr[p]:m.mesh_polyvertadr[p] + m.mesh_polyvertnum[p]].copy()
                     for p in range(pa, pa + pn))
    polymap = tuple(m.mesh_polymap[m.mesh_polymapadr[v]:m.mesh_polymapadr[v] + m.mesh_polymapnum[v]].copy()
                    for v in range(a, a + n))
    return Mesh(vert=m.mesh_vert[a:a + n].astype(np.float64), graph=np.asarray(graph, int),
                polynormal=m.mesh_polynormal[pa:pa + pn].astype(np.float64), polyvert=polyvert, polymap=polymap,
                extrema=np.asarray(m.mesh_extrema).reshape(-1)[27 * i:27 * i + 27].astype(int))


def export_geoms(m, name='model'):
    bad = [g for g in range(m.ngeom) if m.geom_type[g] not in SUPPORTED and (m.geom_contype[g] or m.geom_conaffinity[g])]
    if bad:
        raise ValueError(f'{name}: unsupported collision geom types {sorted({int(m.geom_type[g]) for g in bad})}')
    if m.npair:
        raise ValueError(f'{name}: unsupported model feature: explicit contact pairs')
    meshes = {}
    mesh = {}
    for g in range(m.ngeom):
        if m.geom_type[g] == MESH:
            i = int(m.geom_dataid[g])
            meshes.setdefault(i, _mesh(m, i))
            mesh[g] = meshes[i]
    return CollisionGeoms(
        type=m.geom_type.copy(), size=m.geom_size.copy(), rbound=m.geom_rbound.copy(), aabb=m.geom_aabb.copy(),
        contype=m.geom_contype.copy(), conaffinity=m.geom_conaffinity.copy(), condim=m.geom_condim.copy(),
        priority=m.geom_priority.copy(), solmix=m.geom_solmix.copy(), solref=m.geom_solref.copy(),
        solimp=m.geom_solimp.copy(), friction=m.geom_friction.copy(), margin=m.geom_margin.copy(),
        gap=m.geom_gap.copy(), mesh=mesh)


assert (PLANE, CYLINDER, BOX, MESH) == tuple(int(t) for t in (mj.mjtGeom.mjGEOM_PLANE, mj.mjtGeom.mjGEOM_CYLINDER,
                                                               mj.mjtGeom.mjGEOM_BOX, mj.mjtGeom.mjGEOM_MESH))
