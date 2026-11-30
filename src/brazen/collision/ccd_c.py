# Ported from MuJoCo 3.10.0, src/engine/engine_collision_gjk.c (epa, inflate, mjc_ccd).
# Copyright 2024 DeepMind Technologies Limited. Licensed under the Apache License, Version 2.0
# (http://www.apache.org/licenses/LICENSE-2.0). Modified: translated to Python as the float64
# golden for the GPU kernels; control flow and arithmetic order kept.
"""mjc_ccd: GJK, then (in penetration) the EPA polytope and expansion, then multi-contact
for box/mesh pairs. Spheres and capsules are first shrunk to a point / segment: a shallow
contact is the GJK distance less the radii; a deep one reruns GJK + EPA on the full shapes."""
import math

from .ccdobj import epa_support
from .cvec import MAX_LIMIT, dot3, normalize3, sub3
from .epa_c import MINEPATOL, Polytope, attach_face, epa_witness, horizon, polytope2, polytope3, polytope4
from .geoms import CAPSULE, SPHERE
from .gjk_c import CCDStatus, discrete_geoms, gjk
from .multi_c import multicontact


def epa(status, pt, obj1, obj2):
    upper = upper2 = MAX_LIMIT
    face = None
    discrete = discrete_geoms(obj1, obj2)
    tolerance = MINEPATOL if discrete else status.tolerance
    kmax = min(status.max_iterations, 1000)
    k = 0
    while k < kmax:
        pface = face
        lower2 = MAX_LIMIT
        for f in pt.map:
            if f.dist2 < lower2:
                face, lower2 = f, f.dist2
        if lower2 > upper2 or face is None:
            face = pface
            break
        if lower2 <= 0:
            break
        lower = math.sqrt(lower2)
        pt.verts.append(epa_support(obj1, obj2, face.v, lower))
        wi = len(pt.verts) - 1
        w = pt.verts[wi]
        upper_k = dot3(face.v, w.vert) / lower
        if upper_k < upper:
            upper, upper2 = upper_k, upper_k * upper_k
        if upper - lower < tolerance:
            if k == 0 and upper < lower - 1e-10:
                face = None
            break
        if discrete and any(w.index1 == v.index1 and w.index2 == v.index2 for v in pt.verts[:-1]):
            break
        pt.w = w.vert
        horizon(pt, face)
        if len(pt.horizon) < 3:
            face = None
            break
        nfaces, nedges = len(pt.faces), len(pt.horizon)
        if nedges > pt.max_faces - nfaces:
            break                                   # C warns: out of memory for faces
        for i, (h_index, h_edge) in enumerate(pt.horizon):
            cur, nxt = nfaces + i, nfaces + (i + 1) % nedges
            hf = pt.faces[h_index]
            v1, v2 = hf.verts[h_edge], hf.verts[(h_edge + 1) % 3]
            hf.adj[h_edge] = cur
            prev = nfaces + nedges - 1 if i == 0 else cur - 1
            dist2 = attach_face(pt, wi, v2, v1, prev, h_index, nxt)
            if dist2 == 0:
                face = None
                break
            if lower2 <= dist2 <= upper2:
                pt.faces[-1].index = len(pt.map)
                pt.map.append(pt.faces[-1])
        pt.horizon = []
        if not pt.map or face is None:
            break
        k += 1
    status.epa_iterations = k
    if face is not None:
        status.dist, x1, x2 = epa_witness(pt, face)
        status.x1, status.x2, status.nx = [x1], [x2], 1
    else:
        status.nx, status.dist = 0, 0.0
    return face


def inflate(status, margin1, margin2):
    _, n = normalize3(sub3(status.x2[0], status.x1[0]))
    if margin1:
        status.x1[0] = [status.x1[0][i] + margin1 * n[i] for i in range(3)]
    if margin2:
        status.x2[0] = [status.x2[0][i] - margin2 * n[i] for i in range(3)]
    status.dist -= margin1 + margin2


def mjc_ccd(obj1, obj2, tolerance, max_iterations, max_contacts, dist_cutoff):
    """(signed distance, status) of two CCD objects; status.x1/x2 hold status.nx witness pairs."""
    st = CCDStatus(tolerance, max_iterations, max_contacts, dist_cutoff)
    st.x1, st.x2 = [list(obj1.pos)], [list(obj2.pos)]
    if SPHERE in (obj1.geom_type, obj2.geom_type) or CAPSULE in (obj1.geom_type, obj2.geom_type):
        saved = [(o.support_kind, o.margin) for o in (obj1, obj2)]
        full = [0.0, 0.0]
        for i, o in enumerate((obj1, obj2)):
            if o.geom_type in (SPHERE, CAPSULE):
                full[i] = o.size[0] + 0.5 * o.margin
                o.support_kind, o.margin = ('point' if o.geom_type == SPHERE else 'line'), 0.0
        st.dist_cutoff += full[0] + full[1]
        gjk(st, obj1, obj2)
        st.dist_cutoff = dist_cutoff
        for o, (kind, margin) in zip((obj1, obj2), saved):
            o.support_kind, o.margin = kind, margin
        if st.dist > st.tolerance:
            inflate(st, full[0], full[1])
            if st.dist > st.dist_cutoff:
                st.dist = MAX_LIMIT
            return st.dist, st
        if not max_contacts:
            st.nx, st.dist = 0, 0.0
            return 0.0, st
        st.gjk_iterations = 0
        st.x1, st.x2 = [list(obj1.pos)], [list(obj2.pos)]
    gjk(st, obj1, obj2)
    if not max_contacts:
        return st.dist, st
    if st.dist <= tolerance and st.nsimplex > 1:
        st.dist = 0.0
        pt = Polytope(max_faces=6 * max_iterations)
        builder = {2: polytope2, 3: polytope3}.get(st.nsimplex, polytope4)
        ret = builder(pt, st, obj1, obj2)
        st.epa_status = ret
        if not ret:
            face = epa(st, pt, obj1, obj2)
            if max_contacts > 1 and face is not None:
                multicontact(pt, face, st, obj1, obj2)
    return st.dist, st

