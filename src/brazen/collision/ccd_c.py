# Ported from MuJoCo 4.0.1, src/engine/engine_collision_gjk.c (mjc_ccd).
# Copyright 2024 DeepMind Technologies Limited. Licensed under the Apache License, Version 2.0
# (http://www.apache.org/licenses/LICENSE-2.0). Modified: translated to Python as the float64
# golden for the GPU kernels; control flow and arithmetic order kept.
"""mjc_ccd: GJK, then (in penetration) the EPA polytope and expansion, then multi-contact.
Spheres, capsules and geoms with a margin are first shrunk (to a point, a segment, the margin-free
shape): a shallow contact is the GJK distance less the radii and margins, inflated back, and
multi-contact when requested; a deep one reruns GJK + EPA on the full shapes."""
from .cvec import MAX_LIMIT
from .epa_c import NOCONTACT, epa, make_polytope, polytope2, polytope3, polytope4
from .geoms import CAPSULE, SPHERE
from .gjk_c import MAXCONPAIR, CCDStatus, gjk
from .multi_c import inflate, multicontact


def _min_dist(st):
    return min(st.dist[:max(1, st.nx)])


def mjc_ccd(obj1, obj2, tolerance, max_iterations, max_contacts, dist_cutoff):
    """(signed distance, status) of two CCD objects; status.x1/x2/dist hold status.nx witness pairs."""
    st = CCDStatus(tolerance, max_iterations, min(max_contacts, MAXCONPAIR), dist_cutoff)
    st.x1, st.x2 = [list(obj1.pos)], [list(obj2.pos)]
    shrink = SPHERE in (obj1.geom_type, obj2.geom_type) or CAPSULE in (obj1.geom_type, obj2.geom_type) \
        or obj1.margin > 0 or obj2.margin > 0
    if shrink:
        saved = [(o.support_kind, o.margin) for o in (obj1, obj2)]
        full = [0.0, 0.0]
        for i, o in enumerate((obj1, obj2)):
            full[i] = 0.5 * o.margin
            o.margin = 0.0
            if o.geom_type == SPHERE:
                full[i] += o.size[0]
                o.support_kind = 'point'
            elif o.geom_type == CAPSULE:
                full[i] += o.size[0]
                o.support_kind = 'line'
        st.dist_cutoff += full[0] + full[1]
        gjk(st, obj1, obj2)
        st.dist_cutoff = dist_cutoff
        for o, (kind, margin) in zip((obj1, obj2), saved):
            o.support_kind, o.margin = kind, margin
        if st.dist[0] > st.tolerance:
            inflate(st.nx, st.x1, st.x2, st.dist, full[0], full[1])
            if st.dist[0] > st.dist_cutoff:
                st.dist[0] = MAX_LIMIT
            elif max_contacts > 1 and st.dist[0] < 0 and obj1.nsupp > 0:
                multicontact(obj1, obj2, st)
                return _min_dist(st), st
            return st.dist[0], st
        if not max_contacts:
            st.nx, st.dist[0] = 0, 0.0
            return 0.0, st
        st.gjk_iterations = 0
        st.x1, st.x2 = [list(obj1.pos)], [list(obj2.pos)]
    gjk(st, obj1, obj2)
    if not max_contacts:
        return st.dist[0], st
    if st.dist[0] <= tolerance and obj1.nsupp > 1 and not st.separated:
        gjk_dist = st.dist[0]
        st.dist[0] = 0.0
        pt = make_polytope(max_iterations)
        builder = {2: polytope2, 3: lambda *a: polytope3(*a, True)}.get(obj1.nsupp, polytope4)
        ret = builder(pt, st, obj1, obj2)
        st.epa_status = ret
        if not ret:
            face = epa(st, pt, obj1, obj2)
            if max_contacts > 1 and face is not None:
                multicontact(obj1, obj2, st)
            if face is None and dist_cutoff > 0 and st.epa_status == NOCONTACT:
                st.nx, st.dist[0] = 1, gjk_dist
    return _min_dist(st), st
