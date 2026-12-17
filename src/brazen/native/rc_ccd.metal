// mjc_ccd, mjc_penetration and mjc_Convex: float32 twin of brazen/collision/ccd_c.py and
// convex_c.py, ported from MuJoCo 4.0.1 src/engine/engine_collision_gjk.c (mjc_ccd, inflate)
// and engine_collision_convex.c (mjc_penetration, maxContacts, mjc_Convex). Copyright 2021-2024
// DeepMind Technologies Limited, Apache License 2.0 (http://www.apache.org/licenses/LICENSE-2.0);
// modified: float32, Metal. With MuJoCo 4's default flags no supported pair reaches mjc_Convex's
// perturbation passes (they remain only for single-contact pairs without spheres, which the
// supported types do not form: capsule-capsule and capsule-box are closed-form).

inline bool is_polytope(int t) { return t == G_BOX || t == G_MESH; }
inline bool is_round(int t) { return t == G_SPHERE || t == G_CAPSULE; }
inline bool has_face(int t) { return t == G_BOX || t == G_MESH || t == G_CYLINDER; }

// maxContacts with native CCD and multiccd enabled
inline int max_contacts(thread const Geom &g1, thread const Geom &g2) {
    if (g1.type == G_BOX && g2.type == G_BOX) return 8;
    bool f1 = has_face(g1.type), f2 = has_face(g2.type), e1 = g1.type == G_CAPSULE, e2 = g2.type == G_CAPSULE;
    if (f1 && f2) return 4;
    if ((e1 && f2) || (f1 && e2) || (e1 && e2)) return 2;
    return 1;
}

// GJK phase of mjc_ccd. Spheres (a point), capsules (a segment) and geoms with a margin (the
// margin-free shape) first get a shallow pass: GJK distance less the radii and margins; returns
// true when that decided the pair (st.dist set, CCD_MAX when apart, witnesses inflated; st.simplex
// holds the shrunk shapes' supports for multi-contact). Otherwise st holds the GJK result on the
// full shapes. One loop over both passes keeps a single inlined copy of GJK.
inline bool ccd_gjk_phase(thread const Meshes &M, thread Status &st, thread Geom &g1, thread Geom &g2) {
    bool shrink = is_round(g1.type) || is_round(g2.type) || g1.margin > 0.0f || g2.margin > 0.0f;
    float m1 = g1.margin, m2 = g2.margin, full1 = 0.0f, full2 = 0.0f;
    for (int pass = shrink ? 0 : 1; pass < 2; ++pass) {
        if (pass == 0) {
            full1 = 0.5f * m1; full2 = 0.5f * m2; g1.margin = 0.0f; g2.margin = 0.0f;
            if (is_round(g1.type)) { full1 += g1.size.x; g1.shrink = g1.type == G_SPHERE ? SHRINK_POINT : SHRINK_LINE; }
            if (is_round(g2.type)) { full2 += g2.size.x; g2.shrink = g2.type == G_SPHERE ? SHRINK_POINT : SHRINK_LINE; }
            st.dist_cutoff = full1 + full2;
        }
        gjk(M, st, g1, g2);
        if (pass == 1) return false;
        st.dist_cutoff = 0.0f;
        g1.margin = m1; g2.margin = m2; g1.shrink = SHRINK_NONE; g2.shrink = SHRINK_NONE;
        if (st.dist > st.tolerance) {
            float3 d = st.x2 - st.x1;
            float len = sqrt(dot(d, d));
            float3 n = len < RC_MINVAL ? float3(1.0f, 0.0f, 0.0f) : d * (1.0f / len);
            if (full1 != 0.0f) st.x1 = st.x1 + n * full1;
            if (full2 != 0.0f) st.x2 = st.x2 - n * full2;
            st.dist -= full1 + full2;
            if (st.dist > 0.0f) st.dist = CCD_MAX;
            return true;
        }
        st.gjk_iterations = 0; st.x1 = g1.pos; st.x2 = g2.pos;
    }
    return false;
}

inline void ccd_init(thread Status &st, thread const Geom &g1, thread const Geom &g2, float tol, int iterations) {
    st.x1 = g1.pos; st.x2 = g2.pos; st.gjk_iterations = 0; st.tolerance = tol; st.max_iterations = iterations;
    st.dist_cutoff = 0.0f; st.nx = 0; st.nsimplex = 0; st.dist = 0.0f; st.separated = false;
}

// mjc_ccd for penetration (dist_cutoff 0): witness pairs into w1, w2 with distances wd; returns
// their count (0 when apart); EPA_OVERFLOW when the polytope ran out of space. to_epa: whether
// GJK left the pair to EPA.
inline int mjc_ccd_once(thread const Meshes &M, thread Geom &g1, thread Geom &g2, float tol, int iterations, int ncon,
                        thread float *wd, thread float3 *w1, thread float3 *w2, thread bool &to_epa) {
    Status st;
    to_epa = false;
    ccd_init(st, g1, g2, tol, iterations);
    if (ccd_gjk_phase(M, st, g1, g2)) {
        w1[0] = st.x1; w2[0] = st.x2; wd[0] = st.dist;
        if (!(st.dist < 0.0f)) return 0;
        return ncon > 1 && st.nsimplex > 0 ? multicontact(M, st, g1, g2, ncon, w1, w2, wd) : 1;
    }
    w1[0] = st.x1; w2[0] = st.x2; wd[0] = st.dist;
    if (!(st.dist <= tol && st.nsimplex > 1 && !st.separated)) return st.dist < 0.0f ? 1 : 0;
    to_epa = true;
    st.dist = 0.0f;
    Polytope P;
    P.nv = 0; P.nf = 0; P.nmap = 0; P.nfree = 0; P.status = 0;
    bool allow_p2 = st.nsimplex != 2;   // polytope3 may fall back to an edge unless it came from one
    int ret = st.nsimplex == 2 ? polytope2(M, P, st, g1, g2) : (st.nsimplex == 3 ? POLY_TO_3 : polytope4(M, P, st, g1, g2));
    for (int hop = 0; hop < 3 && (ret == POLY_TO_3 || ret == POLY_TO_2) && P.status != EPA_OVERFLOW; ++hop) {
        if (ret == POLY_TO_3) ret = polytope3(M, P, st, g1, g2, allow_p2);
        else { ret = polytope2(M, P, st, g1, g2); allow_p2 = false; }
    }
    if (P.status == EPA_OVERFLOW) return EPA_OVERFLOW;
    if (ret != 0) { wd[0] = 0.0f; return 0; }
    int face = epa(M, P, st, g1, g2);
    if (face == EPA_OVERFLOW) return EPA_OVERFLOW;
    if (face < 0) { wd[0] = 0.0f; return 0; }
    for (int k = 0; k < 3; ++k) st.simplex[k] = P.verts[P.faces[face].v[k]];   // the face's supports
    st.nsimplex = 3;
    w1[0] = st.x1; w2[0] = st.x2; wd[0] = st.dist;
    return ncon > 1 ? multicontact(M, st, g1, g2, ncon, w1, w2, wd) : 1;
}

// mjc_ccd with the float32 touching fallback (rc_touch.metal) for polytope pairs: when EPA's
// depth exceeds the overlap bound, or EPA found nothing although the geoms overlap, rerun with
// geom 2 moved deeper by `shift`. The witnesses w2 stay at the moved geom (their difference
// gives a well-conditioned normal); distances are corrected; the caller moves w2 back by -shift.
inline int mjc_ccd(thread const Meshes &M, thread Geom &g1, thread Geom &g2, float tol, int iterations, int ncon,
                   thread float *wd, thread float3 *w1, thread float3 *w2, thread float3 &shift) {
    shift = float3(0.0f);
    float depth = 0.0f;
    int nw = 0;
    for (int attempt = 0; attempt < 2; ++attempt) {   // one call site of the CCD
        bool to_epa;
        nw = mjc_ccd_once(M, g1, g2, tol, iterations, ncon, wd, w1, w2, to_epa);
        if (attempt == 1 || nw == EPA_OVERFLOW || !to_epa || !is_polytope(g1.type) || !is_polytope(g2.type)) break;
        float3 u;
        float bound = touch_overlap(M, g1, g2, nw > 0 ? w1[0] - w2[0] : float3(0.0f), u), scale = max(g1.rbound, g2.rbound);
        float deepest = CCD_MAX;
        for (int i = 0; i < nw; ++i) deepest = min(deepest, wd[i]);
        bool deep = nw > 0 && -deepest > bound + RC_TOUCH_TOL * scale;
        bool missed = nw == 0 && bound > -RC_TOUCH_TOL * scale;
        if (!deep && !missed) break;
        depth = RC_TOUCH_SHIFT * scale;
        shift = -u * depth;
        g2.pos = g2.pos + shift;
    }
    g2.pos = g2.pos - shift;
    for (int i = 0; i < max(nw, 1); ++i) wd[i] += depth;
    return nw;
}

// mjc_penetration: contacts (margin + dist, midpoint, normal x1 - x2) when the CCD distance is
// negative; returns their count or EPA_OVERFLOW.
inline int penetration(thread const Meshes &M, thread Geom &g1, thread Geom &g2, float margin, float limit, float tol,
                       int iterations, int ncon, thread PairContacts &C) {
    float wd[MC_MAXW];
    float3 w1[MC_MAXW], w2[MC_MAXW], shift;
    int n = mjc_ccd(M, g1, g2, tol, iterations, ncon, wd, w1, w2, shift);
    if (n == EPA_OVERFLOW) return EPA_OVERFLOW;
    float deepest = CCD_MAX;
    for (int i = 0; i < n; ++i) deepest = min(deepest, wd[i]);
    if (!(deepest < 0.0f)) return 0;
    int before = C.n;
    for (int i = 0; i < n; ++i) {
        float3 d = w1[i] - w2[i];
        float len = sqrt(dot(d, d));
        np_add(C, margin + wd[i], (w1[i] + w2[i] - shift) * 0.5f, len < RC_MINVAL ? float3(1.0f, 0.0f, 0.0f) : d * (1.0f / len), limit);
    }
    return C.n - before;
}

// mjc_Convex: one CCD pass with the pair's contact budget (see the header on perturbation).
inline void convex(thread const Meshes &M, Geom g1, Geom g2, float margin, float limit, float tol, int iterations,
                   thread PairContacts &C) {
    ccd_reset(g1, margin); ccd_reset(g2, margin);
    if (penetration(M, g1, g2, margin, limit, tol, iterations, max_contacts(g1, g2), C) == EPA_OVERFLOW) C.n = EPA_OVERFLOW;
}
