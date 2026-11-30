// mjc_ccd, mjc_penetration and mjc_Convex: float32 twin of brazen/collision/ccd_c.py and
// convex_c.py, ported from MuJoCo 3.10.0 src/engine/engine_collision_gjk.c (mjc_ccd, inflate)
// and engine_collision_convex.c (mjc_penetration, maxContacts, mjc_Convex, mju_rotateFrame).
// Copyright 2021-2024 DeepMind Technologies Limited, Apache License 2.0
// (http://www.apache.org/licenses/LICENSE-2.0); modified: float32, Metal.

inline bool is_polytope(int t) { return t == G_BOX || t == G_MESH; }
inline bool is_round(int t) { return t == G_SPHERE || t == G_CAPSULE; }

inline int max_contacts(thread const Geom &g1, thread const Geom &g2) {
    if (g1.margin > 0.0f || g2.margin > 0.0f) return 1;
    return (is_polytope(g1.type) && is_polytope(g2.type)) ? 4 : 1;   // box-box never comes here
}

// GJK phase of mjc_ccd. Spheres (a point) and capsules (a segment) first get a shallow pass:
// GJK distance less the radii; returns true when that decided the pair (st.dist set, CCD_MAX
// when apart, witnesses inflated). Otherwise st holds the GJK result on the full shapes. One
// loop over both passes keeps a single inlined copy of GJK.
inline bool ccd_gjk_phase(thread const Meshes &M, thread Status &st, thread Geom &g1, thread Geom &g2) {
    bool round = is_round(g1.type) || is_round(g2.type);
    float m1 = g1.margin, m2 = g2.margin, full1 = 0.0f, full2 = 0.0f;
    for (int pass = round ? 0 : 1; pass < 2; ++pass) {
        if (pass == 0) {
            if (is_round(g1.type)) { full1 = g1.size.x + 0.5f * m1; g1.shrink = g1.type == G_SPHERE ? SHRINK_POINT : SHRINK_LINE; g1.margin = 0.0f; }
            if (is_round(g2.type)) { full2 = g2.size.x + 0.5f * m2; g2.shrink = g2.type == G_SPHERE ? SHRINK_POINT : SHRINK_LINE; g2.margin = 0.0f; }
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
    st.dist_cutoff = 0.0f; st.nx = 0; st.nsimplex = 0; st.dist = 0.0f;
}

// mjc_ccd for penetration (dist_cutoff 0): witness pairs into w1, w2; returns their count and
// sets dist (negative in penetration); EPA_OVERFLOW when the polytope ran out of space. epa:
// to_epa: whether GJK left the pair to EPA.
inline int mjc_ccd_once(thread const Meshes &M, thread Geom &g1, thread Geom &g2, float tol, int iterations, int ncon,
                        thread float &dist, thread float3 *w1, thread float3 *w2, thread bool &to_epa) {
    Status st;
    to_epa = false;
    ccd_init(st, g1, g2, tol, iterations);
    if (ccd_gjk_phase(M, st, g1, g2)) { dist = st.dist; w1[0] = st.x1; w2[0] = st.x2; return dist < 0.0f ? 1 : 0; }
    int nw = st.nx;
    w1[0] = st.x1; w2[0] = st.x2;
    if (st.dist <= tol && st.nsimplex > 1) {
        to_epa = true;
        st.dist = 0.0f;
        Polytope P;
        P.nv = 0; P.nf = 0; P.nmap = 0; P.nfree = 0; P.status = 0;
        int ret = st.nsimplex == 2 ? polytope2(M, P, st, g1, g2) : (st.nsimplex == 3 ? POLY_TO_3 : polytope4(M, P, st, g1, g2));
        if (ret == POLY_TO_3) ret = polytope3(M, P, st, g1, g2);
        if (P.status == EPA_OVERFLOW) return EPA_OVERFLOW;
        nw = 0;
        if (ret == 0) {
            int face = epa(M, P, st, g1, g2);
            if (face == EPA_OVERFLOW) return EPA_OVERFLOW;
            nw = st.nx;
            w1[0] = st.x1; w2[0] = st.x2;
            if (ncon > 1 && face >= 0) nw = multicontact(M, P, face, st, g1, g2, w1, w2);
        }
    }
    dist = st.dist;
    return nw;
}

// mjc_ccd with the float32 touching fallback (rc_touch.metal) for polytope pairs: when EPA's
// depth exceeds the overlap bound, or EPA found nothing although the geoms overlap, rerun with
// geom 2 moved deeper by `shift`. The witnesses w2 stay at the moved geom (their difference
// gives a well-conditioned normal); dist is corrected; the caller moves w2 back by -shift.
inline int mjc_ccd(thread const Meshes &M, thread Geom &g1, thread Geom &g2, float tol, int iterations, int ncon,
                   thread float &dist, thread float3 *w1, thread float3 *w2, thread float3 &shift) {
    shift = float3(0.0f);
    float depth = 0.0f;
    int nw = 0;
    for (int attempt = 0; attempt < 2; ++attempt) {   // one call site of the CCD
        bool to_epa;
        nw = mjc_ccd_once(M, g1, g2, tol, iterations, ncon, dist, w1, w2, to_epa);
        if (attempt == 1 || nw == EPA_OVERFLOW || !to_epa || !is_polytope(g1.type) || !is_polytope(g2.type)) break;
        float3 u;
        float bound = touch_overlap(M, g1, g2, u), scale = max(g1.rbound, g2.rbound);
        bool deep = nw > 0 && -dist > bound + RC_TOUCH_TOL * scale;
        bool missed = nw == 0 && bound > -RC_TOUCH_TOL * scale;
        if (!deep && !missed) break;
        depth = RC_TOUCH_SHIFT * scale;
        shift = -u * depth;
        g2.pos = g2.pos + shift;
    }
    g2.pos = g2.pos - shift;
    dist += depth;
    return nw;
}

// mjc_penetration: contacts (margin + dist, midpoint, normal x1 - x2) when dist < 0.
inline int penetration(thread const Meshes &M, thread Geom &g1, thread Geom &g2, float margin, float limit, float tol,
                       int iterations, int ncon, thread PairContacts &C) {
    float dist;
    float3 w1[MC_MAXW], w2[MC_MAXW], shift;
    int n = mjc_ccd(M, g1, g2, tol, iterations, ncon, dist, w1, w2, shift);
    if (n == EPA_OVERFLOW) return EPA_OVERFLOW;
    if (!(dist < 0.0f)) return 0;
    int before = C.n;
    for (int i = 0; i < n; ++i) {
        float3 d = w1[i] - w2[i];
        float len = sqrt(dot(d, d));
        np_add(C, margin + dist, (w1[i] + w2[i] - shift) * 0.5f, len < RC_MINVAL ? float3(1.0f, 0.0f, 0.0f) : d * (1.0f / len), limit);
    }
    return C.n - before;
}

inline void rotate_about(thread Geom &g, float3 origin, Rot R) {
    Rot m;   // rot * xmat
    m.r0 = float3(dot(R.r0, rcol(g.rot, 0)), dot(R.r0, rcol(g.rot, 1)), dot(R.r0, rcol(g.rot, 2)));
    m.r1 = float3(dot(R.r1, rcol(g.rot, 0)), dot(R.r1, rcol(g.rot, 1)), dot(R.r1, rcol(g.rot, 2)));
    m.r2 = float3(dot(R.r2, rcol(g.rot, 0)), dot(R.r2, rcol(g.rot, 1)), dot(R.r2, rcol(g.rot, 2)));
    float3 rel = origin - g.pos;
    g.rot = m;
    g.pos = g.pos - (rmul(R, rel) - rel);
}

inline Rot axis_angle(float3 a, float angle) {
    float s = sin(angle * 0.5f), q0 = cos(angle * 0.5f), q1 = a.x * s, q2 = a.y * s, q3 = a.z * s;
    Rot R;
    R.r0 = float3(q0 * q0 + q1 * q1 - q2 * q2 - q3 * q3, 2.0f * (q1 * q2 - q0 * q3), 2.0f * (q1 * q3 + q0 * q2));
    R.r1 = float3(2.0f * (q1 * q2 + q0 * q3), q0 * q0 - q1 * q1 + q2 * q2 - q3 * q3, 2.0f * (q2 * q3 - q0 * q1));
    R.r2 = float3(2.0f * (q1 * q3 - q0 * q2), 2.0f * (q2 * q3 + q0 * q1), q0 * q0 - q1 * q1 - q2 * q2 + q3 * q3);
    return R;
}

inline Rot transpose(Rot R) { Rot T; T.r0 = rcol(R, 0); T.r1 = rcol(R, 1); T.r2 = rcol(R, 2); return T; }

// mjc_Convex's first pass: the CCD contact(s) of the geoms after ccd_reset (warm starts left in
// g1, g2). True when the four perturbation passes follow (one contact, no sphere, single-contact
// pair); C.n = EPA_OVERFLOW when the polytope ran out of space.
inline bool convex_first(thread const Meshes &M, thread Geom &g1, thread Geom &g2, float margin, float limit, float tol,
                         int iterations, thread PairContacts &C) {
    ccd_reset(g1, margin); ccd_reset(g2, margin);
    int ncon = max_contacts(g1, g2);
    int m = penetration(M, g1, g2, margin, limit, tol, iterations, ncon, C);
    if (m == EPA_OVERFLOW) { C.n = EPA_OVERFLOW; return false; }
    return ncon == 1 && m == 1 && g1.type != G_SPHERE && g2.type != G_SPHERE;
}

// Perturbation pass k (0..3): +-1e-3 rad about the first contact's tangent axes at its point,
// geom 2 rotated back; T gets the pass's contact (n = 1) or none, EPA_OVERFLOW on overflow.
// The geoms' poses are restored; their warm starts carry over, as in C.
inline void convex_perturb(thread const Meshes &M, thread Geom &g1, thread Geom &g2, float margin, float tol,
                           int iterations, float3 normal0, float3 origin, int k, thread PairContacts &T) {
    float3 p1 = g1.pos, p2 = g2.pos;
    Rot r1 = g1.rot, r2 = g2.rot, F = make_frame(normal0);
    Rot R = axis_angle(k < 2 ? F.r1 : F.r2, (k & 1) ? 1e-3f : -1e-3f);
    rotate_about(g1, origin, R);
    rotate_about(g2, origin, transpose(R));
    T.n = 0; T.tangent = float3(0.0f);
    int m = penetration(M, g1, g2, margin, CCD_MAX, tol, iterations, 1, T);
    if (m == EPA_OVERFLOW) T.n = EPA_OVERFLOW;
    else if (m != 1) T.n = 0;
    g1.pos = p1; g1.rot = r1; g2.pos = p2; g2.rot = r2;
}

// A perturbation contact joins C when farther than tolerance from every contact so far, at the
// first contact's depth.
inline void convex_merge(thread PairContacts &C, thread const PairContacts &T, float tolerance, float limit) {
    if (T.n != 1) return;
    bool distinct = true;
    for (int i = 0; i < C.n; ++i) { float3 d = C.pos[i] - T.pos[0]; distinct = distinct && sqrt(dot(d, d)) > tolerance; }
    if (distinct) np_add(C, C.dist[0], T.pos[0], T.normal[0], limit);
}

// mjc_Convex: the first pass, then for one contact of pairs without spheres the four
// perturbation passes, keeping points farther than 1e-3 of the smaller bounding radius, at the
// first depth. (The scene pass runs the perturbation passes as their own work items instead:
// rc_scene_epa.metal.)
inline void convex(thread const Meshes &M, Geom g1, Geom g2, float margin, float limit, float tol, int iterations,
                   thread PairContacts &C) {
    if (!convex_first(M, g1, g2, margin, limit, tol, iterations, C)) return;
    float tolerance = 1e-3f * min(g1.rbound, g2.rbound);
    float3 normal0 = C.normal[0], origin = C.pos[0];
    for (int k = 0; k < 4; ++k) {
        PairContacts T;
        convex_perturb(M, g1, g2, margin, tol, iterations, normal0, origin, k, T);
        if (T.n == EPA_OVERFLOW) { C.n = EPA_OVERFLOW; return; }
        convex_merge(C, T, tolerance, limit);
    }
}
