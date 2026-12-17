// Touching contact in float32 (not in MuJoCo C, which runs in double): when two polytopes touch
// or overlap by less than float32 resolves at their size, the origin can fall just outside
// EPA's polytope and EPA wanders off to a far face (seen: a 16 mm prism peg resting flat on a
// floor got a 30 mm contact with a tilted normal) or finds none. The overlap along candidate
// contact normals bounds the penetration depth from above; when EPA reports more, or nothing
// while the geoms overlap, the CCD is rerun with geom 2 moved RC_TOUCH_SHIFT x size deeper along
// the best candidate, where EPA is well conditioned, and the depth is moved back (rc_ccd.metal).
#define RC_TOUCH_TOL 1e-6f     // overlap slack relative to the larger bounding radius
#define RC_TOUCH_SHIFT 1e-4f   // the rerun's extra depth, relative to the larger bounding radius

// Overlap of g1 and g2 along d (d from g1 towards g2), with the CCD's margin inflation.
inline float overlap_along(thread const Meshes &M, Geom g1, Geom g2, float3 d) {
    float o = dot(d, geom_support(M, g1, d)) - dot(d, geom_support(M, g2, -d));
    return o + 0.5f * (max(g1.margin, 0.0f) + max(g2.margin, 0.0f));
}

// Candidate normals of polytope a facing direction `toward` (box: its face axes; mesh: the
// polygons around its extreme vertex that way), as directions from geom 1 to geom 2 (flip for
// geom 2); keeps the smallest overlap in best / u.
inline void touch_candidates(thread const Meshes &M, Geom a, thread const Geom &g1, thread const Geom &g2, float3 toward,
                             float flip, thread float &best, thread float3 &u) {
    if (a.type == G_BOX) {
        for (int k = 0; k < 6; ++k) {
            float3 d = rcol(a.rot, k % 3) * ((k < 3 ? 1.0f : -1.0f) * flip);
            float o = overlap_along(M, g1, g2, d);
            if (o < best) { best = o; u = d; }
        }
        return;
    }
    geom_support(M, a, toward);   // sets the extreme vertex
    int v = M.vertadr[a.mesh] + a.vertindex;
    for (int j = 0; j < M.polymapnum[v]; ++j) {
        int poly = M.polyadr[a.mesh] + M.polymap[M.polymapadr[v] + j];
        const device float *n = M.polynormal + 3 * poly;
        float3 d = rmul(a.rot, float3(n[0], n[1], n[2])) * flip;
        float o = overlap_along(M, g1, g2, d);
        if (o < best) { best = o; u = d; }
    }
}

// Smallest overlap over the candidates of both geoms (an upper bound on the penetration
// depth, exact for face contact) and its direction u from g1 to g2.
inline float touch_overlap(thread const Meshes &M, thread const Geom &g1, thread const Geom &g2, float3 witness, thread float3 &u) {
    float best = CCD_MAX;
    u = float3(0.0f, 0.0f, 1.0f);
    float3 c = g2.pos - g1.pos;
    touch_candidates(M, g1, g1, g2, c, 1.0f, best, u);
    touch_candidates(M, g2, g1, g2, -c, -1.0f, best, u);
    float len = length(witness);
    if (len > RC_MINVAL) {
        float3 n = witness / len;
        if (g1.type == G_MESH) touch_candidates(M, g1, g1, g2, n, 1.0f, best, u);
        if (g2.type == G_MESH) touch_candidates(M, g2, g1, g2, -n, -1.0f, best, u);
    }
    return best;
}
