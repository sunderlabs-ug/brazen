// GJK iteration of the native CCD: float32 twin of brazen/collision/gjk_c.gjk, ported from
// MuJoCo 3.10.0 src/engine/engine_collision_gjk.c (gjk). Copyright 2024 DeepMind Technologies
// Limited, Apache License 2.0 (http://www.apache.org/licenses/LICENSE-2.0); modified: float32,
// Metal. Without a distance cutoff (penetration queries) it stops at the first separating
// plane and hands a triangle simplex to gjkIntersect.

inline void gjk(thread const Meshes &M, thread Status &st, thread Geom &g1, thread Geom &g2) {
    bool get_dist = st.dist_cutoff > 0.0f, backup = !get_dist;
    int n = 0, k = 0;
    float lam[4] = {1.0f, 0.0f, 0.0f, 0.0f};
    float cutoff2 = st.dist_cutoff * st.dist_cutoff, tol2 = st.tolerance * st.tolerance;
    bool discrete = discrete_geoms(g1, g2);
    float epsilon = discrete ? 0.0f : 0.5f * tol2;
    float min_norm2 = discrete ? RC_MINVAL * RC_MINVAL : tol2;
    float3 xk = st.x1 - st.x2;
    float x_norm = 0.0f;
    for (; k < st.max_iterations; ++k) {
        x_norm = dot(xk, xk);
        if (x_norm < min_norm2) break;
        x_norm = sqrt(x_norm);
        float3 dneg = xk * (1.0f / x_norm);
        st.simplex[n] = ccd_support(M, g1, g2, -dneg, dneg);
        float3 sk = st.simplex[n].vert;
        if (dot(xk, xk - sk) < epsilon) { if (k == 0) n = 1; break; }
        if (!get_dist) {
            if (dot(xk, sk) > 0.0f) { st.gjk_iterations = k; st.nsimplex = 0; st.nx = 0; st.dist = CCD_MAX; return; }
        } else if (st.dist_cutoff < CCD_MAX) {
            float vs = dot(xk, sk), vv = dot(xk, xk);
            if (vs > 0.0f && vs * vs / vv >= cutoff2) { st.gjk_iterations = k; st.nsimplex = 0; st.nx = 0; st.dist = CCD_MAX; return; }
        }
        if (n == 3 && backup) {
            st.gjk_iterations = k;
            int ret = gjk_intersect(M, st, g1, g2);
            if (ret != -1) { st.nx = 0; st.dist = ret > 0 ? 0.0f : CCD_MAX; return; }
            k = st.gjk_iterations;
            backup = false;
        }
        if (n == 3) s3d(st.simplex[0].vert, st.simplex[1].vert, st.simplex[2].vert, st.simplex[3].vert, lam);
        else if (n == 2) { s2d(st.simplex[0].vert, st.simplex[1].vert, st.simplex[2].vert, lam); lam[3] = 0.0f; }
        else if (n == 1) { s1d(st.simplex[0].vert, st.simplex[1].vert, lam); lam[2] = lam[3] = 0.0f; }
        else { lam[0] = 1.0f; lam[1] = lam[2] = lam[3] = 0.0f; }
        n = 0;
        for (int i = 0; i < 4; ++i) {
            if (lam[i] == 0.0f) continue;
            st.simplex[n] = st.simplex[i];
            lam[n++] = lam[i];
        }
        if (n < 1) { st.gjk_iterations = k; st.nsimplex = 0; st.nx = 0; st.dist = CCD_MAX; return; }
        float3 xn = st.simplex[0].vert * lam[0];
        for (int i = 1; i < n; ++i) xn = xn + st.simplex[i].vert * lam[i];
        float3 dx = xn - xk;
        if (fabs(dx.x) < RC_MINVAL && fabs(dx.y) < RC_MINVAL && fabs(dx.z) < RC_MINVAL) break;
        xk = xn;
        if (n == 4) { x_norm = 0.0f; break; }
    }
    if (n) {
        st.x1 = st.simplex[0].vert1 * lam[0];
        st.x2 = st.simplex[0].vert2 * lam[0];
        for (int i = 1; i < n; ++i) { st.x1 = st.x1 + st.simplex[i].vert1 * lam[i]; st.x2 = st.x2 + st.simplex[i].vert2 * lam[i]; }
    }
    st.nx = 1; st.gjk_iterations = k; st.nsimplex = n; st.dist = x_norm;
}
