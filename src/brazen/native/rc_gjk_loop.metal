// GJK iteration of the native CCD: float32 twin of brazen/collision/gjk_c.gjk, ported from
// MuJoCo 4.0.1 src/engine/engine_collision_gjk.c (gjk). Copyright 2024 DeepMind Technologies
// Limited, Apache License 2.0 (http://www.apache.org/licenses/LICENSE-2.0); modified: float32,
// Metal. The simplex (with both geoms' support points and vertex ids) stays in st.simplex.

inline void gjk(thread const Meshes &M, thread Status &st, thread Geom &g1, thread Geom &g2) {
    bool get_dist = st.dist_cutoff > 0.0f;
    int n = 0, k = 0;
    float lam[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float tol2 = st.tolerance * st.tolerance;
    st.separated = false;
    st.nsimplex = 0;
    bool discrete = discrete_geoms(g1, g2);
    float epsilon = discrete ? 0.0f : 0.5f * tol2;
    float min_norm = (discrete || get_dist) ? RC_MINVAL : st.tolerance;
    float3 xk = st.x1 - st.x2;
    float x_norm = length(xk);
    if (x_norm < RC_MINVAL) { xk = float3(1.0f, 0.0f, 0.0f); x_norm = 1.0f; }
    for (; k < st.max_iterations; ++k) {
        float3 dneg = xk * (1.0f / x_norm);
        st.simplex[n] = ccd_support(M, g1, g2, -dneg, dneg);
        float3 sk = st.simplex[n].vert;
        float lower = dot(xk, sk);
        if (!get_dist) {
            if (lower > 0.0f) { st.separated = true; st.gjk_iterations = k; st.nx = 0; st.dist = CCD_MAX; return; }
        } else if (lower > 0.0f) {
            st.separated = true;
            if (st.dist_cutoff < CCD_MAX && lower >= st.dist_cutoff * x_norm) { st.gjk_iterations = k; st.nx = 0; st.dist = CCD_MAX; return; }
        }
        if (k > 0 && dot(xk, xk - sk) < epsilon) break;
        if (n == 3) s3d(st.simplex[0].vert, st.simplex[1].vert, st.simplex[2].vert, st.simplex[3].vert, lam);
        else if (n == 2) { s2d(st.simplex[0].vert, st.simplex[1].vert, st.simplex[2].vert, lam); lam[3] = 0.0f; }
        else if (n == 1) { s1d(st.simplex[0].vert, st.simplex[1].vert, lam); lam[2] = lam[3] = 0.0f; }
        else { lam[0] = 1.0f; lam[1] = lam[2] = lam[3] = 0.0f; }
        n = 0;
        for (int i = 0; i < 4; ++i) {
            if (lam[i] == 0.0f) continue;
            if (n != i) st.simplex[n] = st.simplex[i];
            lam[n++] = lam[i];
        }
        if (n < 1) { st.gjk_iterations = k; st.nx = 0; st.dist = CCD_MAX; st.separated = true; return; }
        if (n == 4) { if (!st.separated) x_norm = 0.0f; break; }
        float3 xn;
        bool ok = false;
        if (n == 3) ok = project_origin_plane(st.simplex[0].vert, st.simplex[1].vert, st.simplex[2].vert, xn);
        else if (n == 2) ok = project_origin_line(st.simplex[0].vert, st.simplex[1].vert, xn);
        if (!ok) { xn = st.simplex[0].vert * lam[0]; for (int i = 1; i < n; ++i) xn = xn + st.simplex[i].vert * lam[i]; }
        float xn_norm = length(xn), tol = n > 1 ? min_norm : RC_MINVAL;
        bool stop = xn_norm < tol || (k > 0 && fabs(xn_norm - x_norm) < RC_MINVAL);
        xk = xn; x_norm = xn_norm;
        if (stop) break;
    }
    if (n > 0) {
        st.x1 = st.simplex[0].vert1 * lam[0];
        st.x2 = st.simplex[0].vert2 * lam[0];
        for (int i = 1; i < n; ++i) { st.x1 = st.x1 + st.simplex[i].vert1 * lam[i]; st.x2 = st.x2 + st.simplex[i].vert2 * lam[i]; }
    }
    if (!st.separated && n < 4 && x_norm >= RC_MINVAL) {
        float3 dneg = xk * (1.0f / x_norm);
        if (dot(xk, ccd_support(M, g1, g2, -dneg, dneg).vert) > 0.0f) st.separated = true;
    }
    st.nx = 1; st.gjk_iterations = k; st.nsimplex = n; st.dist = x_norm;
}
