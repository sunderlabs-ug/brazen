// Plane-mesh contacts: float32 twin of brazen/collision/convex_c.plane_convex, ported from
// MuJoCo 4.0.1 src/engine/engine_collision_convex.c (mjc_PlaneConvex, hull4f, area4f). Copyright
// 2021 DeepMind Technologies Limited, Apache License 2.0 (http://www.apache.org/licenses/LICENSE-2.0);
// modified: float32, Metal. The deepest vertex, then the other vertices (at most 4 in all, the
// largest-area quadrilateral) of the mesh polygon most directly facing the plane, within the
// margin and below the mesh centre.

inline float pm_area4(thread const float3 *v, int a, int b, int c, int d) { return 0.5f * length(cross(v[a] - v[c], v[b] - v[d])); }

// hull4f: up to 4 positions of a polygon (n vertices v) of maximum area, anchored at a
inline int pm_hull4(thread const float3 *v, int n, int a, thread int *res) {
    int b = (a + 1) % n, c = (a + 2) % n, d = (a + 3) % n;
    res[0] = a; res[1] = b; res[2] = c; res[3] = d;
    if (n <= 4) return n;
    float m = pm_area4(v, a, b, c, d);
    while (true) {
        float mn = pm_area4(v, a, b, c, (d + 1) % n);
        if (mn <= m) break;
        m = mn; d = (d + 1) % n; res[3] = d;
        while (true) {
            mn = pm_area4(v, a, b, (c + 1) % n, d);
            if (mn <= m) break;
            m = mn; c = (c + 1) % n; res[2] = c;
        }
        while (true) {
            mn = pm_area4(v, a, (b + 1) % n, c, d);
            if (mn <= m) break;
            m = mn; b = (b + 1) % n; res[1] = b;
        }
    }
    return 4;
}

inline void plane_mesh(thread const Meshes &M, thread const Geom &pl, Geom g, float margin, float limit, thread PairContacts &C) {
    float3 n = rcol(pl.rot, 2);
    ccd_reset(g, 0.0f);
    float3 first = geom_support(M, g, -n);
    float d = dot(n, first - pl.pos);
    if (d > margin) return;
    np_add(C, d, first + n * (-0.5f * d), n, limit);
    if (C.n == 0 || g.vertindex < 0) return;
    int va = M.vertadr[g.mesh] + g.vertindex, best = -1;
    float best_dot = 1.0f;
    float3 ln = rtmul(g.rot, n);
    for (int i = 0; i < M.polymapnum[va]; ++i) {
        int idx = M.polymap[M.polymapadr[va] + i];
        float nd = dot(poly_normal(M, g.mesh, idx), ln);
        if (nd < best_dot) { best_dot = nd; best = idx; }
    }
    if (best < 0) return;
    int p = M.polyadr[g.mesh] + best, adr = M.polyvertadr[p], nv = M.polyvertnum[p], a = 0;
    float3 v[MC_MAXPOLY];
    for (int i = 0; i < nv; ++i) v[i] = mesh_vert(M, g.mesh, M.polyvert[adr + i]);
    for (int i = 0; i < nv; ++i) if (M.polyvert[adr + i] == g.vertindex) { a = i; break; }
    int idx[4];
    int k = pm_hull4(v, nv, a, idx);
    for (int i = 1; i < k; ++i) {
        float3 q = rmul(g.rot, v[idx[i]]) + g.pos;
        float vd = dot(n, q - pl.pos);
        if (vd > margin || dot(n, q - g.pos) > 0.0f) continue;
        np_add(C, vd, q + n * (-0.5f * vd), n, limit);
    }
}
