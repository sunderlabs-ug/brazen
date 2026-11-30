// Plane-mesh contacts: float32 twin of brazen/collision/convex_c.plane_convex, ported from
// MuJoCo 3.10.0 src/engine/engine_collision_convex.c (mjc_PlaneConvex, addplanemesh, and
// mjccd_support for meshes). Copyright 2021 DeepMind Technologies Limited, Apache License 2.0
// (http://www.apache.org/licenses/LICENSE-2.0); modified: float32, Metal.
#define PM_MAX 3
#define PM_TOL 0.3f

// mjccd_support of a mesh along the geom-frame direction ld: exhaustive below 10 vertices or
// without a graph (index = vertex id), else hill-climbing from the first hull vertex (index =
// graph-local id). Returns the vertex id.
inline int pm_support(thread const Meshes &M, thread const Geom &g, float3 ld, thread int &index) {
    int n = M.vertnum[g.mesh], ga = M.graphadr[g.mesh];
    if (ga < 0 || n < 10) {
        float best = -1e10f;
        int ib = -1;
        for (int i = 0; i < n; ++i) {
            float v = dot(ld, mesh_vert(M, g.mesh, i));
            if (v > best) { best = v; ib = i; }
        }
        index = ib;
        return ib;
    }
    const device int *G = M.graph + ga;
    int numvert = G[0];
    int ib = 0;
    float best = dot(ld, mesh_vert(M, g.mesh, G[2 + numvert + ib]));
    bool change = true;
    while (change) {
        change = false;
        for (int i = G[2 + ib]; G[2 + 2 * numvert + i] >= 0; ++i) {
            int loc = G[2 + 2 * numvert + i];
            float v = dot(ld, mesh_vert(M, g.mesh, G[2 + numvert + loc]));
            if (v > best) { best = v; ib = loc; change = true; }
        }
    }
    index = ib;
    return G[2 + numvert + ib];
}

inline void pm_add(thread const Geom &pl, float3 n, thread const Geom &g, float3 v, float rbound, float limit,
                   thread PairContacts &C) {
    float3 p = rmul(g.rot, v) + g.pos;
    float3 d0 = p - C.pos[0];
    if (sqrt(dot(d0, d0)) < PM_TOL * rbound) return;
    float d = dot(n, p - pl.pos);
    np_add(C, d, p + n * (-0.5f * d), n, limit);
}

inline void plane_mesh(thread const Meshes &M, thread const Geom &pl, thread const Geom &g, float margin, float limit,
                       thread PairContacts &C) {
    float3 n = rcol(pl.rot, 2);
    float3 ld = rtmul(g.rot, -n);
    int index = -1;
    float3 first = rmul(g.rot, mesh_vert(M, g.mesh, pm_support(M, g, ld, index))) + g.pos;
    float d = dot(n, first - pl.pos);
    if (d > margin) return;
    np_add(C, d, first + n * (-0.5f * d), n, limit);
    if (C.n == 0) return;
    float threshold = dot(n, g.pos - pl.pos) - margin;
    int nv = M.vertnum[g.mesh], ga = M.graphadr[g.mesh];
    if (ga < 0) {
        for (int i = 0; i < nv && C.n < PM_MAX; ++i) {
            float3 v = mesh_vert(M, g.mesh, i);
            if (dot(ld, v) > threshold && i != index) pm_add(pl, n, g, v, g.rbound, limit, C);
        }
    } else if (index >= 0) {
        const device int *G = M.graph + ga;
        int numvert = G[0];
        for (int i = G[2 + index]; G[2 + 2 * numvert + i] >= 0 && C.n < PM_MAX; ++i) {
            float3 v = mesh_vert(M, g.mesh, G[2 + numvert + G[2 + 2 * numvert + i]]);
            if (dot(ld, v) > threshold) pm_add(pl, n, g, v, g.rbound, limit, C);
        }
    }
}
