// Contact features of boxes and meshes for multi-contact: float32 twin of
// brazen/collision/features_c.py, ported from MuJoCo 3.10.0 src/engine/engine_collision_gjk.c
// (simplexDim, boxNormals, boxNormals2, meshNormals, boxEdgeNormals, meshEdgeNormals, boxFace,
// meshFace). Copyright 2024 DeepMind Technologies Limited, Apache License 2.0
// (http://www.apache.org/licenses/LICENSE-2.0); modified: float32, Metal, fixed capacity.
// Alignment tests use |n1 x n2| < sin(0.0016) instead of C's dot < -cos(0.0016): near -1 a
// float32 dot resolves the angle only to ~6e-5 rad (a peg standing 1.58e-3 rad tilted lost two
// of its four contacts with the dot test).
#define MC_EDGE_TOL 0.0015999993f   // sin(0.0016) = C's mjEDGE_TOL; faces within 0.0016 rad align
#define MC_MAXN 48                  // normals / edges per feature (scene meshes checked on the host)
#define MC_MAXPOLY 150              // polygon vertices (C's mjMAX_POLYVERT; checked on the host)

struct Feature { int dim; int idx[3]; float3 v[3]; };

// simplexDim on the EPA face's vertex ids of one geom (second: geom 2).
inline Feature feature_dim(thread const Polytope &P, int f, bool second) {
    Feature F;
    for (int k = 0; k < 3; ++k) {
        thread const Vertex &v = P.verts[P.faces[f].v[k]];
        F.idx[k] = second ? v.index2 : v.index1; F.v[k] = second ? v.vert2 : v.vert1;
    }
    if (F.idx[0] != F.idx[1]) { F.dim = (F.idx[2] == F.idx[0] || F.idx[2] == F.idx[1]) ? 2 : 3; return F; }
    if (F.idx[0] != F.idx[2]) { F.idx[1] = F.idx[2]; F.v[1] = F.v[2]; F.dim = 2; return F; }
    F.dim = 1;
    return F;
}

inline float3 axis_vec(int k, float s) { return float3(k == 0 ? s : 0.0f, k == 1 ? s : 0.0f, k == 2 ? s : 0.0f); }

inline int box_normals2(Rot R, float3 n, thread float3 *out, thread int *ids) {
    float3 l = rtmul(R, n);
    l = l * (1.0f / sqrt(dot(l, l)));
    for (int k = 0; k < 6; ++k) {
        float3 e = axis_vec(k / 2, (k & 1) ? -1.0f : 1.0f);
        if (dot(l, e) > 0.0f && length(cross(l, e)) < MC_EDGE_TOL) { out[0] = rmul(R, e); ids[0] = k; return 1; }
    }
    return 0;
}

inline int box_normals(thread const Feature &F, Rot R, float3 dir, thread float3 *out, thread int *ids) {
    if (F.dim == 1) {
        for (int k = 0; k < 3; ++k) {
            float s = (F.idx[0] & (1 << k)) ? 1.0f : -1.0f;
            out[k] = rmul(R, axis_vec(k, s)); ids[k] = 2 * k + (s > 0.0f ? 0 : 1);
        }
        return 3;
    }
    float s[3];
    for (int k = 0; k < 3; ++k) {
        bool all = true, none = true;
        for (int i = 0; i < F.dim; ++i) { bool b = (F.idx[i] & (1 << k)) != 0; all = all && b; none = none && !b; }
        s[k] = (all ? 1.0f : 0.0f) - (none ? 1.0f : 0.0f);
    }
    int c = 0;
    if (F.dim == 3) {
        for (int k = 0; k < 3; ++k) if (s[k] != 0.0f) ids[c++] = 2 * k;
        if (s[0] + s[1] + s[2] == -1.0f) ids[0] += 1;
        if (c == 1) { out[0] = rmul(R, float3(s[0], s[1], s[2])); return 1; }
        return box_normals2(R, dir, out, ids);
    }
    for (int k = 0; k < 3; ++k)
        if (s[k] != 0.0f) { out[c] = rmul(R, axis_vec(k, s[k])); ids[c] = 2 * k + (s[k] > 0.0f ? 0 : 1); ++c; }
    return c == 2 ? 2 : box_normals2(R, dir, out, ids);
}

inline float3 poly_normal(thread const Meshes &M, int mesh, int p) {
    const device float *n = M.polynormal + 3 * (M.polyadr[mesh] + p);
    return float3(n[0], n[1], n[2]);
}

// Up to two common polygon ids of two vertices' polygon lists (C's intersect).
inline int common2(const device int *a, int na, const device int *b, int nb, thread int *out) {
    int c = 0;
    for (int i = 0; i < na; ++i)
        for (int j = 0; j < nb; ++j)
            if (a[i] == b[j]) { out[c++] = a[i]; if (c == 2) return 2; }
    return c;
}

inline int mesh_normals(thread const Meshes &M, thread const Feature &F, thread const Geom &g, thread float3 *out, thread int *ids) {
    int va = M.vertadr[g.mesh];
    const device int *p1 = M.polymap + M.polymapadr[va + F.idx[0]];
    int n1 = M.polymapnum[va + F.idx[0]];
    if (F.dim == 1) {
        int n = min(n1, MC_MAXN);
        for (int i = 0; i < n; ++i) { ids[i] = p1[i]; out[i] = rmul(g.rot, poly_normal(M, g.mesh, ids[i])); }
        return n;
    }
    int edge[2];
    int ne = common2(p1, n1, M.polymap + M.polymapadr[va + F.idx[1]], M.polymapnum[va + F.idx[1]], edge);
    if (ne == 0) return 0;
    if (F.dim == 2) {
        for (int i = 0; i < ne; ++i) { ids[i] = edge[i]; out[i] = rmul(g.rot, poly_normal(M, g.mesh, edge[i])); }
        return ne;
    }
    int face[2], nf = 0;
    const device int *p3 = M.polymap + M.polymapadr[va + F.idx[2]];
    int n3 = M.polymapnum[va + F.idx[2]];
    for (int i = 0; i < ne && nf == 0; ++i)
        for (int j = 0; j < n3; ++j) if (edge[i] == p3[j]) { face[0] = edge[i]; nf = 1; break; }
    if (nf == 0) return 0;
    ids[0] = face[0]; out[0] = rmul(g.rot, poly_normal(M, g.mesh, face[0]));
    return 1;
}

// Edge directions from F.v[0] (and their end points) at an edge (dim 2) or vertex (dim 1).
inline int edge_normals(thread const Meshes &M, thread const Feature &F, thread const Geom &g, thread float3 *out,
                        thread float3 *ends) {
    if (F.dim == 2) { ends[0] = F.v[1]; out[0] = normalize(F.v[1] - F.v[0]); return 1; }
    if (F.dim != 1) return 0;
    if (g.type == G_BOX) {
        float3 c = float3((F.idx[0] & 1) ? g.size.x : -g.size.x, (F.idx[0] & 2) ? g.size.y : -g.size.y, (F.idx[0] & 4) ? g.size.z : -g.size.z);
        ends[0] = rmul(g.rot, float3(-c.x, c.y, c.z)) + g.pos;
        ends[1] = rmul(g.rot, float3(c.x, -c.y, c.z)) + g.pos;
        ends[2] = rmul(g.rot, float3(c.x, c.y, -c.z)) + g.pos;
        for (int k = 0; k < 3; ++k) out[k] = normalize(ends[k] - F.v[0]);
        return 3;
    }
    int va = M.vertadr[g.mesh];
    const device int *p1 = M.polymap + M.polymapadr[va + F.idx[0]];
    int n1 = min(M.polymapnum[va + F.idx[0]], MC_MAXN);
    for (int i = 0; i < n1; ++i) {
        int p = M.polyadr[g.mesh] + p1[i], adr = M.polyvertadr[p], nv = M.polyvertnum[p];
        for (int j = 0; j < nv; ++j)
            if (M.polyvert[adr + j] == F.idx[0]) {
                int k = j == 0 ? nv - 1 : j - 1;
                ends[i] = rmul(g.rot, mesh_vert(M, g.mesh, M.polyvert[adr + k])) + g.pos;
                out[i] = normalize(ends[i] - F.v[0]);
                break;
            }
    }
    return n1;
}

inline int geom_face(thread const Meshes &M, thread const Geom &g, int k, thread float3 *face) {
    if (g.type == G_BOX) {
        const float C[6][4][3] = {{{1, 1, 1}, {1, 1, -1}, {1, -1, -1}, {1, -1, 1}}, {{-1, 1, -1}, {-1, 1, 1}, {-1, -1, 1}, {-1, -1, -1}},
                                  {{-1, 1, -1}, {1, 1, -1}, {1, 1, 1}, {-1, 1, 1}}, {{-1, -1, 1}, {1, -1, 1}, {1, -1, -1}, {-1, -1, -1}},
                                  {{-1, 1, 1}, {1, 1, 1}, {1, -1, 1}, {-1, -1, 1}}, {{1, 1, -1}, {-1, 1, -1}, {-1, -1, -1}, {1, -1, -1}}};
        for (int i = 0; i < 4; ++i)
            face[i] = rmul(g.rot, float3(C[k][i][0] * g.size.x, C[k][i][1] * g.size.y, C[k][i][2] * g.size.z)) + g.pos;
        return 4;
    }
    int p = M.polyadr[g.mesh] + k, adr = M.polyvertadr[p], nv = min(M.polyvertnum[p], MC_MAXPOLY);
    for (int i = 0; i < nv; ++i) face[i] = rmul(g.rot, mesh_vert(M, g.mesh, M.polyvert[adr + nv - 1 - i])) + g.pos;
    return nv;
}
