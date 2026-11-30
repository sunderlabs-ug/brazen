// Contact features for multi-contact: float32 twin of brazen/collision/features_c.py, ported from
// MuJoCo 4.0.1 src/engine/engine_collision_gjk.c (simplexDim, boxNormals, boxNormals2,
// meshNormals, cylinderNormals, boxEdgeNormals, meshEdgeNormals, cylinderEdgeNormals,
// capsuleEdgeNormals, cylinderEdge, boxFace, meshFace, cylinderFace, alignedFaces,
// alignedFaceEdge). Copyright 2024 DeepMind Technologies Limited, Apache License 2.0
// (http://www.apache.org/licenses/LICENSE-2.0); modified: float32, Metal, fixed capacity.
#define MC_FACE_TOL 0.996f    // mjFACE_TOL
#define MC_EDGE_TOL 0.0888f   // mjEDGE_TOL
#define MC_MAXN 48            // normals / edges per feature (scene meshes checked on the host)
#define MC_MAXPOLY 150        // polygon vertices (C's mjMAX_POLYVERT; checked on the host)

// The support points behind a contact on one geom (the simplex / EPA face, Status.simplex) and
// their dimension: 1 vertex, 2 an edge, 3 a face.
struct Feature { int dim; int idx[3]; float3 v[3]; };

inline Feature feature_of(thread const Status &st, bool second) {
    Feature F;
    int s[3] = {0, st.nsimplex > 1 ? 1 : 0, st.nsimplex > 2 ? 2 : 0};
    for (int k = 0; k < 3; ++k) {
        F.idx[k] = second ? st.simplex[s[k]].index2 : st.simplex[s[k]].index1;
        F.v[k] = second ? st.simplex[s[k]].vert2 : st.simplex[s[k]].vert1;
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
        if (dot(l, e) > MC_FACE_TOL) { out[0] = rmul(R, e); ids[0] = k; return 1; }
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
        if (c != 1) return box_normals2(R, dir, out, ids);
        if (s[0] + s[1] + s[2] == -1.0f) ids[0] += 1;
        out[0] = rmul(R, float3(s[0], s[1], s[2]));
        return 1;
    }
    for (int k = 0; k < 3; ++k)
        if (s[k] != 0.0f) { out[c] = rmul(R, axis_vec(k, s[k])); ids[c] = 2 * k + (s[k] > 0.0f ? 0 : 1); ++c; }
    return c ? c : box_normals2(R, dir, out, ids);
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
        for (int i = 0; i < n1; ++i) { ids[i] = p1[i]; out[i] = rmul(g.rot, poly_normal(M, g.mesh, ids[i])); }
        return n1;
    }
    int edge[2];
    int ne = common2(p1, n1, M.polymap + M.polymapadr[va + F.idx[1]], M.polymapnum[va + F.idx[1]], edge);
    if (ne == 0) return 0;
    if (F.dim == 2) {
        for (int i = 0; i < ne; ++i) { ids[i] = edge[i]; out[i] = rmul(g.rot, poly_normal(M, g.mesh, edge[i])); }
        return ne;
    }
    const device int *p3 = M.polymap + M.polymapadr[va + F.idx[2]];
    int n3 = M.polymapnum[va + F.idx[2]];
    for (int i = 0; i < ne; ++i)
        for (int j = 0; j < n3; ++j)
            if (edge[i] == p3[j]) { ids[0] = edge[i]; out[0] = rmul(g.rot, poly_normal(M, g.mesh, edge[i])); return 1; }
    return 0;
}

inline int feature_normals(thread const Meshes &M, thread const Feature &F, thread const Geom &g, float3 dir,
                           thread float3 *out, thread int *ids) {
    if (g.type == G_BOX) return box_normals(F, g.rot, dir, out, ids);
    if (g.type == G_MESH) return mesh_normals(M, F, g, out, ids);
    if (g.type == G_CYLINDER && F.dim == 1) { out[0] = rcol(g.rot, 2) * (F.idx[0] ? -1.0f : 1.0f); ids[0] = F.idx[0]; return 1; }
    return 0;
}

inline float3 box_corner(thread const Geom &g, int i) {
    return float3((i & 1) ? g.size.x : -g.size.x, (i & 2) ? g.size.y : -g.size.y, (i & 4) ? g.size.z : -g.size.z);
}

// Edge directions from F.v[0] (and their end points) at an edge (dim 2) or vertex (dim 1); like
// C, F.v[0] (and F.v[1]) become the geometry's own vertices. x: the geom's witness point.
inline int edge_normals(thread const Meshes &M, thread Feature &F, thread const Geom &g, float3 x, thread float3 *out,
                        thread float3 *ends) {
    if (g.type == G_CYLINDER) { out[0] = rcol(g.rot, 2); return (F.dim == 1 || F.dim == 2) ? 1 : 0; }
    if (g.type == G_CAPSULE) {
        float3 a = rcol(g.rot, 2);
        float pr = dot(x - g.pos, a);
        F.v[0] = x + a * (-pr - g.size.y); ends[0] = x + a * (-pr + g.size.y); out[0] = a;
        return 1;
    }
    if (g.type == G_BOX) {
        float3 c = box_corner(g, F.idx[0]);
        F.v[0] = rmul(g.rot, c) + g.pos;
        if (F.dim == 2) { F.v[1] = rmul(g.rot, box_corner(g, F.idx[1])) + g.pos; ends[0] = F.v[1]; out[0] = normalize(F.v[1] - F.v[0]); return 1; }
        if (F.dim != 1) return 0;
        ends[0] = rmul(g.rot, float3(-c.x, c.y, c.z)) + g.pos;
        ends[1] = rmul(g.rot, float3(c.x, -c.y, c.z)) + g.pos;
        ends[2] = rmul(g.rot, float3(c.x, c.y, -c.z)) + g.pos;
        for (int k = 0; k < 3; ++k) out[k] = normalize(ends[k] - F.v[0]);
        return 3;
    }
    F.v[0] = rmul(g.rot, mesh_vert(M, g.mesh, F.idx[0])) + g.pos;
    if (F.dim == 2) {
        F.v[1] = rmul(g.rot, mesh_vert(M, g.mesh, F.idx[1])) + g.pos;
        ends[0] = F.v[1]; out[0] = normalize(F.v[1] - F.v[0]);
        return 1;
    }
    if (F.dim != 1) return 0;
    int va = M.vertadr[g.mesh];
    const device int *p1 = M.polymap + M.polymapadr[va + F.idx[0]];
    int n1 = M.polymapnum[va + F.idx[0]];
    for (int i = 0; i < n1; ++i) {
        int p = M.polyadr[g.mesh] + p1[i], adr = M.polyvertadr[p], nv = M.polyvertnum[p];
        for (int j = 0; j < nv; ++j)
            if (M.polyvert[adr + j] == F.idx[0]) {
                ends[i] = rmul(g.rot, mesh_vert(M, g.mesh, M.polyvert[adr + (j == 0 ? nv - 1 : j - 1)])) + g.pos;
                out[i] = normalize(ends[i] - F.v[0]);
                break;
            }
    }
    return n1;
}

// cylinderEdge: the side line facing a face with normal n; 0 when n lies along the axis.
inline int cylinder_edge(thread const Geom &g, float3 n, thread float3 *face) {
    float3 a = rcol(g.rot, 2), proj = n - a * dot(n, a);
    float len = length(proj);
    if (len < RC_MINVAL) return 0;
    float3 c = g.pos + proj * (-g.size.x / len);
    face[0] = c - a * g.size.y; face[1] = c + a * g.size.y;
    return 2;
}

constant float RC_COS16[16] = {1.0f, 0.923879532511287f, 0.707106781186548f, 0.382683432365090f, 0.0f, -0.382683432365090f,
                               -0.707106781186547f, -0.923879532511287f, -1.0f, -0.923879532511287f, -0.707106781186548f,
                               -0.382683432365090f, 0.0f, 0.382683432365090f, 0.707106781186547f, 0.923879532511287f};

inline int geom_face(thread const Meshes &M, thread const Geom &g, int k, thread float3 *face) {
    if (g.type == G_BOX) {
        const float C[6][4][3] = {{{1, 1, 1}, {1, 1, -1}, {1, -1, -1}, {1, -1, 1}}, {{-1, 1, -1}, {-1, 1, 1}, {-1, -1, 1}, {-1, -1, -1}},
                                  {{-1, 1, -1}, {1, 1, -1}, {1, 1, 1}, {-1, 1, 1}}, {{-1, -1, 1}, {1, -1, 1}, {1, -1, -1}, {-1, -1, -1}},
                                  {{-1, 1, 1}, {1, 1, 1}, {1, -1, 1}, {-1, -1, 1}}, {{1, 1, -1}, {-1, 1, -1}, {-1, -1, -1}, {1, -1, -1}}};
        for (int i = 0; i < 4; ++i)
            face[i] = rmul(g.rot, float3(C[k][i][0] * g.size.x, C[k][i][1] * g.size.y, C[k][i][2] * g.size.z)) + g.pos;
        return 4;
    }
    if (g.type == G_CYLINDER) {   // cylinderFace: cap k (0 top, 1 bottom) as a 16-gon
        float sg = k ? -1.0f : 1.0f;
        for (int i = 0; i < 16; ++i)
            face[i] = rmul(g.rot, float3(RC_COS16[i] * g.size.x, -RC_COS16[(i + 12) % 16] * g.size.x * sg, sg * g.size.y)) + g.pos;
        return 16;
    }
    int p = M.polyadr[g.mesh] + k, adr = M.polyvertadr[p], nv = M.polyvertnum[p];
    for (int i = 0; i < nv; ++i) face[i] = rmul(g.rot, mesh_vert(M, g.mesh, M.polyvert[adr + nv - 1 - i])) + g.pos;
    return nv;
}

// alignedFaces: the most anti-parallel normals (v toward -dir, w toward +dir) beyond face_tol.
inline bool aligned_faces(thread const float3 *v, int nv, thread const float3 *w, int nw, float3 dir, float face_tol,
                          thread int &ri, thread int &rj) {
    bool found = false;
    float best = -face_tol, dir_tol = MC_EDGE_TOL * length(dir);
    for (int i = 0; i < nv; ++i) {
        if (dot(v[i], dir) >= -dir_tol) continue;
        for (int j = 0; j < nw; ++j) {
            if (dot(w[j], dir) <= dir_tol) continue;
            float t = dot(v[i], w[j]);
            if (t < best) { best = t; ri = i; rj = j; found = true; }
        }
    }
    return found;
}

// alignedFaceEdge: an edge perpendicular to a face facing along dir; (edge re, face rf).
inline bool aligned_face_edge(thread const float3 *edge, int ne, thread const float3 *face, int nf, float3 dir,
                              thread int &re, thread int &rf) {
    for (int i = 0; i < nf; ++i) {
        if (dot(face[i], dir) <= RC_MINVAL) continue;
        for (int j = 0; j < ne; ++j)
            if (fabs(dot(edge[j], face[i])) < MC_EDGE_TOL) { re = j; rf = i; return true; }
    }
    return false;
}
