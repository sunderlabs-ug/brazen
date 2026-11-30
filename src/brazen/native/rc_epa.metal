// EPA polytope of the native CCD: float32 twin of brazen/collision/epa_c.py, ported from MuJoCo
// 4.0.1 src/engine/engine_collision_gjk.c (polytope2/3/4, recoverHexa, replaceBestSimplex3,
// originOnEdge, rayTriangle, attachFace). Copyright 2024 DeepMind Technologies Limited, Apache
// License 2.0 (http://www.apache.org/licenses/LICENSE-2.0); modified: float32 (MuJoCo's
// single-precision constants), Metal, fixed capacity, deleted face slots reused.
// Vertices as in C for 35 iterations (mjc_ccdSize): 5 + 35; smooth pairs with margins run all
// iterations. C appends every face (6 x 35 slots); here a new face takes a deleted face's slot
// (the map of live faces, which decides the search order, is C's), so the slots only have to
// hold the live faces of a closed triangulated polytope, 2 V - 4, and the face expanded last
// (EPA falls back to it, so its slot is freed one iteration late). Running out is reported
// (EPA_OVERFLOW), never dropped.
#define EPA_MAXV 40
#define EPA_MAXF (2 * EPA_MAXV - 3)
#define EPA_OVERFLOW -2
#define EPA_MINDIST 1e-17f    // mjMINDIST2/3/4 (single precision)
#define EPA_MINTOL 1e-7f      // mjMINEPATOL (single precision)
#define POLY_TO_3 -10         // polytope2/4 replaced the simplex by a triangle: run polytope3
#define POLY_TO_2 -11         // polytope3 replaced the simplex by an edge: run polytope2

struct Face { uchar v[3], adj[3]; short index; packed_float3 p; float dist2; };   // index: map slot, -1 none, -2 deleted

struct Polytope {
    Vertex verts[EPA_MAXV];
    Face faces[EPA_MAXF];
    uchar map[EPA_MAXF], free_slots[EPA_MAXF];
    int nv, nf, nmap, nfree;
    float3 center;
    int status;       // mjEPAStatus (0 ok), or EPA_OVERFLOW
};

inline int poly_insert(thread Polytope &P, Vertex v) {
    if (P.nv == EPA_MAXV) { P.status = EPA_OVERFLOW; return EPA_MAXV - 1; }
    P.verts[P.nv] = v;
    return P.nv++;
}

// attachFace into slot s: squared distance of the face plane to the origin (projection
// oriented away from the polytope centre); 0 when the plane is degenerate.
inline float attach_face_at(thread Polytope &P, int s, int a, int b, int c, int j1, int j2, int j3) {
    thread Face &f = P.faces[s];
    f.v[0] = uchar(a); f.v[1] = uchar(b); f.v[2] = uchar(c); f.adj[0] = uchar(j1); f.adj[1] = uchar(j2); f.adj[2] = uchar(j3);
    float3 p;
    if (!project_origin_plane(P.verts[c].vert, P.verts[b].vert, P.verts[a].vert, p)) return 0.0f;
    if (dot(p, P.verts[a].vert - P.center) < 0.0f) p = -p;
    f.p = p; f.dist2 = dot(p, p); f.index = -1;
    return f.dist2;
}

// the initial polytopes' faces, appended
inline float attach_face(thread Polytope &P, int a, int b, int c, int j1, int j2, int j3) {
    if (P.nf == EPA_MAXF) { P.status = EPA_OVERFLOW; return 0.0f; }
    return attach_face_at(P, P.nf++, a, b, c, j1, j2, j3);
}

inline void fill_map(thread Polytope &P, int n) {
    for (int i = 0; i < n; ++i) { P.map[i] = uchar(i); P.faces[i].index = short(i); }
    P.nmap = n;
}

inline bool same_side(float3 p0, float3 p1, float3 p2, float3 p3) {
    float3 n = cross(p1 - p0, p2 - p0);
    float d1 = dot(n, p3 - p0), d2 = dot(n, -p0);
    return (d1 > 0.0f && d2 > 0.0f) || (d1 < 0.0f && d2 < 0.0f);
}

inline bool test_tetra(float3 p0, float3 p1, float3 p2, float3 p3) {
    return same_side(p0, p1, p2, p3) && same_side(p1, p2, p3, p0) && same_side(p2, p3, p0, p1) && same_side(p3, p0, p1, p2);
}

inline bool tri_point_intersect(float3 v1, float3 v2, float3 v3, float3 p) {
    float3 l = tri_affine(v1, v2, v3, p);
    if (l.x < 0.0f || l.y < 0.0f || l.z < 0.0f) return false;
    return length(v1 * l.x + v2 * l.y + v3 * l.z - p) < RC_MINVAL;
}

// rayTriangle: 1 / -1 when the ray v1 v2 passes the triangle (v3, v4, v5) within tol, else 0
inline int ray_triangle(float3 v1, float3 v2, float3 v3, float3 v4, float3 v5, float tol, thread float *det) {
    float3 d12 = v2 - v1, d13 = v3 - v1, d14 = v4 - v1, d15 = v5 - v1;
    det[0] = det3(d13, d14, d12); det[1] = det3(d14, d15, d12); det[2] = det3(d15, d13, d12);
    if (det[0] >= tol && det[1] >= tol && det[2] >= tol) return 1;
    if (det[0] <= -tol && det[1] <= -tol && det[2] <= -tol) return -1;
    return 0;
}

// replaceSimplex2/3: the simplex for a smaller polytope; the polytope is reset
inline void replace_simplex(thread Polytope &P, thread Status &st, int n, int a, int b, int c) {
    Vertex va = P.verts[a], vb = P.verts[b], vc = P.verts[c];
    st.nsimplex = n; st.simplex[0] = va; st.simplex[1] = vb; st.simplex[2] = vc;
    P.nf = 0; P.nv = 0; P.nmap = 0; P.nfree = 0;
}

// replaceBestSimplex3: (v1, va, vb) or (v2, vb, va), whichever is closer to the origin
inline void replace_best_simplex3(thread Polytope &P, thread Status &st, int v1i, int v2i, int vai, int vbi) {
    float3 v1 = P.verts[v1i].vert, v2 = P.verts[v2i].vert, va = P.verts[vai].vert, vb = P.verts[vbi].vert;
    float nn1 = sq(cross(va - v1, vb - v1)), nn2 = sq(cross(vb - v2, va - v2));
    bool second;
    if (nn1 < RC_MINVAL && nn2 >= RC_MINVAL) second = true;
    else if (nn2 < RC_MINVAL && nn1 >= RC_MINVAL) second = false;
    else {
        float l1[3], l2[3];
        s2d(v1, va, vb, l1); s2d(v2, vb, va, l2);
        float3 p1 = v1 * l1[0] + va * l1[1] + vb * l1[2], p2 = v2 * l2[0] + vb * l2[1] + va * l2[2];
        second = dot(p2, p2) < dot(p1, p1);
    }
    if (second) replace_simplex(P, st, 3, v2i, vbi, vai); else replace_simplex(P, st, 3, v1i, vai, vbi);
}

inline bool origin_on_edge(float3 v1, float3 v2) {
    float3 p;
    return dot(v1, v2) < 0.0f && project_origin_line(v1, v2, p) && dot(p, p) < EPA_MINTOL * EPA_MINTOL;
}

// recoverHexa: a convex hexahedron (true) or the tetrahedron (false) from poles v4, v5 and the
// equator (v1, v2, v3) when the ray v4 v5 misses the triangle
inline bool recover_hexa(thread int *idx, thread const float *det) {
    int i1 = idx[0], i2 = idx[1], i3 = idx[2], i4 = idx[3], i5 = idx[4];
    if (det[0] > 0.0f && det[1] < -RC_MINVAL && det[2] < -RC_MINVAL) { idx[0] = i3; idx[1] = i5; idx[2] = i4; idx[3] = i1; idx[4] = i2; return true; }
    if (det[1] > 0.0f && det[2] < -RC_MINVAL && det[0] < -RC_MINVAL) { idx[0] = i1; idx[1] = i5; idx[2] = i4; idx[3] = i2; idx[4] = i3; return true; }
    if (det[2] > 0.0f && det[0] < -RC_MINVAL && det[1] < -RC_MINVAL) { idx[0] = i2; idx[1] = i5; idx[2] = i4; idx[3] = i3; idx[4] = i1; return true; }
    if (det[0] <= det[1] && det[0] <= det[2]) { idx[0] = i1; idx[1] = i2; }
    else if (det[1] <= det[0] && det[1] <= det[2]) { idx[0] = i2; idx[1] = i3; }
    else { idx[0] = i3; idx[1] = i1; }
    return false;
}

inline int polytope3(thread const Meshes &M, thread Polytope &P, thread Status &st, thread Geom &g1, thread Geom &g2,
                     bool allow_p2) {
    int v1i = poly_insert(P, st.simplex[0]), v2i = poly_insert(P, st.simplex[1]), v3i = poly_insert(P, st.simplex[2]);
    float3 v1 = P.verts[v1i].vert, v2 = P.verts[v2i].vert, v3 = P.verts[v3i].vert;
    float3 n = cross(v2 - v1, v3 - v1);
    float nn = length(n);
    if (nn < RC_MINVAL) return 4;                                   // P3_BAD_NORMAL
    int v5i = poly_insert(P, epa_support(M, g1, g2, -n, nn));
    int v4i = poly_insert(P, epa_support(M, g1, g2, n, nn));
    float3 v4 = P.verts[v4i].vert, v5 = P.verts[v5i].vert;
    if (tri_point_intersect(v1, v2, v3, v4)) return 5;              // P3_INVALID_V4
    if (tri_point_intersect(v1, v2, v3, v5)) return 6;              // P3_INVALID_V5
    if (dot(n, v4 - v1) < EPA_MINTOL * nn || dot(-n, v5 - v1) < EPA_MINTOL * nn) return 8;   // P3_ORIGIN_ON_FACE
    int idx[5] = {v1i, v2i, v3i, v4i, v5i};
    float det[3];
    bool hexa = true;
    if (!ray_triangle(v4, v5, v1, v2, v3, 0.0f, det)) hexa = recover_hexa(idx, det);
    float3 p[5];
    for (int i = 0; i < 5; ++i) p[i] = P.verts[idx[i]].vert;
    float d[6] = {CCD_MAX, CCD_MAX, CCD_MAX, CCD_MAX, CCD_MAX, CCD_MAX};
    if (hexa) {
        P.center = (p[0] + p[1] + p[2] + p[3] + p[4]) * 0.2f;
        int F[6][6] = {{3, 0, 1, 1, 3, 2}, {3, 2, 0, 2, 4, 0}, {3, 1, 2, 0, 5, 1}, {4, 1, 0, 5, 0, 4}, {4, 0, 2, 3, 1, 5}, {4, 2, 1, 4, 2, 3}};
        for (int f = 0; f < 6; ++f) d[f] = attach_face(P, idx[F[f][0]], idx[F[f][1]], idx[F[f][2]], F[f][3], F[f][4], F[f][5]);
    } else {
        P.center = (p[0] + p[1] + p[3] + p[4]) * 0.25f;
        int F[4][6] = {{0, 1, 3, 1, 3, 2}, {0, 4, 1, 2, 3, 0}, {0, 3, 4, 0, 3, 1}, {4, 3, 1, 2, 0, 1}};
        for (int f = 0; f < 4; ++f) d[f] = attach_face(P, idx[F[f][0]], idx[F[f][1]], idx[F[f][2]], F[f][3], F[f][4], F[f][5]);
    }
    bool flat = false;
    for (int f = 0; f < 6; ++f) flat = flat || d[f] < EPA_MINDIST;
    if (flat) {
        if (allow_p2) {
            int E[3][2] = {{v1i, v2i}, {v2i, v3i}, {v3i, v1i}};
            for (int e = 0; e < 3; ++e)
                if (origin_on_edge(P.verts[E[e][0]].vert, P.verts[E[e][1]].vert)) {
                    replace_simplex(P, st, 2, E[e][0], E[e][1], E[e][1]);
                    return POLY_TO_2;
                }
        }
        return 8;                                                   // P3_ORIGIN_ON_FACE
    }
    float tol2 = st.tolerance * st.tolerance;
    bool missing;
    if (hexa)
        missing = (!same_side(p[3], p[0], p[1], p[2]) && d[0] >= tol2) || (!same_side(p[3], p[2], p[0], p[1]) && d[1] >= tol2) ||
                  (!same_side(p[3], p[1], p[2], p[0]) && d[2] >= tol2) || (!same_side(p[4], p[1], p[0], p[2]) && d[3] >= tol2) ||
                  (!same_side(p[4], p[0], p[2], p[1]) && d[4] >= tol2) || (!same_side(p[4], p[2], p[1], p[0]) && d[5] >= tol2);
    else
        missing = (!same_side(p[0], p[1], p[3], p[4]) && d[0] >= tol2) || (!same_side(p[0], p[4], p[1], p[3]) && d[1] >= tol2) ||
                  (!same_side(p[0], p[3], p[4], p[1]) && d[2] >= tol2) || (!same_side(p[4], p[3], p[1], p[0]) && d[3] >= tol2);
    if (missing) return 7;                                          // P3_MISSING_ORIGIN
    fill_map(P, P.nf);
    return 0;
}

inline float3 rot120(float3 axis, float3 v) {
    float n = length(axis), u1 = axis.x / n, u2 = axis.y / n, u3 = axis.z / n, s = 0.86602540378f, c = -0.5f;
    float3 r0 = float3(c + u1 * u1 * (1 - c), u1 * u2 * (1 - c) - u3 * s, u1 * u3 * (1 - c) + u2 * s);
    float3 r1 = float3(u2 * u1 * (1 - c) + u3 * s, c + u2 * u2 * (1 - c), u2 * u3 * (1 - c) - u1 * s);
    float3 r2 = float3(u1 * u3 * (1 - c) - u2 * s, u2 * u3 * (1 - c) + u1 * s, c + u3 * u3 * (1 - c));
    return float3(dot(r0, v), dot(r1, v), dot(r2, v));
}

inline int polytope2(thread const Meshes &M, thread Polytope &P, thread Status &st, thread Geom &g1, thread Geom &g2) {
    int v1i = poly_insert(P, st.simplex[0]), v2i = poly_insert(P, st.simplex[1]);
    float3 v1 = P.verts[v1i].vert, v2 = P.verts[v2i].vert, diff = v2 - v1;
    float value = CCD_MAX;
    int index = 0;
    for (int i = 0; i < 3; ++i) if (fabs(comp(diff, i)) < value) { value = fabs(comp(diff, i)); index = i; }
    float3 e = float3(index == 0 ? 1.0f : 0.0f, index == 1 ? 1.0f : 0.0f, index == 2 ? 1.0f : 0.0f);
    float3 d1 = cross(e, diff), d2 = rot120(diff, d1), d3 = rot120(diff, d2);
    int v3i = poly_insert(P, epa_support(M, g1, g2, d1, length(d1)));
    int v4i = poly_insert(P, epa_support(M, g1, g2, d2, length(d2)));
    int v5i = poly_insert(P, epa_support(M, g1, g2, d3, length(d3)));
    float diff2 = dot(diff, diff), tol = RC_MINVAL * diff2 * sqrt(diff2), det[3];
    if (!ray_triangle(v1, v2, P.verts[v3i].vert, P.verts[v4i].vert, P.verts[v5i].vert, tol, det)) {
        int vai = v5i, vbi = v3i, vci = v4i;
        if (det[0] <= det[1] && det[0] <= det[2]) { vai = v3i; vbi = v4i; vci = v5i; }
        else if (det[1] <= det[0] && det[1] <= det[2]) { vai = v4i; vbi = v5i; vci = v3i; }
        float3 va = P.verts[vai].vert, vb = P.verts[vbi].vert, vc = P.verts[vci].vert, edge = vb - va;
        float3 d4 = cross(edge, diff) + diff * ((dot(vc - v1, diff) >= 0.5f * diff2 ? 1e-3f : -1e-3f) * length(edge));
        Vertex v6 = epa_support(M, g1, g2, d4, length(d4));
        float tmp[3];
        if (ray_triangle(v1, v2, v6.vert, vb, vc, tol, tmp)) P.verts[vai] = v6;
        else if (ray_triangle(v1, v2, va, v6.vert, vc, tol, tmp)) P.verts[vbi] = v6;
        else if (ray_triangle(v1, v2, va, vb, v6.vert, tol, tmp)) P.verts[vci] = v6;
    }
    P.center = (v1 + v2 + P.verts[v3i].vert + P.verts[v4i].vert + P.verts[v5i].vert) * 0.2f;
    int F[6][6] = {{0, 2, 3, 1, 3, 2}, {0, 4, 2, 2, 4, 0}, {0, 3, 4, 0, 5, 1}, {1, 3, 2, 5, 0, 4}, {1, 2, 4, 3, 1, 5}, {1, 4, 3, 4, 2, 3}};
    int S[6][2] = {{2, 3}, {4, 2}, {3, 4}, {2, 3}, {4, 2}, {3, 4}};   // replaceBestSimplex3's (va, vb) per face
    for (int f = 0; f < 6; ++f)
        if (attach_face(P, F[f][0], F[f][1], F[f][2], F[f][3], F[f][4], F[f][5]) < EPA_MINDIST) {
            replace_best_simplex3(P, st, 0, 1, S[f][0], S[f][1]);
            return POLY_TO_3;
        }
    float tmp[3];
    if (!ray_triangle(v1, v2, P.verts[2].vert, P.verts[3].vert, P.verts[4].vert, 0.0f, tmp)) {
        for (int f = 0; f < 6; ++f)
            if (P.faces[f].dist2 < EPA_MINTOL * EPA_MINTOL) {
                int A[3] = {2, 4, 3}, B[3] = {3, 2, 4};
                replace_best_simplex3(P, st, 0, 1, A[f % 3], B[f % 3]);
                return POLY_TO_3;
            }
        return 2;                                                   // P2_NONCONVEX
    }
    fill_map(P, 6);
    return 0;
}

inline int polytope4(thread const Meshes &M, thread Polytope &P, thread Status &st, thread Geom &g1, thread Geom &g2) {
    for (int i = 0; i < 4; ++i) poly_insert(P, st.simplex[i]);
    P.center = (((P.verts[0].vert + P.verts[1].vert) + P.verts[2].vert) + P.verts[3].vert) * 0.25f;
    int F[4][6] = {{0, 1, 2, 1, 3, 2}, {0, 3, 1, 2, 3, 0}, {0, 2, 3, 0, 3, 1}, {3, 2, 1, 2, 0, 1}};
    float d[4];
    for (int f = 0; f < 4; ++f) {
        d[f] = attach_face(P, F[f][0], F[f][1], F[f][2], F[f][3], F[f][4], F[f][5]);
        if (d[f] < EPA_MINDIST) { replace_simplex(P, st, 3, F[f][0], F[f][1], F[f][2]); return POLY_TO_3; }
    }
    if (!test_tetra(P.verts[0].vert, P.verts[1].vert, P.verts[2].vert, P.verts[3].vert)) {
        int best = 0;
        for (int f = 1; f < 4; ++f) if (d[f] < d[best]) best = f;
        if (d[best] < EPA_MINTOL * EPA_MINTOL) { replace_simplex(P, st, 3, F[best][0], F[best][1], F[best][2]); return POLY_TO_3; }
        return 9;                                                   // P4_MISSING_ORIGIN
    }
    fill_map(P, 4);
    return 0;
}
