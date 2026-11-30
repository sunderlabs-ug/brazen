// EPA polytope of the native CCD: float32 twin of brazen/collision/epa_c.py, ported from MuJoCo
// 3.10.0 src/engine/engine_collision_gjk.c (polytope2/3/4, attachFace). Copyright 2024 DeepMind
// Technologies Limited, Apache License 2.0 (http://www.apache.org/licenses/LICENSE-2.0);
// modified: float32, Metal, fixed capacity, deleted face slots reused.
// Vertices as in C for 35 iterations (mjc_ccdSize): 5 + 35; smooth pairs with margins run all
// iterations. C appends every face (6 x 35 slots); here a new face takes a deleted face's slot
// (the map of live faces, which decides the search order, is C's), so the slots only have to
// hold the live faces of a closed triangulated polytope, 2 V - 4, and the face expanded last
// (EPA falls back to it, so its slot is freed one iteration late). Small compact faces keep the
// per-thread polytope (a stack in device memory) at a quarter of C's. Running out is reported
// (EPA_OVERFLOW), never dropped.
#define EPA_MAXV 40
#define EPA_MAXF (2 * EPA_MAXV - 3)
#define EPA_OVERFLOW -2
#define EPA_MINDIST 1e-30f    // MuJoCo C (double): faces closer than 1e-15 to the origin
#define EPA_MINTOL 1e-15f     // EPA tolerance for discrete geoms (C double: mjMINVAL)
#define POLY_TO_3 -10         // polytope2/4 replaced the simplex by a triangle: run polytope3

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

// test_tetra with the origin on a face counting as inside (closed tetrahedron)
inline bool same_side_closed(float3 p0, float3 p1, float3 p2, float3 p3) {
    float3 n = cross(p1 - p0, p2 - p0);
    float d1 = dot(n, p3 - p0), d2 = dot(n, -p0);
    return (d1 > 0.0f && d2 >= 0.0f) || (d1 < 0.0f && d2 <= 0.0f);
}
inline bool test_tetra_closed(float3 p0, float3 p1, float3 p2, float3 p3) {
    return same_side_closed(p0, p1, p2, p3) && same_side_closed(p1, p2, p3, p0) && same_side_closed(p2, p3, p0, p1) &&
           same_side_closed(p3, p0, p1, p2);
}

inline bool tri_point_intersect(float3 v1, float3 v2, float3 v3, float3 p) {
    float3 l = tri_affine(v1, v2, v3, p);
    if (l.x < 0.0f || l.y < 0.0f || l.z < 0.0f) return false;
    return length(v1 * l.x + v2 * l.y + v3 * l.z - p) < RC_MINVAL;
}

inline int polytope3(thread const Meshes &M, thread Polytope &P, thread Status &st, thread Geom &g1, thread Geom &g2) {
    float3 v1 = st.simplex[0].vert, v2 = st.simplex[1].vert, v3 = st.simplex[2].vert;
    P.center = (v1 + v2 + v3) * (1.0f / 3.0f);
    float3 n = cross(v2 - v1, v3 - v1);
    float nn = length(n);
    if (nn < RC_MINVAL) return 2;                                   // P3_BAD_NORMAL
    for (int i = 0; i < 3; ++i) poly_insert(P, st.simplex[i]);
    poly_insert(P, epa_support(M, g1, g2, -n, nn));                 // v5 (slot 3)
    poly_insert(P, epa_support(M, g1, g2, n, nn));                  // v4 (slot 4)
    float3 v5 = P.verts[3].vert, v4 = P.verts[4].vert;
    if (tri_point_intersect(v1, v2, v3, v4)) return 3;              // P3_INVALID_V4
    if (tri_point_intersect(v1, v2, v3, v5)) return 4;              // P3_INVALID_V5
    // C checks that the hexahedron encloses the origin only when GJK ended farther than 1e-14;
    // in float32 GJK can stop ~1e-6 short of separated shapes, and EPA on a polytope that misses
    // the origin returned millimetre depths for touching parts, so the check always runs.
    // The origin exactly on a face (a symmetric pose: a peg centred and aligned on a floor)
    // counts as enclosed; C never meets it, since it only checks when GJK ended apart.
    if (!test_tetra_closed(v1, v2, v3, v4) && !test_tetra_closed(v1, v2, v3, v5)) return 5;   // P3_MISSING_ORIGIN
    int F[6][6] = {{4, 0, 1, 1, 3, 2}, {4, 2, 0, 2, 4, 0}, {4, 1, 2, 0, 5, 1},
                   {3, 1, 0, 5, 0, 4}, {3, 0, 2, 3, 1, 5}, {3, 2, 1, 4, 2, 3}};
    for (int f = 0; f < 6; ++f)
        if (attach_face(P, F[f][0], F[f][1], F[f][2], F[f][3], F[f][4], F[f][5]) < EPA_MINDIST) return 6;   // ORIGIN_ON_FACE
    fill_map(P, 6);
    return 0;
}

inline void replace_simplex3(thread Polytope &P, thread Status &st, int a, int b, int c) {
    Vertex va = P.verts[a], vb = P.verts[b], vc = P.verts[c];
    st.nsimplex = 3; st.simplex[0] = va; st.simplex[1] = vb; st.simplex[2] = vc;
    P.nf = 0; P.nv = 0; P.nmap = 0; P.nfree = 0;
}

inline float3 rot120(float3 axis, float3 v) {
    float n = length(axis), u1 = axis.x / n, u2 = axis.y / n, u3 = axis.z / n, s = 0.86602540378f, c = -0.5f;
    float3 r0 = float3(c + u1 * u1 * (1 - c), u1 * u2 * (1 - c) - u3 * s, u1 * u3 * (1 - c) + u2 * s);
    float3 r1 = float3(u2 * u1 * (1 - c) + u3 * s, c + u2 * u2 * (1 - c), u2 * u3 * (1 - c) - u1 * s);
    float3 r2 = float3(u1 * u3 * (1 - c) - u2 * s, u2 * u3 * (1 - c) + u1 * s, c + u3 * u3 * (1 - c));
    return float3(dot(r0, v), dot(r1, v), dot(r2, v));
}

inline int polytope2(thread const Meshes &M, thread Polytope &P, thread Status &st, thread Geom &g1, thread Geom &g2) {
    float3 v1 = st.simplex[0].vert, v2 = st.simplex[1].vert;
    P.center = (v1 + v2) * 0.5f;
    float3 diff = v2 - v1;
    float value = CCD_MAX;
    int index = 0;
    for (int i = 0; i < 3; ++i) if (fabs(comp(diff, i)) < value) { value = fabs(comp(diff, i)); index = i; }
    float3 e = float3(index == 0 ? 1.0f : 0.0f, index == 1 ? 1.0f : 0.0f, index == 2 ? 1.0f : 0.0f);
    float3 d1 = cross(e, diff), d2 = rot120(diff, d1), d3 = rot120(diff, d2);
    poly_insert(P, st.simplex[0]); poly_insert(P, st.simplex[1]);
    poly_insert(P, epa_support(M, g1, g2, d1, length(d1)));
    poly_insert(P, epa_support(M, g1, g2, d2, length(d2)));
    poly_insert(P, epa_support(M, g1, g2, d3, length(d3)));
    int F[6][6] = {{0, 2, 3, 1, 3, 2}, {0, 4, 2, 2, 4, 0}, {0, 3, 4, 0, 5, 1},
                   {1, 3, 2, 5, 0, 4}, {1, 2, 4, 3, 1, 5}, {1, 4, 3, 4, 2, 3}};
    for (int f = 0; f < 6; ++f)
        if (attach_face(P, F[f][0], F[f][1], F[f][2], F[f][3], F[f][4], F[f][5]) < EPA_MINDIST) {
            replace_simplex3(P, st, F[f][0], F[f][1], F[f][2]);
            return POLY_TO_3;
        }
    float3 d12 = v2 - v1, d13 = P.verts[2].vert - v1, d14 = P.verts[3].vert - v1, d15 = P.verts[4].vert - v1;
    float vol1 = det3(d13, d14, d12), vol2 = det3(d14, d15, d12), vol3 = det3(d15, d13, d12);
    bool ray = (vol1 >= 0.0f && vol2 >= 0.0f && vol3 >= 0.0f) || (vol1 <= 0.0f && vol2 <= 0.0f && vol3 <= 0.0f);
    if (!ray) return 1;                                               // P2_NONCONVEX
    fill_map(P, 6);
    return 0;
}

inline int polytope4(thread const Meshes &M, thread Polytope &P, thread Status &st, thread Geom &g1, thread Geom &g2) {
    for (int i = 0; i < 4; ++i) poly_insert(P, st.simplex[i]);
    P.center = (((P.verts[0].vert + P.verts[1].vert) + P.verts[2].vert) + P.verts[3].vert) * 0.25f;
    int F[4][6] = {{0, 1, 2, 1, 3, 2}, {0, 3, 1, 2, 3, 0}, {0, 2, 3, 0, 3, 1}, {3, 2, 1, 2, 0, 1}};
    for (int f = 0; f < 4; ++f)
        if (attach_face(P, F[f][0], F[f][1], F[f][2], F[f][3], F[f][4], F[f][5]) < EPA_MINDIST) {
            replace_simplex3(P, st, F[f][0], F[f][1], F[f][2]);
            return POLY_TO_3;
        }
    if (!test_tetra(P.verts[0].vert, P.verts[1].vert, P.verts[2].vert, P.verts[3].vert)) return 7;   // P4_MISSING_ORIGIN
    fill_map(P, 4);
    return 0;
}
