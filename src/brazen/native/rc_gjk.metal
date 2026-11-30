// GJK of the native CCD: float32 twin of brazen/collision/gjk_c.py, ported from MuJoCo 3.10.0
// src/engine/engine_collision_gjk.c (gjk, gjkIntersect, S1D/S2D/S3D). Copyright 2024 DeepMind
// Technologies Limited, Apache License 2.0 (http://www.apache.org/licenses/LICENSE-2.0);
// modified: float32, Metal.
#define CCD_MAX 1e30f   // mjMAX_LIMIT

struct Status {
    float dist, tolerance, dist_cutoff;
    float3 x1, x2;          // first witness pair (multi-contact writes its own list)
    int nx, max_iterations, gjk_iterations, nsimplex;
    Vertex simplex[4];
};

inline int same_sign(float a, float b) { return (a > 0.0f && b > 0.0f) ? 1 : ((a < 0.0f && b < 0.0f) ? -1 : 0); }
inline float det3(float3 a, float3 b, float3 c) {
    return a.x * (b.y * c.z - b.z * c.y) + a.y * (b.z * c.x - b.x * c.z) + a.z * (b.x * c.y - b.y * c.x);
}

inline bool discrete_geoms(thread const Geom &g1, thread const Geom &g2) {
    if (g1.margin != 0.0f || g2.margin != 0.0f) return false;
    return (g1.type == G_BOX || g1.type == G_MESH) && (g2.type == G_BOX || g2.type == G_MESH);
}

// Projection of the origin on the plane (v1, v2, v3); false when the plane has no normal.
inline bool project_origin_plane(float3 v1, float3 v2, float3 v3, thread float3 &res) {
    float3 d21 = v2 - v1, d31 = v3 - v1, d32 = v3 - v2;
    float3 n = cross(d32, d21);
    float nv = dot(n, v2), nn = dot(n, n);
    if (nn == 0.0f) return false;
    if (nv != 0.0f && nn > RC_MINVAL) { res = n * (nv / nn); return true; }
    n = cross(d21, d31); nv = dot(n, v1); nn = dot(n, n);
    if (nn == 0.0f) return false;
    if (nv != 0.0f && nn > RC_MINVAL) { res = n * (nv / nn); return true; }
    n = cross(d31, d32);
    res = n * (dot(n, v3) / dot(n, n));
    return true;
}

inline void s1d(float3 s1, float3 s2, thread float *out) {
    float3 diff = s2 - s1;
    float scl = -(dot(s2, diff) / dot(diff, diff));
    float3 p = s2 + diff * scl;
    float mu_max = s1.x - s2.x;
    int index = 0;
    for (int i = 1; i < 3; ++i) {
        float mu = comp(s1, i) - comp(s2, i);
        if (fabs(mu) >= fabs(mu_max)) { mu_max = mu; index = i; }
    }
    float c1 = comp(p, index) - comp(s2, index), c2 = comp(s1, index) - comp(p, index);
    bool same = same_sign(mu_max, c1) && same_sign(mu_max, c2);
    out[0] = same ? c1 / mu_max : 0.0f;
    out[1] = same ? c2 / mu_max : 1.0f;
}

inline float area2(float3 p, float3 a, float3 b, int x, int y) {
    return comp(p, x) * comp(a, y) + comp(p, y) * comp(b, x) + comp(a, x) * comp(b, y)
         - comp(p, x) * comp(b, y) - comp(p, y) * comp(a, x) - comp(b, x) * comp(a, y);
}

inline float tri_minor(float3 s1, float3 s2, float3 s3, thread int &x, thread int &y) {
    float m14 = s2.y * s3.z - s2.z * s3.y - s1.y * s3.z + s1.z * s3.y + s1.y * s2.z - s1.z * s2.y;
    float m24 = s2.x * s3.z - s2.z * s3.x - s1.x * s3.z + s1.z * s3.x + s1.x * s2.z - s1.z * s2.x;
    float m34 = s2.x * s3.y - s2.y * s3.x - s1.x * s3.y + s1.y * s3.x + s1.x * s2.y - s1.y * s2.x;
    float a1 = fabs(m14), a2 = fabs(m24), a3 = fabs(m34);
    if (a1 >= a2 && a1 >= a3) { x = 1; y = 2; return m14; }
    if (a2 >= a3) { x = 0; y = 2; return m24; }
    x = 0; y = 1; return m34;
}

inline float3 tri_affine(float3 v1, float3 v2, float3 v3, float3 p) {
    int x, y;
    float m = tri_minor(v1, v2, v3, x, y);
    return float3(area2(p, v2, v3, x, y) / m, area2(p, v3, v1, x, y) / m, area2(p, v1, v2, x, y) / m);
}

inline void s2d(float3 s1, float3 s2, float3 s3, thread float *out) {
    float3 p;
    if (!project_origin_plane(s1, s2, s3, p)) { s1d(s1, s2, out); out[2] = 0.0f; return; }
    int x, y;
    float m = tri_minor(s1, s2, s3, x, y);
    float c[3] = {area2(p, s2, s3, x, y), area2(p, s3, s1, x, y), area2(p, s1, s2, x, y)};
    int k[3] = {same_sign(m, c[0]), same_sign(m, c[1]), same_sign(m, c[2])};
    if (k[0] && k[1] && k[2]) { out[0] = c[0] / m; out[1] = c[1] / m; out[2] = c[2] / m; return; }
    float3 pts[3] = {s1, s2, s3};
    float dmin = CCD_MAX;
    out[0] = out[1] = out[2] = 0.0f;
    for (int drop = 0; drop < 3; ++drop) {
        if (k[drop]) continue;
        int a = drop == 0 ? 1 : 0, b = drop == 2 ? 1 : 2;
        float sub[2];
        s1d(pts[a], pts[b], sub);
        float3 xk = pts[a] * sub[0] + pts[b] * sub[1];
        float d = dot(xk, xk);
        if (drop == 0 || d < dmin) { out[0] = out[1] = out[2] = 0.0f; out[a] = sub[0]; out[b] = sub[1]; dmin = d; }
    }
}

inline void s3d(float3 s1, float3 s2, float3 s3, float3 s4, thread float *out) {
    float c[4] = {-det3(s2, s3, s4), det3(s1, s3, s4), -det3(s1, s2, s4), det3(s1, s2, s3)};
    float m = c[0] + c[1] + c[2] + c[3];
    int k[4] = {same_sign(m, c[0]), same_sign(m, c[1]), same_sign(m, c[2]), same_sign(m, c[3])};
    if (k[0] && k[1] && k[2] && k[3]) { for (int i = 0; i < 4; ++i) out[i] = c[i] / m; return; }
    float3 pts[4] = {s1, s2, s3, s4};
    float dmin = CCD_MAX;
    for (int i = 0; i < 4; ++i) out[i] = 0.0f;
    for (int drop = 0; drop < 4; ++drop) {
        if (k[drop]) continue;
        int idx[3], n = 0;
        for (int i = 0; i < 4; ++i) if (i != drop) idx[n++] = i;
        float sub[3];
        s2d(pts[idx[0]], pts[idx[1]], pts[idx[2]], sub);
        float3 xk = pts[idx[0]] * sub[0] + pts[idx[1]] * sub[1] + pts[idx[2]] * sub[2];
        float d = dot(xk, xk);
        if (drop == 0 || d < dmin) {
            if (drop < 3) for (int i = 0; i < 4; ++i) out[i] = 0.0f;   // as in C, the last face keeps out[3]
            for (int i = 0; i < 3; ++i) out[idx[i]] = sub[i];
            dmin = d;
        }
    }
}

// Signed distance of the face plane (unit normal n) to the origin, CCD_MAX without a normal.
inline float signed_distance(float3 v1, float3 v2, float3 v3, thread float3 &n) {
    n = cross(v3 - v1, v2 - v1);
    float n2 = dot(n, n);
    if (n2 > RC_MINVAL * RC_MINVAL && n2 < 1e20f) { n = n * (1.0f / sqrt(n2)); return dot(n, v1); }
    return CCD_MAX;
}

// 1 contact, 0 none, -1 inconclusive.
inline int gjk_intersect(thread const Meshes &M, thread Status &st, thread Geom &g1, thread Geom &g2) {
    Vertex s[4] = {st.simplex[0], st.simplex[1], st.simplex[2], st.simplex[3]};
    int o[4] = {0, 1, 2, 3};
    for (int k = st.gjk_iterations; k < st.max_iterations; ++k) {
        float3 n[4];
        float d[4];
        d[0] = signed_distance(s[o[2]].vert, s[o[1]].vert, s[o[3]].vert, n[0]);
        d[1] = signed_distance(s[o[0]].vert, s[o[2]].vert, s[o[3]].vert, n[1]);
        d[2] = signed_distance(s[o[1]].vert, s[o[0]].vert, s[o[3]].vert, n[2]);
        d[3] = signed_distance(s[o[0]].vert, s[o[1]].vert, s[o[2]].vert, n[3]);
        if (d[3] == 0.0f || d[2] == 0.0f || d[1] == 0.0f || d[0] == 0.0f) { st.gjk_iterations = k; return -1; }
        int i = d[0] < d[1] ? 0 : 1, j = d[2] < d[3] ? 2 : 3;
        int index = d[i] < d[j] ? i : j;
        if (d[index] > 0.0f) {
            st.nsimplex = 4;
            for (int q = 0; q < 4; ++q) st.simplex[q] = s[o[q]];
            st.gjk_iterations = k;
            return 1;
        }
        s[o[index]] = ccd_support(M, g1, g2, n[index], -n[index]);
        if (dot(n[index], s[o[index]].vert) < 0.0f) { st.nsimplex = 0; st.gjk_iterations = k; return 0; }
        i = (index + 1) & 3; j = (index + 2) & 3;
        int sw = o[i]; o[i] = o[j]; o[j] = sw;
    }
    st.gjk_iterations = st.max_iterations;
    return -1;
}
