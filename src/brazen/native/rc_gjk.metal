// GJK of the native CCD: float32 twin of brazen/collision/gjk_c.py, ported from MuJoCo 4.0.1
// src/engine/engine_collision_gjk.c (discreteGeom, S1D/S2D/S3D, projectOriginPlane/Line,
// triAffineCoord). Copyright 2024 DeepMind Technologies Limited, Apache License 2.0
// (http://www.apache.org/licenses/LICENSE-2.0); modified: float32, Metal.
#define CCD_MAX 1e30f   // mjMAX_LIMIT

// simplex: GJK's simplex, then EPA's final face (the supports multi-contact reads, C's
// obj->suppvert / suppind with nsupp = nsimplex)
struct Status {
    float dist, tolerance, dist_cutoff;
    float3 x1, x2;          // first witness pair (multi-contact writes its own list)
    int nx, max_iterations, gjk_iterations, nsimplex;
    bool separated;
    Vertex simplex[4];
};

inline int same_sign(float a, float b) { return (a > 0.0f && b > 0.0f) ? 1 : ((a < 0.0f && b < 0.0f) ? -1 : 0); }
inline float det3(float3 a, float3 b, float3 c) {
    return a.x * (b.y * c.z - b.z * c.y) + a.y * (b.z * c.x - b.x * c.z) + a.z * (b.x * c.y - b.y * c.x);
}

// discreteGeom: polytope supports (box, mesh, heightfield prism, a shrunk point or segment), no margin
inline bool discrete_geom(thread const Geom &g) {
    if (g.margin != 0.0f) return false;
    return g.shrink != SHRINK_NONE || g.type == G_BOX || g.type == G_MESH || g.type == G_HFIELD;
}
inline bool discrete_geoms(thread const Geom &g1, thread const Geom &g2) { return discrete_geom(g1) && discrete_geom(g2); }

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
    n = cross(d31, d32); nv = dot(n, v3); nn = dot(n, n);
    if (nn == 0.0f) return false;
    res = n * (nv / nn);
    return true;
}

// Projection of the origin on the line (v1, v2); false when the segment has no length.
inline bool project_origin_line(float3 v1, float3 v2, thread float3 &res) {
    float3 diff = v2 - v1;
    float dd = dot(diff, diff);
    if (dd < RC_MINVAL * RC_MINVAL) return false;
    res = v2 + diff * (-(dot(v2, diff) / dd));
    return true;
}

inline void s1d(float3 s1, float3 s2, thread float *out) {
    float3 p;
    if (!project_origin_line(s1, s2, p)) { out[0] = 0.0f; out[1] = 1.0f; return; }
    float mu_max = s1.x - s2.x;
    int index = 0;
    for (int i = 1; i < 3; ++i) {
        float mu = comp(s1, i) - comp(s2, i);
        if (fabs(mu) >= fabs(mu_max)) { mu_max = mu; index = i; }
    }
    float c1 = comp(p, index) - comp(s2, index), c2 = comp(s1, index) - comp(p, index);
    int k1 = same_sign(mu_max, c1), k2 = same_sign(mu_max, c2);
    if (k1 && k2) { out[0] = c1 / mu_max; out[1] = c2 / mu_max; }
    else if (k1) { out[0] = 1.0f; out[1] = 0.0f; }
    else { out[0] = 0.0f; out[1] = 1.0f; }
}

// minors of the 2-simplex: the axis pair (x, y) of its largest projection
inline void tri_axes(float3 s1, float3 s2, float3 s3, thread int &x, thread int &y, thread float &m) {
    float3 d21 = s2 - s1, d31 = s3 - s1;
    float m14 = d21.y * d31.z - d21.z * d31.y, m24 = d21.x * d31.z - d21.z * d31.x, m34 = d21.x * d31.y - d21.y * d31.x;
    float a1 = fabs(m14), a2 = fabs(m24), a3 = fabs(m34);
    if (a1 >= a2 && a1 >= a3) { x = 1; y = 2; m = m14; }
    else if (a2 >= a3) { x = 0; y = 2; m = m24; }
    else { x = 0; y = 1; m = m34; }
}

inline float3 tri_areas(float3 p, float3 s1, float3 s2, float3 s3, int x, int y) {
    float d1x = comp(s1, x) - comp(p, x), d1y = comp(s1, y) - comp(p, y);
    float d2x = comp(s2, x) - comp(p, x), d2y = comp(s2, y) - comp(p, y);
    float d3x = comp(s3, x) - comp(p, x), d3y = comp(s3, y) - comp(p, y);
    return float3(d2x * d3y - d3x * d2y, d3x * d1y - d1x * d3y, d1x * d2y - d2x * d1y);
}

// triAffineCoord: affine coordinates of p on the triangle
inline float3 tri_affine(float3 v1, float3 v2, float3 v3, float3 p) {
    int x, y;
    float m;
    tri_axes(v1, v2, v3, x, y, m);
    float3 c = tri_areas(p, v1, v2, v3, x, y);
    return c / (c.x + c.y + c.z);
}

inline void s2d(float3 s1, float3 s2, float3 s3, thread float *out) {
    int k[3] = {0, 0, 0};
    float3 p;
    if (project_origin_plane(s1, s2, s3, p)) {
        int x, y;
        float m;
        tri_axes(s1, s2, s3, x, y, m);
        float3 c = tri_areas(p, s1, s2, s3, x, y);
        k[0] = same_sign(m, c.x); k[1] = same_sign(m, c.y); k[2] = same_sign(m, c.z);
        if (k[0] && k[1] && k[2]) { float det = c.x + c.y + c.z; out[0] = c.x / det; out[1] = c.y / det; out[2] = c.z / det; return; }
    }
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
            for (int i = 0; i < 4; ++i) out[i] = 0.0f;
            for (int i = 0; i < 3; ++i) out[idx[i]] = sub[i];
            dmin = d;
        }
    }
}
