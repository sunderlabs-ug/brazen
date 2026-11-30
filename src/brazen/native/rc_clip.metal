// Multi-contact of the native CCD: float32 twin of brazen/collision/multi_c.py, ported from
// MuJoCo 4.0.1 src/engine/engine_collision_gjk.c (mjc_multicontact, polygonClip, hull4, area4,
// planeNormal, halfspace, witnessOnFace, inflate). Copyright 2024 DeepMind Technologies Limited,
// Apache License 2.0 (http://www.apache.org/licenses/LICENSE-2.0); modified: float32, Metal.
// A clipping edge crossing within MC_INTERSECT_TOL of a polygon edge's end still counts (C's
// exact t in [0, 1] test drops vertices on the clipping edge to float32 rounding).
#define MC_INTERSECT_TOL 0.0000003f
#define MC_MAXW 4   // witness pairs: flat faces 4, capsule edges 2

inline float area4(float3 a, float3 b, float3 c, float3 d) { return 0.5f * length(cross(a - c, b - d)); }

// hull4: the maximum-area quadrilateral of a convex polygon with n > 4 vertices.
inline void hull4(thread const float3 *p, int n, thread int *res) {
    int a = 0, b = 1, c = 2, d = 3;
    res[0] = 0; res[1] = 1; res[2] = 2; res[3] = 3;
    float m = area4(p[a], p[b], p[c], p[d]);
    for (; a < n; ++a) {
        while (true) {
            float mn = area4(p[a], p[b], p[c], p[(d + 1) % n]);
            if (mn <= m) break;
            m = mn; d = (d + 1) % n; res[0] = a; res[1] = b; res[2] = c; res[3] = d;
            while (true) {
                mn = area4(p[a], p[b], p[(c + 1) % n], p[d]);
                if (mn <= m) break;
                m = mn; c = (c + 1) % n; res[0] = a; res[1] = b; res[2] = c; res[3] = d;
            }
            while (true) {
                mn = area4(p[a], p[(b + 1) % n], p[c], p[d]);
                if (mn <= m) break;
                m = mn; b = (b + 1) % n; res[0] = a; res[1] = b; res[2] = c; res[3] = d;
            }
        }
        if (b == a) { b = (b + 1) % n; if (c == b) { c = (c + 1) % n; if (d == c) d = (d + 1) % n; } }
    }
}

// witnessOnFace: w1 = v projected on the face plane (point p, normal n), w2 = w1 - dist dir.
inline float witness_on_face(float3 v, float3 p, float3 n, float3 dir, thread float3 &w1, thread float3 &w2) {
    w1 = v - n * dot(v - p, n);
    float dist = dot(w1 - v, dir);
    w2 = w1 - dir * dist;
    return dist;
}

// polygonClip: polygon face2 clipped by the sides of face1 (normal n); vertices farther than margin
// above face1 dropped; witness pairs (w1 on face1, w2) and their distances; returns their count.
inline int polygon_clip(thread const float3 *face1, int n1, thread const float3 *face2, int n2, float3 n, float3 dir,
                        float margin, int ncon, thread float3 *w1, thread float3 *w2, thread float *wd) {
    if (n1 < 3) return 0;
    float3 bufA[2 * MC_MAXPOLY], bufB[2 * MC_MAXPOLY];   // a convex clip has at most n1 + n2 vertices
    thread float3 *poly = bufA, *out = bufB;
    int np = n2;
    for (int i = 0; i < n2; ++i) poly[i] = face2[i];
    for (int e = 0; e < n1; ++e) {
        float3 a = face1[e], b = face1[(e + 1) % n1];
        float3 pn = cross(b - a, (a + n) - a);
        float len = sqrt(dot(pn, pn));
        pn = len < RC_MINVAL ? float3(1.0f, 0.0f, 0.0f) : pn * (1.0f / len);
        int nc = 0;
        for (int i = 0; i < np; ++i) {
            float3 P = poly[i], Q = i < np - 1 ? poly[i + 1] : poly[0];
            float dP = dot(P - a, pn), dQ = dot(Q - a, pn);
            bool in1 = dP > -RC_MINVAL, in2 = dQ > -RC_MINVAL;
            if (!in1 && !in2) continue;
            if (in1 && in2) { out[nc++] = Q; continue; }
            float denom = dP - dQ;
            if (denom != 0.0f) {
                float t = dP / denom;
                if (t > -MC_INTERSECT_TOL && t < 1.0f + MC_INTERSECT_TOL) out[nc++] = P + (Q - P) * clamp(t, 0.0f, 1.0f);
            }
            if (in2) out[nc++] = Q;
        }
        thread float3 *tmp = poly; poly = out; out = tmp;
        np = nc;
    }
    int m = 0;
    for (int i = 0; i < np; ++i) if (dot(poly[i] - face1[0], n) <= margin) poly[m++] = poly[i];
    np = m;
    if (np < 1) return 0;
    if (ncon < 5 && np > 4) {
        int q[4];
        hull4(poly, np, q);
        for (int i = 0; i < 4; ++i) wd[i] = witness_on_face(poly[q[i]], face1[0], n, dir, w1[i], w2[i]);
        return 4;
    }
    if (n2 == 2 && np > 2) {
        int b1 = 0, b2 = 1;
        float maxd = 0.0f;
        for (int i = 0; i < np; ++i)
            for (int j = i + 1; j < np; ++j) { float d2 = sq(poly[j] - poly[i]); if (d2 > maxd) { maxd = d2; b1 = i; b2 = j; } }
        wd[0] = witness_on_face(poly[b1], face1[0], n, dir, w1[0], w2[0]);
        wd[1] = witness_on_face(poly[b2], face1[0], n, dir, w1[1], w2[1]);
        return 2;
    }
    np = min(np, min(ncon, MC_MAXW));
    for (int i = 0; i < np; ++i) wd[i] = witness_on_face(poly[i], face1[0], n, dir, w1[i], w2[i]);
    return np;
}

// mjc_multicontact from the support points behind the first witness pair (st.simplex, st.x1/x2,
// st.dist); witness pairs and distances into w1, w2, wd; returns their count, or 1 with the
// first pair when no face pair (or edge against face) aligns.
inline int multicontact(thread const Meshes &M, thread const Status &st, thread const Geom &g1, thread const Geom &g2,
                        int ncon, thread float3 *w1, thread float3 *w2, thread float *wd) {
    w1[0] = st.x1; w2[0] = st.x2; wd[0] = st.dist;
    if (st.nsimplex < 1) return 1;
    Feature F1 = feature_of(st, false), F2 = feature_of(st, true);
    float3 dir = st.x2 - st.x1;
    float3 n1[MC_MAXN], n2[MC_MAXN], e[MC_MAXN], ends[MC_MAXN];
    int k1[MC_MAXN], k2[MC_MAXN];
    int nn1 = feature_normals(M, F1, g1, -dir, n1, k1), nn2 = feature_normals(M, F2, g2, dir, n2, k2);
    int i = -1, j = -1;
    bool edge1 = false, edge2 = false;
    if (!aligned_faces(n1, nn1, n2, nn2, dir, MC_FACE_TOL, i, j)) {
        bool second_first = (F2.dim < F1.dim || nn2 == 0) && F2.dim < 3 && nn1 > 0;
        for (int k = 0; k < 2 && !edge1 && !edge2; ++k) {
            bool one = (k == 0) != second_first;
            if (one && F1.dim < 3 && nn2 > 0) {
                int ne = edge_normals(M, F1, g1, st.x1, e, ends);
                edge1 = aligned_face_edge(e, ne, n2, nn2, dir, i, j);
            } else if (!one && F2.dim < 3 && nn1 > 0) {
                int ne = edge_normals(M, F2, g2, st.x2, e, ends);
                edge2 = aligned_face_edge(e, ne, n1, nn1, -dir, i, j);
            }
        }
        if (!edge1 && !edge2) return 1;
    }
    float3 f1[MC_MAXPOLY], f2[MC_MAXPOLY];
    int nf1, nf2;
    if (edge1) {
        if (g1.type == G_CYLINDER) nf1 = cylinder_edge(g1, n2[j], f1);
        else { f1[0] = F1.v[0]; f1[1] = ends[i]; nf1 = 2; }
        if (!nf1) return 1;
    } else {
        nf1 = geom_face(M, g1, edge2 ? k1[j] : k1[i], f1);
    }
    if (edge2) {
        if (g2.type == G_CYLINDER) nf2 = cylinder_edge(g2, n1[j], f2);
        else { f2[0] = F2.v[0]; f2[1] = ends[i]; nf2 = 2; }
        if (!nf2) return 1;
    } else {
        nf2 = geom_face(M, g2, k2[j], f2);
    }
    float m1 = g1.type != G_CAPSULE ? 0.5f * g1.margin : 0.0f, m2 = g2.type != G_CAPSULE ? 0.5f * g2.margin : 0.0f;
    float3 normal;
    int nx;
    float3 a1[MC_MAXW], a2[MC_MAXW];
    float ad[MC_MAXW];
    if (edge1) {   // face2 is the reference: its witnesses come back as (x2, x1)
        normal = -n2[j];
        nx = polygon_clip(f2, nf2, f1, nf1, n2[j], normal, m1 + m2, ncon, a2, a1, ad);
    } else if (edge2) {
        normal = n1[j];
        nx = polygon_clip(f1, nf1, f2, nf2, n1[j], -n1[j], m1 + m2, ncon, a1, a2, ad);
    } else {
        normal = -n2[j];
        nx = polygon_clip(f1, nf1, f2, nf2, n1[i], n2[j], m1 + m2, ncon, a1, a2, ad);
    }
    if (nx <= 0) return 1;
    for (int k = 0; k < nx; ++k) {   // inflate by the margins left on the shapes
        w1[k] = m1 != 0.0f ? a1[k] + normal * m1 : a1[k];
        w2[k] = m2 != 0.0f ? a2[k] - normal * m2 : a2[k];
        wd[k] = ad[k] - (m1 + m2);
    }
    return nx;
}
