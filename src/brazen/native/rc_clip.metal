// Multi-contact of the native CCD for box and mesh pairs: float32 twin of
// brazen/collision/multi_c.py, ported from MuJoCo 3.10.0 src/engine/engine_collision_gjk.c
// (multicontact, polygonClip, polygonQuad). Copyright 2024 DeepMind Technologies Limited,
// Apache License 2.0 (http://www.apache.org/licenses/LICENSE-2.0); modified: float32, Metal.
// A clipping edge crossing within MC_INTERSECT_TOL of a polygon edge's end still counts (C's
// exact t in [0, 1] test drops vertices on the clipping edge to float32 rounding).
#define MC_INTERSECT_TOL 0.0000003f
#define MC_MAXW 4   // witness pairs: max_contacts 4 prunes larger polygons to a quadrilateral

inline float area4(float3 a, float3 b, float3 c, float3 d) { return 0.5f * length(cross(d - a, b - d) + cross(c - b, a - c)); }

// Largest-area quadrilateral of a polygon with n > 4 vertices (C's rotating search).
inline void polygon_quad(thread const float3 *p, int n, thread int *res) {
    int b = 1, c = 2, d = 3;
    res[0] = 0; res[1] = b; res[2] = c; res[3] = d;
    float m = area4(p[0], p[b], p[c], p[d]);
    for (int a = 0; a < n; ++a) {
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

// Clip polygon face2 by the edges of face1 (normal n); witness pairs (w2 = point, w1 = w2 - dir).
inline int polygon_clip(thread const float3 *face1, int n1, thread const float3 *face2, int n2, float3 n, float3 dir,
                        thread float3 *w1, thread float3 *w2) {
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
        float pd = dot(pn, a);
        int nc = 0;
        for (int i = 0; i < np; ++i) {
            float3 P = poly[i], Q = i < np - 1 ? poly[i + 1] : poly[0];
            bool in1 = dot(P - a, pn) > -RC_MINVAL, in2 = dot(Q - a, pn) > -RC_MINVAL;
            if (!in1 && !in2) continue;
            if (in1 && in2) { out[nc++] = Q; continue; }
            float3 ab = Q - P;
            float temp = dot(pn, ab);
            float t = temp == 0.0f ? CCD_MAX : (pd - dot(pn, P)) / temp;
            if (t > -MC_INTERSECT_TOL && t < 1.0f + MC_INTERSECT_TOL) out[nc++] = P + ab * clamp(t, 0.0f, 1.0f);
            if (in2) out[nc++] = Q;
        }
        thread float3 *tmp = poly; poly = out; out = tmp;
        np = nc;
    }
    if (np < 1) return 0;
    if (np > 4) {
        int q[4];
        polygon_quad(poly, np, q);
        for (int i = 0; i < 4; ++i) { w2[i] = poly[q[i]]; w1[i] = w2[i] - dir; }
        return 4;
    }
    if (n2 == 2 && np > 2) {
        int b1 = 0, b2 = 1;
        float maxd = 0.0f;
        for (int i = 0; i < np; ++i)
            for (int j = i + 1; j < np; ++j) { float d2 = sq(poly[j] - poly[i]); if (d2 > maxd) { maxd = d2; b1 = i; b2 = j; } }
        w2[0] = poly[b1]; w2[1] = poly[b2];
        w1[0] = w2[0] - dir; w1[1] = w2[1] - dir;
        return 2;
    }
    for (int i = 0; i < np; ++i) { w2[i] = poly[i]; w1[i] = w2[i] - dir; }
    return np;
}

inline int feature_normals(thread const Meshes &M, thread const Feature &F, thread const Geom &g, float3 dir,
                           thread float3 *out, thread int *ids) {
    if (g.type == G_BOX) return box_normals(F, g.rot, dir, out, ids);
    if (g.type == G_MESH) return mesh_normals(M, F, g, out, ids);
    return 0;
}

// Witness pairs from the final EPA face (st.x1/x2 is the single pair); returns their count,
// 1 (the single pair) when no face pair or face-edge pair aligns.
inline int multicontact(thread const Meshes &M, thread const Polytope &P, int f, thread const Status &st,
                        thread const Geom &g1, thread const Geom &g2, thread float3 *w1, thread float3 *w2) {
    w1[0] = st.x1; w2[0] = st.x2;
    Feature F1 = feature_dim(P, f, false), F2 = feature_dim(P, f, true);
    float3 dir = st.x2 - st.x1;
    float3 n1[MC_MAXN], n2[MC_MAXN], ends[MC_MAXN];
    int k1[MC_MAXN], k2[MC_MAXN];
    int nn1 = feature_normals(M, F1, g1, -dir, n1, k1), nn2 = feature_normals(M, F2, g2, dir, n2, k2);
    int mi = -1, mj = -1;
    for (int i = 0; i < nn1 && mi < 0; ++i)
        for (int j = 0; j < nn2; ++j)
            if (dot(n1[i], n2[j]) < 0.0f && length(cross(n1[i], n2[j])) < MC_EDGE_TOL) { mi = i; mj = j; break; }
    bool edge1 = false, edge2 = false;
    if (mi < 0) {
        float3 e[MC_MAXN];
        if (F1.dim < 3 && F1.dim <= F2.dim) {
            int ne = edge_normals(M, F1, g1, e, ends);
            for (int i = 0; i < nn2 && mi < 0; ++i)
                for (int j = 0; j < ne; ++j) if (fabs(dot(e[j], n2[i])) < MC_EDGE_TOL) { mi = j; mj = i; break; }
            edge1 = true;
        } else if (F2.dim < 3) {
            int ne = edge_normals(M, F2, g2, e, ends);
            for (int i = 0; i < nn1 && mi < 0; ++i)
                for (int j = 0; j < ne; ++j) if (fabs(dot(e[j], n1[i])) < MC_EDGE_TOL) { mi = j; mj = i; break; }
            edge2 = true;
        }
        if (mi < 0) return 1;
    }
    float norm = length(dir);
    float3 f1[MC_MAXPOLY], f2[MC_MAXPOLY];
    int v0 = P.faces[f].v[0];
    if (edge1) {
        f1[0] = P.verts[v0].vert1; f1[1] = ends[mi];
        int nf2 = geom_face(M, g2, k2[mj], f2);
        return max(1, polygon_clip(f2, nf2, f1, 2, n2[mj], n2[mj] * -norm, w2, w1));   // flipped back: w1 on geom 1
    }
    int nf1 = geom_face(M, g1, edge2 ? k1[mj] : k1[mi], f1);
    if (edge2) {
        f2[0] = P.verts[v0].vert2; f2[1] = ends[mi];
        return max(1, polygon_clip(f1, nf1, f2, 2, n1[mj], n1[mj] * -norm, w1, w2));
    }
    int nf2 = geom_face(M, g2, k2[mj], f2);
    return max(1, polygon_clip(f1, nf1, f2, nf2, n1[mi], n2[mj] * norm, w1, w2));   // nothing clipped: C keeps the pair
}
