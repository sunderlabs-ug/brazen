// Box-box contacts: float32 twin of brazen/collision/boxbox.py, ported from MuJoCo 3.10.0
// src/engine/engine_collision_box.c (_boxbox, mjc_BoxBox). Copyright 2016 Svetoslav Kolev,
// Apache License 2.0 (http://www.apache.org/licenses/LICENSE-2.0); modified: float32, Metal.
// Matrices are row-major float[9] as in C; the separating-axis pass picks a face code (0..11)
// or an edge code (12..20); rc_boxbox_edge.metal holds the edge-edge path.
#define BB_MAX 24          // candidate points before mjc_BoxBox's filter (face or edge path: at most 24)
#define BB_MAXCON 8
#define BB_EDGE_MIN RC_MINVAL   // edge axes of (nearly) parallel edges are skipped below this norm
// Exact ties between axes: for aligned boxes, a face axis of box 1, a face axis of box 2 and
// an edge axis can be one and the same axis. C keeps the first of equal values (and needs an
// edge axis to win by a relative 1e-12, which vanishes in float32: 1 - 1e-12f == 1); float32
// rounding would reorder them. So a face axis aligned with an axis of the other box, or an
// edge axis of perpendicular edges (|cos| or cross-product norm within BB_ALIGN of 1), must
// beat the best so far by BB_TIE ulps of the box sizes. Other axes compete exactly as in C:
// nearly aligned boxes in the task scenes (7e-3 rad) have edge axes 20 nm better than a face
// axis. Where C's choice rests on differences below float32 input resolution (0.2 nm for a
// pad 1e-5 rad off a peg face), the contact sets can differ (see the scene validation).
#define BB_TIE 16.0f
#define BB_ALIGN 1e-6f

struct BoxCand { int n; float dist[BB_MAX]; float3 pos[BB_MAX]; float3 normal; };

struct BoxAxes {
    int code; int cle1; int cle2; int inside;
    float pos21[3]; float pos12[3]; float rot[9]; float rotabs[9]; float rottabs[9]; float clnorm[3];
};

inline void bb_rot(Rot R, thread float *m) {
    m[0] = R.r0.x; m[1] = R.r0.y; m[2] = R.r0.z; m[3] = R.r1.x; m[4] = R.r1.y; m[5] = R.r1.z;
    m[6] = R.r2.x; m[7] = R.r2.y; m[8] = R.r2.z;
}
inline float3 bb_v(thread const float *v) { return float3(v[0], v[1], v[2]); }
inline float3 bb_mul(thread const float *m, float3 v) {
    return float3(m[0] * v.x + m[1] * v.y + m[2] * v.z, m[3] * v.x + m[4] * v.y + m[5] * v.z, m[6] * v.x + m[7] * v.y + m[8] * v.z);
}
inline float3 bb_tmul(thread const float *m, float3 v) {
    return float3(m[0] * v.x + m[3] * v.y + m[6] * v.z, m[1] * v.x + m[4] * v.y + m[7] * v.z, m[2] * v.x + m[5] * v.y + m[8] * v.z);
}

// Face code q -> (source index, sign) of each row of rotmore (C's switch blocks).
inline void bb_perm(int q, thread int *idx, thread float *f) {
    idx[0] = 0; idx[1] = 1; idx[2] = 2; f[0] = 1.0f; f[1] = 1.0f; f[2] = 1.0f;
    if (q == 0) { idx[0] = 2; f[0] = -1.0f; idx[2] = 0; }
    else if (q == 1) { idx[1] = 2; f[1] = -1.0f; idx[2] = 1; }
    else if (q == 3) { idx[0] = 2; idx[2] = 0; f[2] = -1.0f; }
    else if (q == 4) { idx[1] = 2; idx[2] = 1; f[2] = -1.0f; }
    else if (q == 5) { f[0] = -1.0f; f[2] = -1.0f; }
}
// rotmore as a matrix: row i has f[i] at column idx[i].
inline void bb_rotmore(int q, thread float *rm) {
    int idx[3]; float f[3];
    bb_perm(q, idx, f);
    for (int i = 0; i < 9; ++i) rm[i] = 0.0f;
    for (int i = 0; i < 3; ++i) rm[3 * i + idx[i]] = f[i];
}

inline bool bb_axes(thread const Geom &b1, thread const Geom &b2, float margin, thread BoxAxes &A) {
    float m1[9], m2[9];
    bb_rot(b1.rot, m1); bb_rot(b2.rot, m2);
    float3 p21 = bb_tmul(m1, b2.pos - b1.pos), p12 = bb_tmul(m2, b1.pos - b2.pos);
    float s1[3] = {b1.size.x, b1.size.y, b1.size.z}, s2[3] = {b2.size.x, b2.size.y, b2.size.z};
    A.pos21[0] = p21.x; A.pos21[1] = p21.y; A.pos21[2] = p21.z;
    A.pos12[0] = p12.x; A.pos12[1] = p12.y; A.pos12[2] = p12.z;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) A.rot[3 * i + j] = m1[i] * m2[j] + m1[3 + i] * m2[3 + j] + m1[6 + i] * m2[6 + j];
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) { A.rotabs[3 * i + j] = fabs(A.rot[3 * i + j]); A.rottabs[3 * j + i] = A.rotabs[3 * i + j]; }
    float penetration = margin;
    for (int i = 0; i < 3; ++i) penetration += s1[i] * 3.0f + s2[i] * 3.0f;
    float tie = BB_TIE * 1.1920929e-7f * (s1[0] + s1[1] + s1[2] + s2[0] + s2[1] + s2[2]);
    A.cle1 = 0; A.cle2 = 0; A.inside = 0;
    A.code = -1;
    for (int i = 0; i < 3; ++i) {
        float plen2 = A.rotabs[3 * i] * s2[0] + A.rotabs[3 * i + 1] * s2[1] + A.rotabs[3 * i + 2] * s2[2];
        float plen1 = A.rotabs[i] * s1[0] + A.rotabs[3 + i] * s1[1] + A.rotabs[6 + i] * s1[2];
        float c1 = -fabs(A.pos21[i]) + s1[i] + plen2;
        float c2 = -fabs(A.pos12[i]) + s2[i] + plen1;
        if (c1 < -margin || c2 < -margin) return false;
        float al1 = max(A.rotabs[3 * i], max(A.rotabs[3 * i + 1], A.rotabs[3 * i + 2]));
        float al2 = max(A.rotabs[i], max(A.rotabs[3 + i], A.rotabs[6 + i]));
        if (c1 < penetration - (al1 > 1.0f - BB_ALIGN ? tie : 0.0f)) { penetration = c1; A.code = i + 3 * (A.pos21[i] < 0.0f ? 1 : 0); }
        if (c2 < penetration - (al2 > 1.0f - BB_ALIGN ? tie : 0.0f)) { penetration = c2; A.code = i + 3 * (A.pos12[i] < 0.0f ? 1 : 0) + 6; }
    }
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            // tmp2 = e_i x (box 2 axis j in box 1's frame) = e_i x column j of rot
            float t[3] = {0.0f, 0.0f, 0.0f};
            if (i == 0) { t[1] = -A.rot[6 + j]; t[2] = A.rot[3 + j]; }
            else if (i == 1) { t[0] = A.rot[6 + j]; t[2] = -A.rot[j]; }
            else { t[0] = -A.rot[3 + j]; t[1] = A.rot[j]; }
            float c1 = sqrt(t[0] * t[0] + t[1] * t[1] + t[2] * t[2]);
            if (c1 < BB_EDGE_MIN) continue;
            float inv = 1.0f / c1;
            t[0] *= inv; t[1] *= inv; t[2] *= inv;
            float c2 = A.pos21[0] * t[0] + A.pos21[1] * t[1] + A.pos21[2] * t[2];
            float c3 = 0.0f;
            for (int k = 0; k < 3; ++k) if (k != i) c3 += s1[k] * fabs(t[k]);
            for (int k = 0; k < 3; ++k) if (k != j) c3 += s2[k] * A.rotabs[3 * i + 3 - k - j] / c1;
            c3 -= fabs(c2);
            if (c3 < -margin) return false;
            if (c3 < penetration * (1.0f - 1e-12f) - (c1 > 1.0f - BB_ALIGN ? tie : 0.0f)) {
                penetration = c3;
                A.cle1 = 0; A.cle2 = 0;
                for (int k = 0; k < 3; ++k)
                    if (k != i && ((t[k] > 0.0f) != (c2 < 0.0f))) A.cle1 += 1 << k;
                for (int k = 0; k < 3; ++k)
                    if (k != j && (((A.rot[3 * i + 3 - k - j] > 0.0f) != (c2 < 0.0f)) != ((k - j + 3) % 3 == 1))) A.cle2 += 1 << k;
                A.code = 12 + i * 3 + j;
                A.clnorm[0] = t[0]; A.clnorm[1] = t[1]; A.clnorm[2] = t[2];
                A.inside = c2 < 0.0f ? 1 : 0;
            }
        }
    return A.code >= 0;
}

inline void bb_push(thread BoxCand &B, float3 p, float d) {
    if (B.n < BB_MAX) { B.pos[B.n] = p; B.dist[B.n] = d; B.n += 1; }
}

// Face case: the incident box's corner, edges and face clipped against the reference face.
inline void bb_face(thread const BoxAxes &A, thread const Geom &b1, thread const Geom &b2, float margin, thread BoxCand &B) {
    int q1 = A.code % 6, q2 = A.code / 6;
    int idx[3]; float f[3], rm[9], r[9], rt[9], p[3], tmp1[3], s[3];
    bb_perm(q1, idx, f);
    bb_rotmore(q1, rm);
    float s1[3] = {b1.size.x, b1.size.y, b1.size.z}, s2[3] = {b2.size.x, b2.size.y, b2.size.z};
    for (int i = 0; i < 3; ++i) {
        if (q2) {   // r = rotmore rot^T
            for (int j = 0; j < 3; ++j) r[3 * i + j] = f[i] * A.rot[3 * j + idx[i]];
            p[i] = A.pos12[idx[i]] * f[i]; tmp1[i] = s2[idx[i]] * f[i]; s[i] = s1[i];
        } else {    // r = rotmore rot
            for (int j = 0; j < 3; ++j) r[3 * i + j] = A.rot[3 * idx[i] + j] * f[i];
            p[i] = A.pos21[idx[i]] * f[i]; tmp1[i] = s1[idx[i]] * f[i]; s[i] = s2[i];
        }
    }
    for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) rt[3 * i + j] = r[3 * j + i];
    float ss[3] = {fabs(tmp1[0]), fabs(tmp1[1]), fabs(tmp1[2])};
    float lx = ss[0], ly = ss[1], hz = ss[2];
    p[2] -= hz;
    int clcorner = 0;
    for (int i = 0; i < 3; ++i) if (r[6 + i] < 0.0f) clcorner += 1 << i;
    float3 lp = bb_v(p);
    for (int i = 0; i < 3; ++i) lp = lp + bb_v(rt + 3 * i) * (s[i] * ((clcorner & (1 << i)) ? 1.0f : -1.0f));
    float3 pts[6];
    pts[0] = lp; pts[1] = float3(0.0f); pts[2] = float3(0.0f);
    int m = 1;
    for (int i = 0; i < 3; ++i)
        if (fabs(r[6 + i]) < 0.5f) { pts[m] = bb_v(rt + 3 * i) * (s[i] * ((clcorner & (1 << i)) ? -2.0f : 2.0f)); m += 1; }
    pts[3] = pts[0] + pts[1]; pts[4] = pts[0] + pts[2]; pts[5] = pts[3] + pts[2];
    float3 ls[4], ld[4];
    int k = 0;
    if (m > 1) { ls[k] = pts[0]; ld[k] = pts[1]; k += 1; }
    if (m > 2) { ls[k] = pts[0]; ld[k] = pts[2]; ls[k + 1] = pts[3]; ld[k + 1] = pts[2]; ls[k + 2] = pts[4]; ld[k + 2] = pts[1]; k += 3; }
    float3 pt[BB_MAX];
    int n = 0;
    for (int i = 0; i < k; ++i)
        for (int q = 0; q < 2; ++q) {
            float a = comp(ls[i], q), b = comp(ld[i], q), c = comp(ls[i], 1 - q), d = comp(ld[i], 1 - q);
            if (fabs(b) > RC_MINVAL)
                for (int j = -1; j <= 1; j += 2) {
                    float l = ss[q] * float(j);
                    float c1 = (l - a) * (1.0f / b);
                    if (c1 < 0.0f || c1 > 1.0f) continue;
                    float c2 = c + d * c1;
                    if (fabs(c2) > ss[1 - q]) continue;
                    if (n < BB_MAX) pt[n++] = ls[i] + ld[i] * c1;
                }
        }
    float a = pts[1].x, b = pts[2].x, c = pts[1].y, d = pts[2].y;
    float c1 = a * d - b * c;
    if (m > 2)
        for (int i = 0; i < 4; ++i) {
            float llx = (i / 2) ? lx : -lx, lly = (i % 2) ? ly : -ly;
            float x = llx - pts[0].x, y = lly - pts[0].y;
            float u = (x * d - y * b) * (1.0f / c1), v = (y * a - x * c) * (1.0f / c1);
            if (u <= 0.0f || v <= 0.0f || u >= 1.0f || v >= 1.0f) continue;
            if (n < BB_MAX) pt[n++] = float3(llx, lly, pts[0].z + u * pts[1].z + v * pts[2].z);
        }
    for (int i = 0; i < (1 << (m - 1)); ++i) {
        float3 t = pts[i == 0 ? 0 : i + 2];
        if (i && (t.x <= -lx || t.x >= lx || t.y <= -ly || t.y >= ly)) continue;
        if (n < BB_MAX) pt[n++] = t;
    }
    float w[9];   // r = (q2 ? mat2 : mat1) rotmore^T
    float mt[9];
    bb_rot(q2 ? b2.rot : b1.rot, mt);
    for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) w[3 * i + j] = mt[3 * i + idx[j]] * f[j];
    float3 origin = q2 ? b2.pos : b1.pos;
    B.normal = float3(w[2], w[5], w[8]) * (q2 ? -1.0f : 1.0f);
    for (int i = 0; i < n; ++i) {
        if (pt[i].z > margin) continue;
        float3 l = float3(pt[i].x, pt[i].y, pt[i].z * 0.5f + hz);
        bb_push(B, bb_mul(w, l) + origin, pt[i].z);
    }
}
