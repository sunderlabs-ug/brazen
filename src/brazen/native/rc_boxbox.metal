// Box-box contacts: float32 twin of brazen/collision/boxbox.py, ported from MuJoCo 4.0.1
// src/engine/engine_collision_box.c (mjraw_BoxBox, clipHalfPlane). Copyright 2021 DeepMind
// Technologies Limited, Apache License 2.0 (http://www.apache.org/licenses/LICENSE-2.0);
// modified: float32 (MuJoCo's single-precision rounding scales), Metal. Stage 1: the axis of
// maximum separation among 3 + 3 face normals and 9 edge crosses, faces preferred on near-ties;
// stage 2: an edge axis gives one contact at the closest points of the supporting edges, a face
// axis clips the incident face to the reference face and keeps every vertex within the margin.
#define BB_SEPEPS 1e-6f     // separation slack, times the box scale
#define BB_PAREPS 1e-7f     // sin^2 below which an edge-cross axis is noise
#define BB_SGNEPS 1e-5f     // axis component below which a support corner is ambiguous
#define BB_DUPEPS 1e-10f    // squared relative radius for clip-vertex deduplication
#define BB_EDGEBIAS 1e-6f
#define BB_MAXVERT 12

// R[r][c] = component r of box 2's axis c in box 1's frame (C's rot)
struct BoxPair { float r[3][3]; float3 p21, p12; };

inline int bb_clip(thread float3 *in, int nin, thread float3 *out, int coord, float sign, float limit, thread bool &swapped) {
    float d[BB_MAXVERT];
    bool all = true;
    for (int k = 0; k < nin; ++k) { d[k] = sign * comp(in[k], coord) - limit; all = all && d[k] <= 0.0f; }
    swapped = false;
    if (all) return nin;
    int nout = 0;
    for (int k = 0; k < nin; ++k) {
        int k1 = k + 1 == nin ? 0 : k + 1;
        float dp = d[k], dq = d[k1];
        if (dp <= 0.0f && nout < BB_MAXVERT) out[nout++] = in[k];
        if (((dp < 0.0f && dq > 0.0f) || (dp > 0.0f && dq < 0.0f)) && nout < BB_MAXVERT) {
            float t = dp / (dp - dq);
            out[nout++] = in[k] + (in[k1] - in[k]) * t;
        }
    }
    swapped = true;
    return nout;
}

inline float3 bb_edge_axis(thread const BoxPair &B, int i, int j) {
    int i1 = (i + 1) % 3, i2 = (i + 2) % 3;
    float a[3] = {0.0f, 0.0f, 0.0f};
    a[i1] = -B.r[i2][j]; a[i2] = B.r[i1][j];
    float3 v = float3(a[0], a[1], a[2]);
    float n = length(v);
    return n < RC_MINVAL ? float3(1.0f, 0.0f, 0.0f) : v / n;
}

inline void bb_edge(thread const BoxPair &B, int code, thread const Geom &b1, thread const Geom &b2, float septol, float limit,
                    thread PairContacts &C) {
    int i = (code - 6) / 3, j = (code - 6) % 3, i1 = (i + 1) % 3, i2 = (i + 2) % 3, j1 = (j + 1) % 3, j2 = (j + 2) % 3;
    float3 axis = bb_edge_axis(B, i, j);
    if (dot(axis, B.p21) < 0.0f) axis = -axis;
    float a2[3];
    for (int c = 0; c < 3; ++c) a2[c] = axis.x * B.r[0][c] + axis.y * B.r[1][c] + axis.z * B.r[2][c];
    int amb1 = fabs(comp(axis, i1)) < BB_SGNEPS ? i1 : (fabs(comp(axis, i2)) < BB_SGNEPS ? i2 : -1);
    int amb2 = fabs(a2[j1]) < BB_SGNEPS ? j1 : (fabs(a2[j2]) < BB_SGNEPS ? j2 : -1);
    float s1[3] = {b1.size.x, b1.size.y, b1.size.z}, s2[3] = {b2.size.x, b2.size.y, b2.size.z};
    float3 d2 = float3(B.r[0][j], B.r[1][j], B.r[2][j]);
    float b = comp(d2, i), denom = 1.0f - b * b, best = CCD_MAX;
    float3 w1 = float3(0.0f), w2 = float3(0.0f);
    for (int v1 = 0; v1 < (amb1 >= 0 ? 2 : 1); ++v1)
        for (int v2 = 0; v2 < (amb2 >= 0 ? 2 : 1); ++v2) {
            float c1[3] = {0.0f, 0.0f, 0.0f}, cc[3] = {0.0f, 0.0f, 0.0f};
            c1[i1] = comp(axis, i1) >= 0.0f ? s1[i1] : -s1[i1];
            c1[i2] = comp(axis, i2) >= 0.0f ? s1[i2] : -s1[i2];
            if (amb1 >= 0 && v1) c1[amb1] = -c1[amb1];
            cc[j1] = a2[j1] >= 0.0f ? -s2[j1] : s2[j1];
            cc[j2] = a2[j2] >= 0.0f ? -s2[j2] : s2[j2];
            if (amb2 >= 0 && v2) cc[amb2] = -cc[amb2];
            float3 p1 = float3(c1[0], c1[1], c1[2]);
            float3 c2 = float3(dot(float3(B.r[0][0], B.r[0][1], B.r[0][2]), float3(cc[0], cc[1], cc[2])),
                               dot(float3(B.r[1][0], B.r[1][1], B.r[1][2]), float3(cc[0], cc[1], cc[2])),
                               dot(float3(B.r[2][0], B.r[2][1], B.r[2][2]), float3(cc[0], cc[1], cc[2]))) + B.p21;
            float3 e = c2 - p1;
            float d1e = comp(e, i), d2e = dot(d2, e);
            float s = denom < RC_MINVAL ? 0.0f : (d1e - b * d2e) / denom;
            s = clamp(s, -s1[i], s1[i]);
            float t = clamp(b * s - d2e, -s2[j], s2[j]);
            s = clamp(d1e + b * t, -s1[i], s1[i]);
            float3 q1 = p1 + axis_vec(i, s), q2 = c2 + d2 * t;
            float gap2 = sq(q2 - q1);
            if (gap2 < best) { best = gap2; w1 = q1; w2 = q2; }
        }
    float dist = dot(w2 - w1, axis);
    if (dist > septol) return;
    np_add(C, dist, rmul(b1.rot, (w1 + w2) * 0.5f) + b1.pos, rmul(b1.rot, axis), limit);
}

inline void bb_face(thread const BoxPair &B, int code, thread const Geom &b1, thread const Geom &b2, float margin, float limit,
                    thread PairContacts &C) {
    bool ref1 = code < 3;
    int a = ref1 ? code : code - 3;
    thread const Geom &gr = ref1 ? b1 : b2;
    thread const Geom &gi = ref1 ? b2 : b1;
    float sref[3] = {gr.size.x, gr.size.y, gr.size.z}, sinc[3] = {gi.size.x, gi.size.y, gi.size.z};
    float3 posoi = ref1 ? B.p21 : B.p12;
    float rinc[3][3];
    for (int r = 0; r < 3; ++r) for (int c = 0; c < 3; ++c) rinc[r][c] = ref1 ? B.r[r][c] : B.r[c][r];
    float sg = comp(posoi, a) >= 0.0f ? 1.0f : -1.0f;
    int binc = 0;
    for (int k = 1; k < 3; ++k) if (fabs(rinc[a][k]) > fabs(rinc[a][binc])) binc = k;
    float tinc = sg * rinc[a][binc] > 0.0f ? -1.0f : 1.0f;
    int ax = (a + 1) % 3, ay = (a + 2) % 3, bu = (binc + 1) % 3, bv = (binc + 2) % 3;
    float cx[3], du[3], dv[3];
    for (int r = 0; r < 3; ++r) {
        int c = r == 0 ? ax : (r == 1 ? ay : a);
        cx[r] = comp(posoi, c) + tinc * sinc[binc] * rinc[c][binc];
        du[r] = sinc[bu] * rinc[c][bu];
        dv[r] = sinc[bv] * rinc[c][bv];
    }
    cx[2] = sg * cx[2] - sref[a]; du[2] *= sg; dv[2] *= sg;
    float3 bufA[BB_MAXVERT], bufB[BB_MAXVERT];
    thread float3 *cur = bufA, *spare = bufB;
    const float CS[4][2] = {{1, 1}, {-1, 1}, {-1, -1}, {1, -1}};
    for (int k = 0; k < 4; ++k)
        cur[k] = float3(cx[0] + CS[k][0] * du[0] + CS[k][1] * dv[0], cx[1] + CS[k][0] * du[1] + CS[k][1] * dv[1],
                        cx[2] + CS[k][0] * du[2] + CS[k][1] * dv[2]);
    int n = 4;
    const int CC[4] = {0, 0, 1, 1};
    const float SG[4] = {1.0f, -1.0f, 1.0f, -1.0f};
    for (int q = 0; q < 4; ++q) {
        bool swapped;
        n = bb_clip(cur, n, spare, CC[q], SG[q], CC[q] == 0 ? sref[ax] : sref[ay], swapped);
        if (swapped) { thread float3 *tmp = cur; cur = spare; spare = tmp; }
    }
    float dupe2 = BB_DUPEPS * (sref[ax] * sref[ax] + sref[ay] * sref[ay]);
    float3 acc[BB_MAXVERT];
    int na = 0;
    for (int k = 0; k < n; ++k) {
        if (cur[k].z > margin) continue;
        bool dupe = false;
        for (int q = 0; q < na && !dupe; ++q) { float dx = acc[q].x - cur[k].x, dy = acc[q].y - cur[k].y; dupe = dx * dx + dy * dy < dupe2; }
        if (!dupe) acc[na++] = cur[k];
    }
    float3 normal = rcol(gr.rot, a) * (ref1 ? sg : -sg);
    for (int k = 0; k < na; ++k) {
        float pc[3];
        pc[ax] = acc[k].x; pc[ay] = acc[k].y; pc[a] = sg * (sref[a] + 0.5f * acc[k].z);
        np_add(C, acc[k].z, rmul(gr.rot, float3(pc[0], pc[1], pc[2])) + gr.pos, normal, limit);
    }
}

inline void box_box(thread const Geom &b1, thread const Geom &b2, float margin, float limit, thread PairContacts &C) {
    BoxPair B;
    B.p21 = rtmul(b1.rot, b2.pos - b1.pos);
    B.p12 = rtmul(b2.rot, b1.pos - b2.pos);
    for (int r = 0; r < 3; ++r) for (int c = 0; c < 3; ++c) B.r[r][c] = dot(rcol(b1.rot, r), rcol(b2.rot, c));
    float s1[3] = {b1.size.x, b1.size.y, b1.size.z}, s2[3] = {b2.size.x, b2.size.y, b2.size.z};
    float septol = margin + BB_SEPEPS * (s1[0] + s1[1] + s1[2] + s2[0] + s2[1] + s2[2]);
    float sep_best = -1e10f;
    int code = -1;
    for (int i = 0; i < 3; ++i) {
        float sep = fabs(comp(B.p21, i)) - s1[i] - (fabs(B.r[i][0]) * s2[0] + fabs(B.r[i][1]) * s2[1] + fabs(B.r[i][2]) * s2[2]);
        if (sep > septol) return;
        if (sep > sep_best) { sep_best = sep; code = i; }
    }
    for (int j = 0; j < 3; ++j) {
        float sep = fabs(comp(B.p12, j)) - s2[j] - (fabs(B.r[0][j]) * s1[0] + fabs(B.r[1][j]) * s1[1] + fabs(B.r[2][j]) * s1[2]);
        if (sep > septol) return;
        if (sep > sep_best) { sep_best = sep; code = 3 + j; }
    }
    float sep_face = sep_best;
    int code_face = code;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            int i1 = (i + 1) % 3, i2 = (i + 2) % 3, j1 = (j + 1) % 3, j2 = (j + 2) % 3;
            float ax1 = -B.r[i2][j], ax2 = B.r[i1][j], n2 = ax1 * ax1 + ax2 * ax2;
            if (n2 < BB_PAREPS) continue;
            float inv = 1.0f / sqrt(n2);
            ax1 *= inv; ax2 *= inv;
            float r1 = s1[i1] * fabs(ax1) + s1[i2] * fabs(ax2);
            float r2 = s2[j1] * fabs(ax1 * B.r[i1][j1] + ax2 * B.r[i2][j1]) + s2[j2] * fabs(ax1 * B.r[i1][j2] + ax2 * B.r[i2][j2]);
            float sep = fabs(ax1 * comp(B.p21, i1) + ax2 * comp(B.p21, i2)) - r1 - r2;
            if (sep > septol) return;
            if (sep - BB_EDGEBIAS * fabs(sep) > sep_best && sep > sep_face) { sep_best = sep; code = 6 + 3 * i + j; }
        }
    if (code < 0) return;
    if (code >= 6) {
        float3 axis = bb_edge_axis(B, (code - 6) / 3, (code - 6) % 3);
        float face_dot = code_face < 3 ? fabs(comp(axis, code_face))
                                       : fabs(axis.x * B.r[0][code_face - 3] + axis.y * B.r[1][code_face - 3] + axis.z * B.r[2][code_face - 3]);
        if (face_dot > 0.99f && sep_best < sep_face + 0.05f * fabs(sep_face) + RC_MINVAL) { code = code_face; sep_best = sep_face; }
    }
    if (code >= 6) bb_edge(B, code, b1, b2, septol, limit, C);
    else bb_face(B, code, b1, b2, margin, limit, C);
}
