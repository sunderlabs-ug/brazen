// Box-box edge-edge case and mjc_BoxBox's filter: float32 twin of brazen/collision/boxbox_edge.py
// and boxbox.box_box, ported from MuJoCo 3.10.0 src/engine/engine_collision_box.c. Copyright
// 2016 Svetoslav Kolev, Apache License 2.0 (http://www.apache.org/licenses/LICENSE-2.0);
// modified: float32, Metal. As in C, the corner test's determinant c1 is overwritten by each
// accepted corner's squared distance and reused by the next corner.
inline void bb_edge(thread const BoxAxes &A, thread const Geom &b1, thread const Geom &b2, float margin, thread BoxCand &B) {
    int code = A.code - 12;
    int q1 = code / 3, q2 = code % 3;
    int ax1 = q2 == 1 ? 0 : 1, ax2 = q2 == 2 ? 0 : 2, pax1 = q1 == 1 ? 0 : 1, pax2 = q1 == 2 ? 0 : 2;
    if (A.rotabs[3 * q1 + ax1] < A.rotabs[3 * q1 + ax2]) { ax1 = ax2; ax2 = 3 - q2 - ax1; }
    if (A.rottabs[3 * q2 + pax1] < A.rottabs[3 * q2 + pax2]) { pax1 = pax2; pax2 = 3 - q1 - pax1; }
    int clface = (A.cle1 & (1 << pax2)) ? pax2 : pax2 + 3;
    int idx[3]; float f[3], r[9], rt[9], p[3], rn[3], s[3];
    bb_perm(clface, idx, f);
    float s1[3] = {b1.size.x, b1.size.y, b1.size.z}, s2[3] = {b2.size.x, b2.size.y, b2.size.z};
    float rm[9];
    bb_rotmore(clface, rm);
    for (int i = 0; i < 3; ++i) {
        p[i] = A.pos21[idx[i]] * f[i]; rn[i] = A.clnorm[idx[i]] * f[i];
        for (int j = 0; j < 3; ++j) r[3 * i + j] = A.rot[3 * idx[i] + j] * f[i];
        s[i] = fabs(rm[i] * s1[0] + rm[3 + i] * s1[1] + rm[6 + i] * s1[2]);
    }
    for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) rt[3 * i + j] = r[3 * j + i];
    float lx = s[0], ly = s[1], hz = s[2];
    p[2] -= hz;
    float3 pts4[4];
    for (int h = 0; h < 2; ++h) {
        float sa = (A.cle2 & (1 << ax1)) ? 1.0f : -1.0f, sb = (A.cle2 & (1 << ax2)) ? 1.0f : -1.0f;
        float3 base = bb_v(p) + bb_v(rt + 3 * ax1) * (s2[ax1] * (h ? -sa : sa));
        base = base + bb_v(rt + 3 * ax2) * (s2[ax2] * sb);
        pts4[2 * h] = base + bb_v(rt + 3 * q2) * s2[q2];
        pts4[2 * h + 1] = base + bb_v(rt + 3 * q2) * -s2[q2];
    }
    float3 axi0 = pts4[0], axi1 = pts4[1] - pts4[0], axi2 = pts4[2] - pts4[0];
    if (fabs(rn[2]) < RC_MINVAL) return;
    float innorm = (1.0f / rn[2]) * (A.inside ? -1.0f : 1.0f);
    float3 rnv = bb_v(rn), pu[4], pp[4];
    for (int i = 0; i < 4; ++i) {
        float c1 = -pts4[i].z * (1.0f / rn[2]);
        pu[i] = pts4[i];
        pp[i] = pts4[i] + rnv * c1;
    }
    float3 p0 = pp[0], p1 = pp[1] - pp[0], p2 = pp[2] - pp[0];
    float3 ls[4] = {p0, p0, p0 + p1, p0 + p2}, ld[4] = {p1, p2, p2, p1};
    float3 us[4] = {axi0, axi0, axi0 + axi1, axi0 + axi2}, ud[4] = {axi1, axi2, axi2, axi1};
    float3 pt[BB_MAX];
    float depth[BB_MAX];
    int n = 0;
    for (int i = 0; i < 4; ++i)
        for (int q = 0; q < 2; ++q) {
            float a = comp(ls[i], q), b = comp(ld[i], q), c = comp(ls[i], 1 - q), d = comp(ld[i], 1 - q);
            if (fabs(b) > RC_MINVAL)
                for (int j = -1; j <= 1; j += 2) {
                    if (n >= BB_MAX) continue;
                    float l = s[q] * float(j);
                    float c1 = (l - a) * (1.0f / b);
                    if (c1 < 0.0f || c1 > 1.0f) continue;
                    float c2 = c + d * c1;
                    if (fabs(c2) > s[1 - q]) continue;
                    if ((us[i].z + ud[i].z * c1) * innorm > margin) continue;
                    float3 x = us[i] * 0.5f + ud[i] * (0.5f * c1);
                    float xq = comp(x, q) + 0.5f * l, xo = comp(x, 1 - q) + 0.5f * c2;
                    pt[n] = q == 0 ? float3(xq, xo, x.z) : float3(xo, xq, x.z);
                    depth[n] = pt[n].z * innorm * 2.0f;
                    n += 1;
                }
        }
    int nl = n;
    float a = p1.x, b = p2.x, c = p1.y, d = p2.y;
    float c1 = a * d - b * c, margin2 = margin * margin;
    for (int i = 0; i < 4; ++i) {
        if (n >= BB_MAX) continue;
        float llx = (i / 2) ? lx : -lx, lly = (i % 2) ? ly : -ly;
        float x = llx - p0.x, y = lly - p0.y;
        float u = (x * d - y * b) * (1.0f / c1), v = (y * a - x * c) * (1.0f / c1);
        if (nl == 0) { if ((u < 0.0f || u > 1.0f) && (v < 0.0f || v > 1.0f)) continue; }
        else if (u < 0.0f || u > 1.0f || v < 0.0f || v > 1.0f) continue;
        u = clamp(u, 0.0f, 1.0f); v = clamp(v, 0.0f, 1.0f);
        float3 t1 = pu[0] * (1.0f - u - v) + pu[1] * u;
        t1 = t1 + pu[2] * v;
        float3 t2 = float3(llx, lly, 0.0f) - t1;
        c1 = dot(t2, t2);
        if (t1.z > 0.0f && c1 > margin2) continue;
        pt[n] = (float3(llx, lly, 0.0f) + t1) * 0.5f;
        depth[n] = sqrt(c1) * (t1.z < 0.0f ? -1.0f : 1.0f);
        n += 1;
    }
    int nf = n;
    for (int i = 0; i < 4; ++i) {
        if (n >= BB_MAX) continue;
        float x = pp[i].x, y = pp[i].y;
        if (nl == 0) { if (nf != 0 && (x < -lx || x > lx) && (y < -ly || y > ly)) continue; }
        else if (x < -lx || x > lx || y < -ly || y > ly) continue;
        float e = 0.0f, h[2] = {x * 0.5f, y * 0.5f}, xy[2] = {x, y};
        for (int j = 0; j < 2; ++j) {
            if (xy[j] < -s[j]) { e += (xy[j] + s[j]) * (xy[j] + s[j]); h[j] = -s[j] * 0.5f; }
            else if (xy[j] > s[j]) { e += (xy[j] - s[j]) * (xy[j] - s[j]); h[j] = s[j] * 0.5f; }
        }
        e += pu[i].z * innorm * pu[i].z * innorm;
        if (pu[i].z > 0.0f && e > margin2) continue;
        pt[n] = float3(h[0], h[1], 0.0f) + pu[i] * 0.5f;
        depth[n] = sqrt(e) * (pu[i].z < 0.0f ? -1.0f : 1.0f);
        n += 1;
    }
    float m1[9], w[9];   // w = mat1 rotmore^T
    bb_rot(b1.rot, m1);
    for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) w[3 * i + j] = m1[3 * i + idx[j]] * f[j];
    B.normal = bb_mul(w, rnv) * (A.inside ? -1.0f : 1.0f);
    for (int i = 0; i < n; ++i) bb_push(B, bb_mul(w, float3(pt[i].x, pt[i].y, pt[i].z + hz)) + b1.pos, depth[i]);
}

// mju_outsideBox with inflation 1.01 at box size + margin: 1 outside, -1 inside the deflated box, else 0.
inline int bb_outside(float3 x, thread const Geom &g, float margin) {
    float3 v = rtmul(g.rot, x - g.pos);
    float sz[3] = {g.size.x + margin, g.size.y + margin, g.size.z + margin};
    bool out = false, in = true;
    for (int i = 0; i < 3; ++i) {
        float big = sz[i] * 1.01f, small = sz[i] / 1.01f, c = comp(v, i);
        out = out || c > big || c < -big;
        in = in && c < small && c > -small;
    }
    return out ? 1 : (in ? -1 : 0);
}

inline void box_box(thread const Geom &b1, thread const Geom &b2, float margin, float limit, thread PairContacts &C) {
    BoxAxes A;
    BoxCand B;
    B.n = 0;
    if (!bb_axes(b1, b2, margin, A)) return;
    if (A.code < 12) bb_face(A, b1, b2, margin, B);
    else bb_edge(A, b1, b2, margin, B);
    for (int i = 0; i < B.n && C.n < BB_MAXCON; ++i) {
        int o1 = bb_outside(B.pos[i], b1, margin), o2 = bb_outside(B.pos[i], b2, margin);
        if ((o1 == 1 && o2 != -1) || (o2 == 1 && o1 != -1)) continue;
        bool dupe = false;   // C keeps the last of identical points among the good ones
        for (int j = i + 1; j < B.n && !dupe; ++j) {
            if (B.pos[j].x != B.pos[i].x || B.pos[j].y != B.pos[i].y || B.pos[j].z != B.pos[i].z) continue;
            int p1 = bb_outside(B.pos[j], b1, margin), p2 = bb_outside(B.pos[j], b2, margin);
            dupe = !((p1 == 1 && p2 != -1) || (p2 == 1 && p1 != -1));
        }
        if (!dupe) np_add(C, B.dist[i], B.pos[i], B.normal, limit);
    }
}
