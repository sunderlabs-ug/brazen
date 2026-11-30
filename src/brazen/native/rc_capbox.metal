// Sphere-box and capsule-box: float32 twin of brazen/collision/capsule_box.py, ported from
// MuJoCo 3.10.0 src/engine/engine_collision_box.c (mjraw_SphereBox, mjraw_CapsuleBox).
// Copyright 2016 Svetoslav Kolev, Apache License 2.0 (http://www.apache.org/licenses/LICENSE-2.0);
// modified: float32, Metal; C's dead 2D block in the edge loop is left out.

inline void cb_sphere_box(float3 p1, float r1, thread const Geom &b, float margin, float limit, thread PairContacts &C) {
    float3 center = rtmul(b.rot, p1 - b.pos);
    float sz[3] = {b.size.x, b.size.y, b.size.z}, ce[3] = {center.x, center.y, center.z}, cl[3];
    for (int i = 0; i < 3; ++i) cl[i] = sz[i] > 0.0f ? clamp(ce[i], -sz[i], sz[i]) : ce[i];
    float3 clamped = float3(cl[0], cl[1], cl[2]), tmp = clamped - center;
    float dist = sqrt(dot(tmp, tmp));
    tmp = dist < RC_MINVAL ? float3(1.0f, 0.0f, 0.0f) : tmp * (1.0f / dist);
    if (dist - r1 > margin) return;
    float3 pos, normal;
    if (dist <= RC_MINVAL) {
        float closest = (sz[0] + sz[1] + sz[2]) * 2.0f;
        int k = 0;
        for (int i = 0; i < 6; ++i) {
            float c = fabs((i % 2 ? 1.0f : -1.0f) * sz[i / 2] - ce[i / 2]);
            if (closest > c) { closest = c; k = i; }
        }
        float nr[3] = {0.0f, 0.0f, 0.0f};
        nr[k / 2] = k % 2 ? -1.0f : 1.0f;
        float3 nearest = float3(nr[0], nr[1], nr[2]);
        pos = center + nearest * ((r1 - closest) / 2.0f);
        normal = rmul(b.rot, nearest);
        dist = -closest;
    } else {
        float3 deepest = center + tmp * r1;
        pos = clamped * 0.5f + deepest * 0.5f;
        normal = rmul(b.rot, tmp);
    }
    np_add(C, dist - r1, rmul(b.rot, pos) + b.pos, normal, limit);
}

// Closest box edge to the capsule segment (C's edge loop); updates best and the edge state.
inline void cb_edges(float3 pos, float3 ha, float hl, float3 s, thread float &best, thread float &segpos,
                     thread float &boxpos, thread int &corner, thread int &edge, thread int &cltype) {
    float sz[3] = {s.x, s.y, s.z}, h[3] = {ha.x, ha.y, ha.z};
    for (int j = 0; j < 3; ++j)
        for (int i = 0; i < 8; ++i) {
            if (i & (1 << j)) continue;
            float t3[3] = {(i & 1 ? 1.0f : -1.0f) * sz[0], (i & 2 ? 1.0f : -1.0f) * sz[1], (i & 4 ? 1.0f : -1.0f) * sz[2]};
            t3[j] = 0.0f;
            float3 dif = float3(t3[0], t3[1], t3[2]) - pos;
            float df[3] = {dif.x, dif.y, dif.z};
            float ma = sz[j] * sz[j], mb = -sz[j] * h[j], mc = hl * hl;
            float u = -sz[j] * df[j], v = dot(ha, dif), det = ma * mc - mb * mb;
            if (fabs(det) < RC_MINVAL) continue;
            float idet = 1.0f / det;
            float x1 = (mc * u - mb * v) * idet, x2 = (ma * v - mb * u) * idet;
            int s1 = 1, s2 = 1;
            if (x1 > 1.0f) { x1 = 1.0f; s1 = 2; x2 = (v - mb) * (1.0f / mc); }
            else if (x1 < -1.0f) { x1 = -1.0f; s1 = 0; x2 = (v + mb) * (1.0f / mc); }
            if (x2 > 1.0f || x2 < -1.0f) {
                s2 = x2 > 1.0f ? 2 : 0;
                x1 = s2 == 2 ? (u - mb) * (1.0f / ma) : (u + mb) * (1.0f / ma);
                x2 = s2 == 2 ? 1.0f : -1.0f;
                if (x1 > 1.0f) { x1 = 1.0f; s1 = 2; } else if (x1 < -1.0f) { x1 = -1.0f; s1 = 0; }
            }
            float3 d = dif + ha * -x2;
            float dd[3] = {d.x, d.y, d.z};
            dd[j] += sz[j] * x1;
            float d2 = dd[0] * dd[0] + dd[1] * dd[1] + dd[2] * dd[2];
            int c1 = s1 * 3 + s2;
            if (d2 < best - RC_MINVAL) {
                best = d2; segpos = x2; boxpos = x1; corner = i + (1 << j) * (c1 / 6); edge = j; cltype = c1;
            }
        }
}

inline void cb_capsule_box(thread const Geom &c, thread const Geom &b, float margin, float limit, thread PairContacts &C) {
    float hl = c.size.y, secondpos = -4.0f;
    float3 pos = rtmul(b.rot, c.pos - b.pos), axis = rtmul(b.rot, rcol(c.rot, 2)), ha = axis * hl;
    float sz[3] = {b.size.x, b.size.y, b.size.z}, h[3] = {ha.x, ha.y, ha.z}, ax3[3] = {axis.x, axis.y, axis.z};
    int axisdir = (ha.x > 0.0f ? 1 : 0) + (ha.y > 0.0f ? 2 : 0) + (ha.z > 0.0f ? 4 : 0);
    float best = margin + 2.0f * (c.size.x + hl + sz[0] + sz[1] + sz[2]), segpos = 0.0f, boxpos = 0.0f;
    int cltype = -4, clface = -1, corner = 0, edge = 0;
    for (int i = -1; i <= 1; i += 2) {
        float3 t = pos + ha * float(i);
        float t1[3] = {t.x, t.y, t.z}, t2[3] = {t.x, t.y, t.z};
        int c1 = 0, c2 = -1;
        for (int j = 0; j < 3; ++j) {
            if (t1[j] < -sz[j]) { c1++; c2 = j; t1[j] = -sz[j]; }
            else if (t1[j] > sz[j]) { c1++; c2 = j; t1[j] = sz[j]; }
        }
        if (c1 > 1) continue;
        float3 d = float3(t1[0] - t2[0], t1[1] - t2[1], t1[2] - t2[2]);
        float dist = d.x * d.x + d.y * d.y + d.z * d.z;
        if (dist < best) { best = dist; segpos = float(i); cltype = -2 + i; clface = c2; }
    }
    cb_edges(pos, ha, hl, b.size, best, segpos, boxpos, corner, edge, cltype);
    if (cltype == -4) return;
    if (cltype >= 0 && cltype / 3 != 1) {
        int c1 = axisdir ^ corner;
        if (c1 != 0 && c1 != 7) {
            float mul = 1.0f, de = 1.0f - segpos, dp = 1.0f + segpos;
            if (!(c1 == 1 || c1 == 2 || c1 == 4)) { mul = -1.0f; c1 = 7 - c1; dp = 1.0f - segpos; de = 1.0f + segpos; }
            int ax = c1 == 1 ? 0 : (c1 == 2 ? 1 : 2), ax1 = (ax + 1) % 3, ax2 = (ax + 2) % 3;
            if (ax3[ax] * ax3[ax] > 0.5f) {
                secondpos = de;
                float e1 = 2.0f * sz[ax] / fabs(h[ax]);
                if (e1 < secondpos) secondpos = e1;
                secondpos *= mul;
            } else {
                secondpos = dp;
                float e1 = 2.0f * sz[ax1] / fabs(h[ax1]);
                if (e1 < secondpos) secondpos = e1;
                e1 = 2.0f * sz[ax2] / fabs(h[ax2]);
                if (e1 < secondpos) secondpos = e1;
                secondpos *= -mul;
            }
        }
    } else if (cltype >= 0) {
        int c1 = (axisdir ^ corner) & (7 - (1 << edge));
        if (c1 == 1 || c1 == 2 || c1 == 4) {
            int ax = edge, ax1 = (edge + 1) % 3, ax2 = (edge + 2) % 3;
            if (fabs(ax3[ax1]) > fabs(ax3[ax2])) ax1 = ax2;
            ax2 = 3 - ax - ax1;
            float mul = (c1 & (1 << ax2)) ? 1.0f : -1.0f;
            secondpos = (c1 & (1 << ax2)) ? 1.0f - segpos : 1.0f + segpos;
            float e1 = 2.0f * sz[ax2] / fabs(h[ax2]);
            if (e1 < secondpos) secondpos = e1;
            float e2 = (((axisdir & (1 << ax)) != 0) == ((c1 & (1 << ax2)) != 0)) ? 1.0f - boxpos : 1.0f + boxpos;
            e1 = sz[ax] * e2 / fabs(h[ax]);
            if (e1 < secondpos) secondpos = e1;
            secondpos *= mul;
        }
    } else if (clface != -1) {
        float mul = cltype == -3 ? 1.0f : -1.0f;
        secondpos = 2.0f;
        float3 t = pos + ha * -mul;
        float t1[3] = {t.x, t.y, t.z};
        for (int i = 0; i < 3; ++i) {
            if (i == clface) continue;
            float e1 = (sz[i] - t1[i]) / h[i] * mul;
            if (e1 > 0.0f && e1 < secondpos) secondpos = e1;
            e1 = (-sz[i] - t1[i]) / h[i] * mul;
            if (e1 > 0.0f && e1 < secondpos) secondpos = e1;
        }
        secondpos *= mul;
    }
    cb_sphere_box(rmul(b.rot, pos + ha * segpos) + b.pos, c.size.x, b, margin, limit, C);
    if (secondpos > -3.0f) cb_sphere_box(rmul(b.rot, pos + ha * (secondpos + segpos)) + b.pos, c.size.x, b, margin, limit, C);
}
