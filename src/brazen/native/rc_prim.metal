// Closed-form pairs of planes, spheres, capsules and cylinders: float32 twin of
// brazen/collision/primitives.py, ported from MuJoCo 4.0.1 src/engine/engine_collision_primitive.c
// (mjraw_PlaneSphere, mjc_PlaneCapsule, mjraw_SphereSphere, mjraw_SphereCapsule,
// mjc_SphereCylinder, mjraw_CapsuleCapsule). Copyright 2021 DeepMind Technologies Limited,
// Apache License 2.0 (http://www.apache.org/licenses/LICENSE-2.0); modified: float32, Metal.

inline void pr_plane_sphere(float3 p1, Rot m1, float3 p2, float r2, float margin, float limit, thread PairContacts &C) {
    float3 n = rcol(m1, 2);
    float cdist = dot(p2 - p1, n);
    if (cdist > margin + r2) return;
    float d = cdist - r2;
    np_add(C, d, p2 + n * (-d / 2.0f - r2), n, limit);
}

inline void pr_plane_capsule(thread const Geom &pl, thread const Geom &c, float margin, float limit, thread PairContacts &C) {
    float3 axis = rcol(c.rot, 2), seg = axis * c.size.y;
    pr_plane_sphere(pl.pos, pl.rot, c.pos + seg, c.size.x, margin, limit, C);
    pr_plane_sphere(pl.pos, pl.rot, c.pos - seg, c.size.x, margin, limit, C);
    C.tangent = axis;
}

inline void pr_sphere_sphere(float3 p1, Rot m1, float r1, float3 p2, Rot m2, float r2, float margin, float limit,
                             thread PairContacts &C) {
    float3 dif = p1 - p2;
    float cdist_sqr = dot(dif, dif), min_dist = margin + r1 + r2;
    if (cdist_sqr > min_dist * min_dist) return;
    float d = sqrt(cdist_sqr) - r1 - r2;
    float3 n = p2 - p1;
    float len = sqrt(dot(n, n));
    if (len < RC_MINVAL) {
        n = cross(rcol(m1, 2), rcol(m2, 2));
        float l2 = sqrt(dot(n, n));
        n = l2 < RC_MINVAL ? float3(1.0f, 0.0f, 0.0f) : n / l2;
    } else {
        n = n / len;
    }
    np_add(C, d, n * (r1 + d / 2.0f) + p1, n, limit);
}

inline void pr_sphere_capsule(thread const Geom &s, thread const Geom &c, float margin, float limit, thread PairContacts &C) {
    float3 axis = rcol(c.rot, 2);
    float x = clamp(dot(axis, s.pos - c.pos), -c.size.y, c.size.y);
    pr_sphere_sphere(s.pos, s.rot, s.size.x, axis * x + c.pos, c.rot, c.size.x, margin, limit, C);
}

inline void pr_sphere_cylinder(thread const Geom &s, thread const Geom &cy, float margin, float limit, thread PairContacts &C) {
    float radius = cy.size.x, height = cy.size.y;
    float3 axis = rcol(cy.rot, 2), vec = s.pos - cy.pos;
    float x = dot(axis, vec);
    float3 a_proj = axis * x, p_proj = vec - a_proj;
    float p_sqr = dot(p_proj, p_proj);
    bool side = fabs(x) < height, cap = p_sqr < radius * radius;
    if (side && cap) {
        if (height - fabs(x) < radius - sqrt(p_sqr)) side = false;
        else cap = false;
    }
    if (side) { pr_sphere_sphere(s.pos, s.rot, s.size.x, a_proj + cy.pos, cy.rot, radius, margin, limit, C); return; }
    if (cap) {
        Rot mc = cy.rot;
        float3 pc = cy.pos + axis * height;
        if (!(x > 0.0f)) {
            pc = cy.pos + axis * -height;
            mc.r0 = float3(-mc.r0.x, mc.r0.y, -mc.r0.z); mc.r1 = float3(-mc.r1.x, mc.r1.y, -mc.r1.z);
            mc.r2 = float3(-mc.r2.x, mc.r2.y, -mc.r2.z);
        }
        int before = C.n;
        pr_plane_sphere(pc, mc, s.pos, s.size.x, margin, limit, C);
        for (int i = before; i < C.n; ++i) C.normal[i] = -C.normal[i];
        return;
    }
    p_proj = p_proj * (radius / sqrt(p_sqr));
    float3 v = axis * (x > 0.0f ? height : -height) + p_proj + cy.pos;
    pr_sphere_sphere(s.pos, s.rot, s.size.x, v, cy.rot, 0.0f, margin, limit, C);
}

struct SegW { float s, t; };
inline SegW seg_w(float s, float t) { SegW w; w.s = s; w.t = t; return w; }
inline SegW clamp_seg(float s, float t, float s0, float s1) {
    if (t < 0.0f) return seg_w(clamp(s0, 0.0f, 1.0f), 0.0f);
    if (t > 1.0f) return seg_w(clamp(s1, 0.0f, 1.0f), 1.0f);
    return seg_w(s, t);
}

// mjc_segWeights: closest-point weights (s on ab, t on cd); two pairs for near-parallel segments.
inline int seg_weights(float3 a, float3 b, float3 c, float3 d, thread SegW *w) {
    float3 ab = b - a, cd = d - c, ca = a - c;
    float d1 = dot(ab, ab), d2 = dot(cd, cd), d3 = dot(cd, ca), d4 = dot(ab, ca), d5 = dot(ab, cd);
    if (d1 <= RC_MINVAL && d2 <= RC_MINVAL) { w[0] = seg_w(0.0f, 0.0f); return 1; }
    if (d1 <= RC_MINVAL) { w[0] = seg_w(0.0f, clamp(d3 / d2, 0.0f, 1.0f)); return 1; }
    if (d2 <= RC_MINVAL) { w[0] = seg_w(clamp(-d4 / d1, 0.0f, 1.0f), 0.0f); return 1; }
    float s0 = -d4 / d1, s1 = (d5 - d4) / d1;
    float3 cr = cross(ab, cd);
    float det = dot(cr, cr);
    if (det > 1e-8f * d1 * d2) {
        float s = clamp(dot(cr, cross(cd, ca)) / det, 0.0f, 1.0f);
        w[0] = clamp_seg(s, (d5 * s + d3) / d2, s0, s1);
        return 1;
    }
    w[0] = clamp_seg(0.0f, d3 / d2, s0, s1);
    w[1] = clamp_seg(1.0f, (d5 + d3) / d2, s0, s1);
    return 2;
}

// mjraw_CapsuleCapsule (MuJoCo 4.0.1): sphere-sphere at the segments' closest points.
inline void pr_capsule_capsule(thread const Geom &a, thread const Geom &b, float margin, float limit, thread PairContacts &C) {
    float3 axis1 = rcol(a.rot, 2) * a.size.y, axis2 = rcol(b.rot, 2) * b.size.y;
    float3 p1 = a.pos - axis1, p2 = a.pos + axis1, q1 = b.pos - axis2, q2 = b.pos + axis2;
    SegW w[2];
    int n = seg_weights(p1, p2, q1, q2, w);
    for (int i = 0; i < n; ++i)
        pr_sphere_sphere(p1 + (p2 - p1) * w[i].s, a.rot, a.size.x, q1 + (q2 - q1) * w[i].t, b.rot, b.size.x, margin, limit, C);
}
