// Closed-form pairs of planes, spheres, capsules and cylinders: float32 twin of
// brazen/collision/primitives.py, ported from MuJoCo 3.10.0 src/engine/engine_collision_primitive.c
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

inline void pr_capsule_capsule(thread const Geom &a, thread const Geom &b, float margin, float limit, thread PairContacts &C) {
    float3 axis1 = rcol(a.rot, 2) * a.size.y, axis2 = rcol(b.rot, 2) * b.size.y, dif = a.pos - b.pos;
    float ma = dot(axis1, axis1), mb = -dot(axis1, axis2), mc = dot(axis2, axis2);
    float u = -dot(axis1, dif), v = dot(axis2, dif), det = ma * mc - mb * mb;
    if (fabs(det) >= RC_MINVAL) {
        float x1 = (mc * u - mb * v) / det, x2 = (ma * v - mb * u) / det;
        if (x1 > 1.0f) { x1 = 1.0f; x2 = (v - mb) / mc; }
        else if (x1 < -1.0f) { x1 = -1.0f; x2 = (v + mb) / mc; }
        if (x2 > 1.0f) { x2 = 1.0f; x1 = clamp((u - mb) / ma, -1.0f, 1.0f); }
        else if (x2 < -1.0f) { x2 = -1.0f; x1 = clamp((u + mb) / ma, -1.0f, 1.0f); }
        pr_sphere_sphere(axis1 * x1 + a.pos, a.rot, a.size.x, axis2 * x2 + b.pos, b.rot, b.size.x, margin, limit, C);
        return;
    }
    pr_sphere_sphere(a.pos + axis1, a.rot, a.size.x, axis2 * clamp((v - mb) / mc, -1.0f, 1.0f) + b.pos, b.rot, b.size.x,
                     margin, limit, C);
    pr_sphere_sphere(a.pos - axis1, a.rot, a.size.x, axis2 * clamp((v + mb) / mc, -1.0f, 1.0f) + b.pos, b.rot, b.size.x,
                     margin, limit, C);
    if (C.n >= 2) return;
    pr_sphere_sphere(axis1 * clamp((u - mb) / ma, -1.0f, 1.0f) + a.pos, a.rot, a.size.x, b.pos + axis2, b.rot, b.size.x,
                     margin, limit, C);
    if (C.n >= 2) return;
    pr_sphere_sphere(axis1 * clamp((u + mb) / ma, -1.0f, 1.0f) + a.pos, a.rot, a.size.x, b.pos - axis2, b.rot, b.size.x,
                     margin, limit, C);
}
