// Narrowphase of one geom pair (float32 twin of brazen/collision/collide.narrowphase): MuJoCo
// C's closed-form pairs, and mjc_Convex (native CCD, multi-contact) for the rest. Geoms come in MuJoCo's order (lower type first); mj_collision passes margin + gap
// as the pair margin.

inline void plane_box(thread const Geom &pl, thread const Geom &b, float margin, float limit, thread PairContacts &C) {
    float3 n = rcol(pl.rot, 2);
    float center = dot(b.pos - pl.pos, n);
    int found = 0;
    for (int i = 0; i < 8 && found < 4; ++i) {
        float3 corner = rmul(b.rot, float3((i & 1) ? b.size.x : -b.size.x, (i & 2) ? b.size.y : -b.size.y, (i & 4) ? b.size.z : -b.size.z));
        float ldist = dot(n, corner);
        if (center + ldist > margin || ldist > 0.0f) continue;
        float d = center + ldist;
        np_add(C, d, corner + b.pos - n * (0.5f * d), n, limit);
        ++found;
    }
}

inline void plane_cylinder(thread const Geom &pl, thread const Geom &cy, float limit, thread PairContacts &C) {
    float3 n = rcol(pl.rot, 2), axis = rcol(cy.rot, 2);
    float radius = cy.size.x, halfh = cy.size.y;
    float prjaxis = dot(n, axis);
    if (prjaxis > 0.0f) { axis = -axis; prjaxis = -prjaxis; }
    float dist0 = dot(cy.pos - pl.pos, n);
    float3 vec = axis * prjaxis - n;
    float len = sqrt(dot(vec, vec));
    // upright: the cylinder's x axis (MuJoCo C). Otherwise vec . n = -radius * len exactly; the
    // dot product would cancel to nothing in float32 for a nearly upright part (tilt 2e-4 rad
    // put 7 um of error into the rim depth).
    vec = len >= RC_MINVAL ? vec * (radius / len) : rcol(cy.rot, 0) * radius;
    float prjvec = len >= RC_MINVAL ? -radius * len : dot(vec, n);
    axis = axis * halfh; prjaxis *= halfh;
    float d1 = dist0 + prjaxis + prjvec;
    np_add(C, d1, cy.pos + vec + axis - n * (d1 * 0.5f), n, limit);
    float d2 = dist0 - prjaxis + prjvec;
    np_add(C, d2, cy.pos + vec - axis - n * (d2 * 0.5f), n, limit);
    float d3 = dist0 + prjaxis - prjvec * 0.5f;
    float3 v1 = cross(vec, axis);
    v1 = v1 / length(v1) * (radius * 0.86602540378f);
    np_add(C, d3, cy.pos + v1 + axis - vec * 0.5f - n * (d3 * 0.5f), n, limit);
    np_add(C, d3, cy.pos - v1 + axis - vec * 0.5f - n * (d3 * 0.5f), n, limit);
}

// Float32 conditioning of a box against a much smaller geom: replace the box by its part within
// 2 (rbound + margin) of the other geom's centre (in the box frame). Contacts are unchanged for
// any penetration shallower than that padding (the cut faces lie at least one bounding radius
// beyond the other geom), but the Minkowski points shrink from the box size (e.g. a 0.3 m board
// plate) to the part size, which keeps GJK/EPA resolvable in float32 near touching.
inline void clip_box(thread Geom &box, thread const Geom &other, float margin) {
    float3 c = rtmul(box.rot, other.pos - box.pos);
    float pad = 2.0f * (other.rbound + margin);
    float3 lo = float3(max(-box.size.x, c.x - pad), max(-box.size.y, c.y - pad), max(-box.size.z, c.z - pad));
    float3 hi = float3(min(box.size.x, c.x + pad), min(box.size.y, c.y + pad), min(box.size.z, c.z + pad));
    if (lo.x >= hi.x || lo.y >= hi.y || lo.z >= hi.z) return;   // disjoint: GJK separates them as they are
    box.pos = box.pos + rmul(box.rot, (lo + hi) * 0.5f);
    box.size = (hi - lo) * 0.5f;
}

// Closed-form pairs (MuJoCo C's primitive table entries); false if the pair type is not one.
// reach = margin + gap, as mj_collision passes it.
inline bool primitive(thread const Meshes &M, thread const Geom &g1, thread const Geom &g2, float reach,
                      thread PairContacts &C) {
    int t1 = g1.type, t2 = g2.type;
    if (t1 == G_PLANE) {
        if (t2 == G_SPHERE) pr_plane_sphere(g1.pos, g1.rot, g2.pos, g2.size.x, reach, reach, C);
        else if (t2 == G_CAPSULE) pr_plane_capsule(g1, g2, reach, reach, C);
#if !RC_ROUND_ONLY
        else if (t2 == G_BOX) plane_box(g1, g2, reach, reach, C);
        else if (t2 == G_CYLINDER) plane_cylinder(g1, g2, reach, C);
        else plane_mesh(M, g1, g2, reach, reach, C);
#endif
        return true;
    }
    if (t1 == G_SPHERE) {
        if (t2 == G_SPHERE) pr_sphere_sphere(g1.pos, g1.rot, g1.size.x, g2.pos, g2.rot, g2.size.x, reach, reach, C);
        else if (t2 == G_CAPSULE) pr_sphere_capsule(g1, g2, reach, reach, C);
#if !RC_ROUND_ONLY
        else if (t2 == G_CYLINDER) pr_sphere_cylinder(g1, g2, reach, reach, C);
        else if (t2 == G_BOX) cb_sphere_box(g1.pos, g1.size.x, g2, reach, reach, C);
#endif
        else return false;
        return true;
    }
    if (t1 == G_CAPSULE && t2 == G_CAPSULE) { pr_capsule_capsule(g1, g2, reach, reach, C); return true; }
#if !RC_ROUND_ONLY
    if (t1 == G_CAPSULE && t2 == G_BOX) { cb_capsule_box(g1, g2, reach, reach, C); return true; }
    if (t1 == G_BOX && t2 == G_BOX) { box_box(g1, g2, reach, reach, C); return true; }
#endif
    return false;
}

// mjc_Convex with a large box clipped to the other geom's neighbourhood (either side); the
// clipped result is exact for penetrations shallower than the other geom's bounding radius,
// so deeper ones are redone on the full box.
inline void convex_clipped(thread const Meshes &M, Geom g1, Geom g2, float reach, float tol, int iterations,
                           thread PairContacts &C) {
    bool b1 = g1.type == G_BOX && g2.type != G_BOX, b2 = g2.type == G_BOX && g1.type != G_BOX;
    if (b1 || b2) {
        Geom c1 = g1, c2 = g2;
        if (b1) clip_box(c1, g2, reach); else clip_box(c2, g1, reach);
        convex(M, c1, c2, reach, reach, tol, iterations, C);
        if (C.n == EPA_OVERFLOW || C.n <= 0) return;
        float deepest = C.dist[0];
        for (int i = 1; i < C.n; ++i) deepest = min(deepest, C.dist[i]);
        if (deepest > -(b1 ? g2.rbound : g1.rbound)) return;
        C.n = 0;
    }
    convex(M, g1, g2, reach, reach, tol, iterations, C);
}

// First stage of the scene pass for CCD pairs: GJK only (no polytope state, so it stays light).
// False when the pair has no contact (GJK found it apart, as mjc_Convex would); true when the
// full narrowphase has to run (EPA, or a shallow sphere/capsule contact).
inline bool ccd_gjk(thread const Meshes &M, Geom g1, Geom g2, float reach, float tol, int iterations) {
    if (g1.type == G_BOX && g2.type != G_BOX) clip_box(g1, g2, reach);
    if (g2.type == G_BOX && g1.type != G_BOX) clip_box(g2, g1, reach);
    ccd_reset(g1, reach); ccd_reset(g2, reach);
    Status st;
    ccd_init(st, g1, g2, tol, iterations);
    if (ccd_gjk_phase(M, st, g1, g2)) return st.dist < 0.0f;
    return st.dist <= tol && st.nsimplex > 1 && !st.separated;
}

// All contacts (dist < margin + gap) of geoms g1, g2 with g1.type <= g2.type; n = EPA_OVERFLOW
// when the EPA polytope ran out of space.
inline PairContacts narrowphase(thread const Meshes &M, thread const Geom &g1, thread const Geom &g2, float margin,
                                float gap, float tol, int iterations) {
    PairContacts C;
    C.n = 0; C.tangent = float3(0.0f);
    if (!primitive(M, g1, g2, margin + gap, C)) convex_clipped(M, g1, g2, margin + gap, tol, iterations, C);
    return C;
}
