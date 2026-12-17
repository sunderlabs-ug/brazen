// EPA expansion of the native CCD: float32 twin of brazen/collision/epa_c.epa / horizon /
// epa_witness, ported from MuJoCo 4.0.1 src/engine/engine_collision_gjk.c (epa, horizon,
// horizonRec, epaWitness). Copyright 2024 DeepMind Technologies Limited, Apache License
// 2.0 (http://www.apache.org/licenses/LICENSE-2.0); modified: float32, Metal; C's recursive
// horizon search runs on an explicit stack in the same depth-first order.
#define EPA_MAXH 24   // C's horizon buffer
#define EPA_F32_SLACK 1e-6f   // float32 rounding of a face distance, relative to its vertices (8 ulps)

// The slot is freed for a face of this or a later iteration (no live face refers to it once
// the horizon is stitched: only horizon faces bordered the deleted ones), except the expanded
// face's (reuse false), which epa frees once it is no longer the fallback.
inline void delete_face(thread Polytope &P, int f, bool reuse = true) {
    int idx = P.faces[f].index;
    if (idx >= 0) {
        P.nmap -= 1;
        P.map[idx] = P.map[P.nmap];
        P.faces[P.map[idx]].index = short(idx);
    }
    P.faces[f].index = -2;
    if (reuse) P.free_slots[P.nfree++] = uchar(f);
}

inline int get_edge(thread const Face &f, int vid) { return f.v[0] == vid ? 0 : (f.v[1] == vid ? 1 : 2); }

// Roundoff of p.w - p.p in squared length units. Do not apply this to the
// linear EPA tolerance until converting it to the same units.
#ifndef __METAL_VERSION__
#include <cfloat>
inline float3 fabs(float3 v) { return float3(fabs(v.x), fabs(v.y), fabs(v.z)); }
#endif
inline float projection_error(float3 p, float3 w) {
    return 3.0f * FLT_EPSILON * dot(fabs(p), fabs(w) + fabs(p));
}

inline bool visible(thread const Polytope &P, int f, float3 w) {   // C 4: tolerance relative to the face distance
    float tol = max(EPA_MINTOL * sqrt(P.faces[f].dist2), RC_MINVAL);
    float3 p = float3(P.faces[f].p);
    return dot(p, w) - P.faces[f].dist2 > max(tol, projection_error(p, w));
}

inline bool add_edge(thread int *hf, thread int *he, thread int &nh, int f, int e) {
    if (nh == EPA_MAXH) return false;
    hf[nh] = f; he[nh] = e; nh += 1;
    return true;
}

// horizonRec from (face f0 entered through edge e0): false if f0 is not visible from w.
inline bool horizon_rec(thread Polytope &P, int f0, int e0, float3 w, thread int *hf, thread int *he, thread int &nh,
                        thread bool &overflow) {
    if (!visible(P, f0, w)) return false;
    delete_face(P, f0);
    uchar sf[EPA_MAXF], se[EPA_MAXF], sk[EPA_MAXF];
    int sp = 0;
    sf[0] = uchar(f0); se[0] = uchar(e0); sk[0] = 1; sp = 1;
    while (sp > 0) {
        int t = sp - 1;
        if (sk[t] > 2) { --sp; continue; }
        int i = (se[t] + sk[t]) % 3;
        sk[t] += 1;
        int a = P.faces[sf[t]].adj[i];
        if (P.faces[a].index > -2) {
            int ae = get_edge(P.faces[a], P.faces[sf[t]].v[(i + 1) % 3]);
            if (visible(P, a, w)) {
                delete_face(P, a);
                if (sp == EPA_MAXF) { overflow = true; return true; }
                sf[sp] = uchar(a); se[sp] = uchar(ae); sk[sp] = 1; ++sp;
            } else if (!add_edge(hf, he, nh, a, ae)) {
                overflow = true; return true;
            }
        }
    }
    return true;
}

inline void horizon(thread Polytope &P, int f, float3 w, thread int *hf, thread int *he, thread int &nh, thread bool &overflow) {
    delete_face(P, f, false);
    for (int i = 0; i < 3 && !overflow; ++i) {
        int a = P.faces[f].adj[i];
        int ae = get_edge(P.faces[a], P.faces[f].v[(i + 1) % 3]);
        if (P.faces[a].index > -2 && !horizon_rec(P, a, ae, w, hf, he, nh, overflow))
            if (!add_edge(hf, he, nh, a, ae)) overflow = true;
    }
}

// Returns the face that best approximates the penetration depth, -1 for none, EPA_OVERFLOW
// when the polytope ran out of space.
inline int epa(thread const Meshes &M, thread Polytope &P, thread Status &st, thread Geom &g1, thread Geom &g2) {
    float upper = CCD_MAX, upper2 = CCD_MAX;
    int face = -1;
    float tolerance = discrete_geoms(g1, g2) ? EPA_MINTOL : st.tolerance;
    int kmax = min(st.max_iterations, 1000);
    int hf[EPA_MAXH], he[EPA_MAXH];
    for (int k = 0; k < kmax; ++k) {
        int pface = face;
        float lower2 = CCD_MAX;
        for (int i = 0; i < P.nmap; ++i)
            if (P.faces[P.map[i]].dist2 < lower2) { face = P.map[i]; lower2 = P.faces[face].dist2; }
        if (lower2 > upper2 || face < 0) { face = pface; break; }
        if (pface >= 0) P.free_slots[P.nfree++] = uchar(pface);   // no longer the fallback
        if (lower2 <= 0.0f) break;
        float lower = sqrt(lower2);
        int wi = poly_insert(P, epa_support(M, g1, g2, float3(P.faces[face].p), lower));
        if (P.status == EPA_OVERFLOW) return EPA_OVERFLOW;
        float3 w = P.verts[wi].vert;
        float3 p = float3(P.faces[face].p);
        float proj = dot(p, w), err = projection_error(p, w);
        float upper_k = proj / lower;
        if (upper_k < upper) { upper = upper_k; upper2 = upper * upper; }
        if (proj - lower2 <= max(tolerance * lower, err)) {
            if (k == 0 && lower2 - proj > max(tolerance * lower, err)) face = -1;   // GJK stopped short of separated geoms
            break;
        }
        if (discrete_geoms(g1, g2)) {
            bool repeated = false;
            for (int i = 0; i < wi; ++i)
                if (P.verts[i].index1 == P.verts[wi].index1 && P.verts[i].index2 == P.verts[wi].index2) { repeated = true; break; }
            if (repeated) break;
        }
        int nh = 0;
        bool overflow = false;
        horizon(P, face, w, hf, he, nh, overflow);
        if (overflow) return EPA_OVERFLOW;
        if (nh < 3) { face = -1; break; }
        if (nh > P.nfree + EPA_MAXF - P.nf) return EPA_OVERFLOW;   // C: out of memory for faces
        int slot[EPA_MAXH];   // the new faces' slots: freed ones first, then unused ones
        bool degenerate = false;
        for (int i = 0; i < nh; ++i) slot[i] = P.nfree > 0 ? P.free_slots[--P.nfree] : P.nf++;
        for (int i = 0; i < nh; ++i) {
            int cur = slot[i], nxt = slot[(i + 1) % nh], prev = slot[i == 0 ? nh - 1 : i - 1];
            thread Face &h = P.faces[hf[i]];
            int v1 = h.v[he[i]], v2 = h.v[(he[i] + 1) % 3];
            h.adj[he[i]] = uchar(cur);
            float d2 = attach_face_at(P, cur, wi, v2, v1, prev, hf[i], nxt);
            if (d2 == 0.0f) { degenerate = true; if (i > 0) P.nmap = 0; break; }   // C 4: keep the current face
            // C admits a new face when lower <= its distance <= upper. In float32 a face through
            // (nearly) the origin computes a distance of rounding noise, a few ulps of its vertices'
            // magnitude, which can fall below a lower bound of the same noise: such faces are kept
            // (dropping them sent EPA to a far face: 3.8 mm for a touching mesh peg on a floor).
            float scale = max(length(P.verts[wi].vert), max(length(P.verts[v1].vert), length(P.verts[v2].vert)));
            bool above = d2 >= lower2 || sqrt(d2) >= lower - EPA_F32_SLACK * scale;
            if (above && d2 <= upper2) { P.faces[cur].index = short(P.nmap); P.map[P.nmap++] = uchar(cur); }
        }
        if (degenerate || P.nmap == 0 || face < 0) break;
    }
    if (face >= 0) {
        thread const Face &f = P.faces[face];
        float3 l = tri_affine(P.verts[f.v[0]].vert, P.verts[f.v[1]].vert, P.verts[f.v[2]].vert, float3(f.p));
        st.x1 = P.verts[f.v[0]].vert1 * l.x + P.verts[f.v[1]].vert1 * l.y + P.verts[f.v[2]].vert1 * l.z;
        st.x2 = P.verts[f.v[0]].vert2 * l.x + P.verts[f.v[1]].vert2 * l.y + P.verts[f.v[2]].vert2 * l.z;
        st.dist = -sqrt(f.dist2);
        st.nx = 1;
    } else {
        st.nx = 0; st.dist = 0.0f;
    }
    return face;
}
