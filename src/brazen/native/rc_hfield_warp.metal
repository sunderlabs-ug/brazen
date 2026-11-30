// Heightfield against the robot's spheres and capsules, float32, part 1 of 2 (rc_hfield.metal: the pass) (goldens: brazen/collision/hfield.py,
// MuJoCo C 4.0.1 mjc_ConvexHField; hfield_warp.py and gjk_warp.py, MuJoCo Warp 3.10's hfield path).
// Ported from MuJoCo 4.0.1 src/engine/engine_collision_convex.c and MuJoCo Warp 3.10
// (collision_convex.py, collision_gjk.py). Copyright 2021-2025 DeepMind Technologies Limited and
// The Newton Developers, Apache License 2.0 (http://www.apache.org/licenses/LICENSE-2.0); modified:
// float32, Metal, heightfield addressed per env.
//
// One thread per (env, heightfield pair). The heightfield is one shared table (HF_NROW x HF_NCOL
// heights in metres) after the step scratch; an env lives in a tile of it: grid point (r, c) lies at
// ((c - c0) dx, (r - r0) dy) in the env's world frame (ST_HF: c0, r0, and the MuJoCo heightfield
// frame's origin in that frame, which MuJoCo Warp's candidate selection reads). Collision runs in
// the env-local frame (SC_ORIGIN subtracted), so float32 keeps sub-micron resolution.
//   HF_MODE 0: MuJoCo C, one contact per penetrating prism (at most 50) by the native CCD.
//   HF_MODE 1: MuJoCo Warp, Warp's GJK and side rule on every prism, then its four-contact choice.
#define HF_MAXCON 50
#define HF_FMAX 1e30f
#define HF_MAXVAL 1e10f

struct HfEnv { int c0, r0; float3 origin, hf_origin; const device float *h; };

inline float hf_z(thread const HfEnv &E, int r, int c) { return E.h[(size_t)r * HF_NCOL + c]; }
inline float3 hf_vertex(thread const HfEnv &E, int r, int c) {
    return float3(float(c - E.c0) * HF_DX - E.origin.x, float(r - E.r0) * HF_DY - E.origin.y, hf_z(E, r, c) - E.origin.z);
}

// The window of the prism walk (addPrismVert): top vertices 3..5; the bottom ones share x, y.
struct Prism { float3 t[3]; float zb; };
inline void prism_push(thread Prism &P, float3 v) { P.t[0] = P.t[1]; P.t[1] = P.t[2]; P.t[2] = v; }
inline float3 prism_v(thread const Prism &P, int i) { return i < 3 ? float3(P.t[i].x, P.t[i].y, P.zb) : P.t[i - 3]; }

// ---- MuJoCo Warp's GJK on (prism, point or segment) -------------------------------------------
struct WSide { int type; float3 pos, axis; float size0, size1, margin; };   // sphere / capsule (axis: capsule z)

inline float3 w_support2(thread const WSide &g, float3 d) {
    if (g.type == G_SPHERE) return g.pos + d * (g.size0 + 0.5f * g.margin);
    float lz = dot(g.axis, d);
    float3 p = d * g.size0 + g.axis * ((lz < 0.0f ? -1.0f : 1.0f) * g.size1);   // R (ld size0) = d size0
    p = g.pos + p;
    return g.margin > 0.0f ? p + d * (0.5f * g.margin) : p;
}

inline float3 w_support_prism(thread const Prism &P, float3 d, thread int &idx) {
    float best = -HF_FMAX;
    float3 p = float3(0.0f);
    for (int i = 0; i < 6; ++i) { float3 v = prism_v(P, i); float t = dot(v, d); if (t > best) { best = t; p = v; } }
    idx = d.z < 0.0f ? -2 : -3;
    return p;
}

inline void s3d_w(float3 s1, float3 s2, float3 s3, float3 s4, thread float *out) {
    float c[4] = {-det3(s2, s3, s4), det3(s1, s3, s4), -det3(s1, s2, s4), det3(s1, s2, s3)};
    float m = c[0] + c[1] + c[2] + c[3];
    int k[4] = {same_sign(m, c[0]), same_sign(m, c[1]), same_sign(m, c[2]), same_sign(m, c[3])};
    if (k[0] && k[1] && k[2] && k[3]) { for (int i = 0; i < 4; ++i) out[i] = c[i] / m; return; }
    float3 pts[4] = {s1, s2, s3, s4};
    float dmin = HF_FMAX;
    bool first = true;
    for (int i = 0; i < 4; ++i) out[i] = 0.0f;
    for (int drop = 0; drop < 4; ++drop) {
        if (k[drop]) continue;
        int idx[3], n = 0;
        for (int i = 0; i < 4; ++i) if (i != drop) idx[n++] = i;
        float sub[3];
        s2d(pts[idx[0]], pts[idx[1]], pts[idx[2]], sub);
        float3 xk = pts[idx[0]] * sub[0] + pts[idx[1]] * sub[1] + pts[idx[2]] * sub[2];
        float d = dot(xk, xk);
        if (first || d < dmin) {
            for (int i = 0; i < 4; ++i) out[i] = 0.0f;
            for (int i = 0; i < 3; ++i) out[idx[i]] = sub[i];
            dmin = d;
        }
        first = false;
    }
}

struct WResult { float dist; float3 x1, x2; int dim; int idx[4]; };

inline WResult w_gjk(float tol, int iters, thread const Prism &P, thread const WSide &g2, float3 x10, float3 x20, float cutoff) {
    WResult res;
    res.dim = 0; res.x1 = float3(0.0f); res.x2 = float3(0.0f);
    float cutoff2 = cutoff * cutoff, tol2 = tol * tol, eps = 0.5f * tol2;
    float3 S[4], S1[4], S2[4];
    int I1[4] = {0, 0, 0, 0}, n = 0;
    float co[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float3 xk = x10 - x20;
    float xold = HF_FMAX;
    for (int it = 0; it < iters; ++it) {
        float xn = dot(xk, xk);
        if (xn < tol2 || fabs(xold - xn) < tol2) break;
        xold = xn;
        float3 dn = xk / sqrt(xn);
        S1[n] = w_support_prism(P, -dn, I1[n]);
        S2[n] = w_support2(g2, dn);
        S[n] = S1[n] - S2[n];
        if (cutoff == 0.0f) {
            if (dot(xk, S[n]) > 0.0f) { res.dist = HF_FMAX; return res; }
        } else if (cutoff < HF_FMAX) {
            float vs = dot(xk, S[n]);
            if (vs > 0.0f && vs * vs / xn >= cutoff2) { res.dist = HF_FMAX; return res; }
        }
        if (dot(xk, xk - S[n]) < eps) break;
        if (n == 3) s3d_w(S[0], S[1], S[2], S[3], co);
        else if (n == 2) { s2d(S[0], S[1], S[2], co); co[3] = 0.0f; }
        else if (n == 1) { s1d(S[0], S[1], co); co[2] = co[3] = 0.0f; }
        else { co[0] = 1.0f; co[1] = co[2] = co[3] = 0.0f; }
        n = 0;
        for (int i = 0; i < 4; ++i) {
            if (co[i] == 0.0f) continue;
            S[n] = S[i]; S1[n] = S1[i]; S2[n] = S2[i]; I1[n] = I1[i]; co[n] = co[i];
            n += 1;
        }
        if (n < 1) break;
        float3 xnext = S[0] * co[0];
        for (int i = 1; i < n; ++i) xnext = xnext + S[i] * co[i];
        float3 dx = xnext - xk;
        if (fabs(dx.x) < RC_MINVAL && fabs(dx.y) < RC_MINVAL && fabs(dx.z) < RC_MINVAL) break;
        xk = xnext;
        if (n == 4) break;
    }
    res.dim = n;
    for (int i = 0; i < 4; ++i) res.idx[i] = I1[i];
    if (n == 0) { res.x1 = x10; res.x2 = x20; }
    else {
        res.x1 = S1[0] * co[0]; res.x2 = S2[0] * co[0];
        for (int i = 1; i < n; ++i) { res.x1 = res.x1 + S1[i] * co[i]; res.x2 = res.x2 + S2[i] * co[i]; }
    }
    res.dist = sqrt(dot(xk, xk));
    return res;
}

// Warp's ccd for one prism: (dist, x1, x2); false when EPA found nothing (no candidate).
inline bool w_ccd(thread const Meshes &M, thread const Prism &P, thread const Geom &g, float margin, float tol, int iters,
                  thread float &dist, thread float3 &x1, thread float3 &x2, thread int &deep) {
    WSide s;
    s.type = g.type; s.pos = g.pos; s.axis = rcol(g.rot, 2); s.size1 = g.size.y; s.margin = 0.0f; s.size0 = 0.0f;
    float full = g.size.x + 0.5f * margin;
    float3 c = float3(0.0f);
    for (int i = 0; i < 6; ++i) c = c + prism_v(P, i);
    c = c * (1.0f / 6.0f);
    WResult r = w_gjk(tol, iters, P, s, c, s.pos, full);
    if (r.dist > tol) {
        if (r.dist == HF_FMAX) { dist = HF_FMAX; x1 = r.x1; x2 = r.x2; return true; }
        bool side = false;
        for (int i = 0; i < r.dim; ++i) side = side || r.idx[i] != r.idx[0];
        if (side) {   // the geom lies beside the prism: vertical drop from the top triangle
            float3 n = float3(0.0f, 0.0f, 1.0f);
            float3 b = s.type == G_SPHERE ? s.pos : s.pos + s.axis * ((dot(s.axis, r.x2) < 0.0f ? -1.0f : 1.0f) * s.size1);
            x2 = b - n * full;
            float3 w = tri_affine(P.t[0], P.t[1], P.t[2], x2);
            if (w.x > 0.0f && w.y > 0.0f && w.z > 0.0f) x1 = P.t[0] * w.x + P.t[1] * w.y + P.t[2] * w.z;
            else {
                float3 p = w.x > 0.0f ? P.t[0] : (w.y > 0.0f ? P.t[1] : P.t[2]);
                x1 = x2 - n * dot(x2 - p, n);
            }
            dist = -length(x1 - x2);
            return true;
        }
        float3 d = r.x2 - r.x1;
        float ln = length(d);
        float3 n = ln > 0.0f ? d / ln : float3(0.0f);
        x1 = r.x1; x2 = r.x2 - n * full;
        dist = r.dist - full;
        return true;
    }
    s.margin = full - g.size.x; s.size0 = g.size.x;
    r = w_gjk(tol, iters, P, s, c, s.pos, 0.0f);
    if (r.dist > tol || r.dim < 2) { dist = r.dist; x1 = r.x1; x2 = r.x2; return true; }
    deep += 1;   // EPA on the full shapes (MuJoCo C's EPA; Warp's is a port of it)
    Geom g1;
    g1.type = G_HFIELD; g1.mesh = -1; g1.pos = c; g1.rot.r0 = P.t[0]; g1.rot.r1 = P.t[1]; g1.rot.r2 = P.t[2];
    g1.size = float3(P.zb, 0.0f, 0.0f); g1.rbound = 0.0f;
    ccd_reset(g1, 0.0f);
    Geom g2 = g;
    ccd_reset(g2, margin);
    float3 w1[MC_MAXW], w2[MC_MAXW];
    float wd[MC_MAXW];
    bool to_epa;
    int nw = mjc_ccd_once(M, g1, g2, tol, iters, 1, wd, w1, w2, to_epa);
    if (nw <= 0) return false;
    dist = wd[0]; x1 = w1[0]; x2 = w2[0];
    return true;
}
