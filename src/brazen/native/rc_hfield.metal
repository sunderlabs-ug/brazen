// Heightfield pass, part 2 of 2 (part 1, rc_hfield_warp.metal: tile addressing, prisms, MuJoCo Warp's
// GJK): the per-pair prism walk in MuJoCo C or MuJoCo Warp mode, Warp's contact choice, the kernel.
// Ported from MuJoCo 4.0.1 (C mode) and MuJoCo Warp 3.10 (Apache License 2.0); see part 1.

struct HfCand { float dist; packed_float3 pos, normal; };

inline void hf_write(device atomic_uint *counts, device float *contacts, uint max_con, uint e, uint k, float dist, float3 pos,
                     float3 normal) {
    uint slot = atomic_fetch_add_explicit(counts + e, 1u, memory_order_relaxed);
    if (slot >= max_con) return;
    Rot F = make_frame(normal);
    float3 rows[3] = {F.r0, F.r1, F.r2};
    device float *c = contacts + RC_CW * ((size_t)e * max_con + slot);
    c[0] = dist; c[1] = pos.x; c[2] = pos.y; c[3] = pos.z;
    for (int r = 0; r < 3; ++r) { c[4 + 3 * r] = rows[r].x; c[5 + 3 * r] = rows[r].y; c[6 + 3 * r] = rows[r].z; }
    c[13] = as_type<float>(k);
}

// Strict-greater scan of Warp's selection (first index of the maximum).
inline int hf_pick(thread const HfCand *C, int n, int s0, int s1, int s2, int mode, float3 mp, float3 v, float3 p1, float3 v12,
                   thread float &best) {
    int arg = -1;
    best = -HF_FMAX;
    for (int i = 0; i < n; ++i) {
        if (i == s0 || i == s1 || i == s2) continue;
        float3 p = float3(C[i].pos);
        float sc = mode == 0 ? length(p - mp) : (mode == 1 ? fabs(dot(p - mp, v)) : fabs(dot(p - mp, v)) + fabs(dot(p1 - p, v12)));
        if (sc > best) { best = sc; arg = i; }
    }
    return arg;
}

// The pair's contacts: C mode writes each penetrating prism's contact as it is found, Warp mode
// collects every tested prism as a candidate and writes its four-contact choice.
inline void hf_pair(thread const Meshes &M, thread const HfEnv &E, thread Geom &G, float margin, float gap, uint k,
                    device atomic_uint *counts, device float *contacts, uint max_con, uint e, thread int &deep) {
    float r2 = G.rbound;
    float3 lo = float3(float(-E.c0) * HF_DX, float(-E.r0) * HF_DY, HF_ZBOT) - E.origin;
    float3 hi = float3(float(HF_NCOL - 1 - E.c0) * HF_DX, float(HF_NROW - 1 - E.r0) * HF_DY, HF_ZTOP) - E.origin;
    // box-sphere test (hfield extents against the bounding sphere)
    if (G.pos.x - r2 - margin > hi.x || G.pos.x + r2 + margin < lo.x || G.pos.y - r2 - margin > hi.y ||
        G.pos.y + r2 + margin < lo.y || G.pos.z - r2 - margin > hi.z || G.pos.z + r2 + margin < lo.z) return;
    // support box (sphere: centre +- radius; capsule: segment ends +- radius)
    float3 ext = float3(G.size.x);
    if (G.type == G_CAPSULE) ext = ext + fabs(rcol(G.rot, 2)) * G.size.y;
    float3 bmin = G.pos - ext, bmax = G.pos + ext;
    if (bmin.x - margin > hi.x || bmax.x + margin < lo.x || bmin.y - margin > hi.y || bmax.y + margin < lo.y ||
        bmin.z - margin > hi.z || bmax.z + margin < lo.z) return;
    // MuJoCo C 4 widens the support box by the margin before the sub-grid (the CCD objects carry
    // the margin); MuJoCo Warp raises the prism tops by it instead
    float lift = HF_MODE == 1 ? margin : 0.0f;
    if (HF_MODE == 0) { bmin = bmin - float3(margin); bmax = bmax + float3(margin); }
    int cmin = max(0, int(floor((bmin.x + E.origin.x) / HF_DX)) + E.c0);
    int cmax = min(HF_NCOL - 1, int(ceil((bmax.x + E.origin.x) / HF_DX)) + E.c0);
    int rmin = max(0, int(floor((bmin.y + E.origin.y) / HF_DY)) + E.r0);
    int rmax = min(HF_NROW - 1, int(ceil((bmax.y + E.origin.y) / HF_DY)) + E.r0);
    float zmin = bmin.z;
    Prism P;
    P.zb = HF_ZBOT - E.origin.z;
    HfCand C[HF_MODE == 1 ? HF_MAXCON : 1];
    int n = 0, nout = 0;
    for (int r = rmin; r < rmax; ++r) {
        P.t[1] = hf_vertex(E, r + 1, cmin); P.t[1].z += lift;
        P.t[2] = hf_vertex(E, r, cmin); P.t[2].z += lift;
        for (int c = cmin + 1; c <= cmax; ++c)
            for (int i = 0; i < 2; ++i) {
                if (n >= HF_MAXCON) continue;
                float3 v = hf_vertex(E, r + 1 - i, c);
                v.z += lift;
                prism_push(P, v);
                if (P.t[0].z < zmin && P.t[1].z < zmin && P.t[2].z < zmin) continue;
                if (HF_MODE == 0) {
                    Geom g1;
                    g1.type = G_HFIELD; g1.mesh = -1;
                    g1.pos = (P.t[0] + P.t[1] + P.t[2] + float3(P.t[0].x, P.t[0].y, P.zb) + float3(P.t[1].x, P.t[1].y, P.zb)
                              + float3(P.t[2].x, P.t[2].y, P.zb)) * (1.0f / 6.0f);
                    g1.rot.r0 = P.t[0]; g1.rot.r1 = P.t[1]; g1.rot.r2 = P.t[2];
                    g1.size = float3(P.zb, 0.0f, 0.0f); g1.rbound = 0.0f;
                    ccd_reset(g1, margin);
                    Geom g2 = G;
                    ccd_reset(g2, margin);
                    PairContacts pc;
                    pc.n = 0; pc.tangent = float3(0.0f);
                    if (penetration(M, g1, g2, margin, margin + gap, HF_TOL, HF_ITERS, 1, pc) > 0 && pc.n > 0) {
                        hf_write(counts, contacts, max_con, e, k, pc.dist[0], pc.pos[0], pc.normal[0]);
                        n += 1;
                    }
                } else {
                    float dist;
                    float3 x1, x2;
                    if (!w_ccd(M, P, G, margin, HF_TOL, HF_ITERS, dist, x1, x2, deep)) continue;
                    if (dist == HF_FMAX) { C[n].dist = dist; C[n].pos = E.hf_origin - E.origin; C[n].normal = float3(0.0f); }
                    else {
                        float3 d = x1 - x2;
                        float ln = length(d);
                        C[n].dist = dist; C[n].pos = (x1 + x2) * 0.5f; C[n].normal = ln > 0.0f ? d / ln : float3(0.0f);
                    }
                    n += 1;
                }
            }
    }
    if (HF_MODE == 0) return;
    // Warp's choice: deepest, farthest from it, farthest from their line, farthest from the triangle
    int mi = -1;
    float md = HF_MAXVAL;
    float3 mp = float3(HF_MAXVAL), mn = float3(HF_MAXVAL);
    for (int i = 0; i < n; ++i) if (C[i].dist < md) { md = C[i].dist; mi = i; mp = float3(C[i].pos); mn = float3(C[i].normal); }
    if (mi >= 0 && C[mi].dist < margin + gap) hf_write(counts, contacts, max_con, e, k, C[mi].dist, float3(C[mi].pos), float3(C[mi].normal));
    float d1, d2, d3;
    int i1 = hf_pick(C, n, mi, -1, -1, 0, mp, float3(0.0f), float3(0.0f), float3(0.0f), d1);
    if (i1 == -1 || (0.0f < d1 && d1 < 1e-3f)) return;
    if (C[i1].dist < margin + gap) hf_write(counts, contacts, max_con, e, k, C[i1].dist, float3(C[i1].pos), float3(C[i1].normal));
    float3 p1 = float3(C[i1].pos);
    int i2 = hf_pick(C, n, mi, i1, -1, 1, mp, cross(mn, mp - p1), float3(0.0f), float3(0.0f), d2);
    if (i2 == -1 || (0.0f < d2 && d2 < 1e-3f)) return;
    if (C[i2].dist < margin + gap) hf_write(counts, contacts, max_con, e, k, C[i2].dist, float3(C[i2].pos), float3(C[i2].normal));
    float3 p2 = float3(C[i2].pos);
    int i3 = hf_pick(C, n, mi, i1, i2, 2, mp, cross(mn, mp - p2), p1, cross(mn, p1 - p2), d3);
    if (i3 == -1 || (0.0f < d3 && d3 < 1e-3f)) return;
    if (C[i3].dist < margin + gap) hf_write(counts, contacts, max_con, e, k, C[i3].dist, float3(C[i3].pos), float3(C[i3].normal));
}

// One thread per (env, heightfield pair), after the scene pass cleared the contact counters.
kernel void rc_hfield_kernel(const device float *vert [[buffer(0)]], const device int *vertadr [[buffer(1)]],
    const device int *vertnum [[buffer(2)]], const device int *graphadr [[buffer(3)]], const device int *graph [[buffer(4)]],
    const device int *polyadr [[buffer(5)]], const device float *polynormal [[buffer(6)]],
    const device int *polyvertadr [[buffer(7)]], const device int *polyvertnum [[buffer(8)]],
    const device int *polyvert [[buffer(9)]], const device int *polymapadr [[buffer(10)]],
    const device int *polymapnum [[buffer(11)]], const device int *polymap [[buffer(12)]],
    const device int *geom_i [[buffer(13)]], const device float *geom_f [[buffer(14)]],
    const device float *frames [[buffer(17)]], device atomic_uint *counts [[buffer(18)]],
    device float *contacts [[buffer(20)]], device float *st [[buffer(27)]], device float *sc [[buffer(28)]],
    device int *status [[buffer(29)]], constant SceneParams &p [[buffer(30)]], uint t [[thread_position_in_grid]]) {
    uint e = t / HF_NPAIR, j = t % HF_NPAIR;
    if (e >= p.n_env || status[e] != 0) return;
    Meshes M = scene_meshes(SCENE_MESH_ARGS);
    const device float *ste = st + (size_t)e * ST_STRIDE, *sce = sc + (size_t)e * SC_STRIDE;
    HfEnv E;
    E.c0 = int(ste[ST_HF]); E.r0 = int(ste[ST_HF + 1]);
    E.hf_origin = float3(ste[ST_HF + 2], ste[ST_HF + 3], ste[ST_HF + 4]);
    E.origin = float3(sce[SC_ORIGIN], sce[SC_ORIGIN + 1], sce[SC_ORIGIN + 2]);
    E.h = sc + (size_t)p.n_env * SC_STRIDE;
    Geom G = scene_geom(geom_i, geom_f, frames, p.n_env, e, HF_GEOM[j]);
    int deep = 0;
    hf_pair(M, E, G, HF_MARGIN[j], HF_GAP[j], uint(HF_PAIR[j]), counts, contacts, p.max_con, e, deep);
}
