// Scene-level collision for a batch of envs (brazen/collision/scene.py): every env shares the
// model's static candidate pair list. Poses come per env as frames (the step's links and a
// world frame, or the geoms themselves when the pass runs alone) in an env-local frame; each
// geom has a frame and a fixed pose in it, so a geom's pose is formed where it is read.
//   rc_clear  : zero the counters
//   rc_broad  : one thread per (env, rigid-body group): side spheres, geom-vs-side spheres, pair
//               spheres (+ margin + gap; planes always pass); each surviving (env, pair) takes a
//               rank within its pair (groups: brazen/collision/groups.py)
//   rc_scan   : one threadgroup: per-pair counts -> offsets (pairs are ordered primitives, then
//               CCD), so list 0 (primitives) and list 1 (CCD) come out sorted by pair
//   rc_scatter: place every (env, pair) at its pair's offset + rank
//   rc_gjk    : a fixed grid striding over list 1: GJK; penetrating pairs go to list 2
//   rc_prim   : a fixed grid striding over list 0: closed-form pairs
//   rc_narrow (rc_scene_epa.metal): multi-contact after an indirect pair sort of list 2.
// Pair kinds (scene.py): 0 primitive (list 0), 1 CCD (list 1), -1 not ported (never scheduled).
#define RC_CW 14   // floats per contact: dist, pos 3, frame 9, pair id (as float bits)
#define SCENE_MESH_PARAMS const device float *vert, const device int *vertadr, const device int *vertnum, \
    const device int *graphadr, const device int *graph, const device int *polyadr, const device float *polynormal, \
    const device int *polyvertadr, const device int *polyvertnum, const device int *polyvert, \
    const device int *polymapadr, const device int *polymapnum, const device int *polymap
#define SCENE_MESH_ARGS vert, vertadr, vertnum, graphadr, graph, polyadr, polynormal, polyvertadr, polyvertnum, \
    polyvert, polymapadr, polymapnum, polymap

struct SceneParams { uint n_env; uint n_pair; uint n_geom; uint max_con; uint capacity; uint list; float tol; int iterations; uint grid; uint n_group; uint n_prim_pairs; };
#define RC_MAXG 128
#define RC_SLACK 1e-5f   // bounding tests are conservative by 10 um against float32 rounding

#define SCENE_ARGS \
    const device float *vert [[buffer(0)]], const device int *vertadr [[buffer(1)]], \
    const device int *vertnum [[buffer(2)]], const device int *graphadr [[buffer(3)]], \
    const device int *graph [[buffer(4)]], const device int *polyadr [[buffer(5)]], \
    const device float *polynormal [[buffer(6)]], const device int *polyvertadr [[buffer(7)]], \
    const device int *polyvertnum [[buffer(8)]], const device int *polyvert [[buffer(9)]], \
    const device int *polymapadr [[buffer(10)]], const device int *polymapnum [[buffer(11)]], \
    const device int *polymap [[buffer(12)]], const device int *geom_i [[buffer(13)]], \
    const device float *geom_f [[buffer(14)]], const device int *pair_i [[buffer(15)]], \
    const device float *pair_f [[buffer(16)]], const device float *frames [[buffer(17)]], \
    device atomic_uint *counts [[buffer(18)]], device uint *work [[buffer(19)]], \
    device float *contacts [[buffer(20)]], const device int *grp_i [[buffer(21)]], const device float *grp_f [[buffer(22)]], \
    const device int *grp_geom [[buffer(23)]], const device int *grp_pair [[buffer(24)]], \
    device atomic_uint *porder [[buffer(25)]], device uint *temp [[buffer(26)]], \
    constant SceneParams &p [[buffer(30)]], uint t [[thread_position_in_grid]]

// geom_i: (type, mesh, frame) per geom; geom_f: (size 3, rbound, pos 3 and rot 9 in its
// frame) per geom; pair_i: (g1, g2, kind); pair_f: (margin, gap); frames: per frame and env
// (pos 3, rot 9), frame-major so that 32 envs of one frame are contiguous; counts: n_env
// contact counters,
// then the lengths of lists 0, 1, 2, the EPA overflow count, the number of broadphase hits and
// one reserved slot, five sticky maxima and the number of steps to replay after overflow.
// porder: two histograms (n_pair + 1 each), then indirect scan and scatter grids for EPA.
// temp: hits (env, pair, rank), reused after GJK;
// work: lists 0 and 1 back to back in [0, 2 capacity), list 2 from 2 capacity.

#define GI 3    // ints per geom
#define GF 16   // floats per geom

// geom g's pose in env e: frame pose times the geom's pose in the frame (exact for a geom that
// is its own frame: identity local pose)
inline float3 geom_pos(const device int *geom_i, const device float *geom_f, const device float *frames, uint n_env,
                       uint e, int g) {
    const device float *x = frames + 12 * ((size_t)geom_i[GI * g + 2] * n_env + e), *l = geom_f + GF * g + 4;
    return float3(x[0], x[1], x[2]) + float3(x[3] * l[0] + x[4] * l[1] + x[5] * l[2], x[6] * l[0] + x[7] * l[1] + x[8] * l[2],
                                             x[9] * l[0] + x[10] * l[1] + x[11] * l[2]);
}

inline Geom scene_geom(const device int *geom_i, const device float *geom_f, const device float *frames,
                       uint p_n_env, uint e, int g) {
    Geom G;
    G.type = geom_i[GI * g]; G.mesh = geom_i[GI * g + 1];
    G.size = float3(geom_f[GF * g], geom_f[GF * g + 1], geom_f[GF * g + 2]); G.rbound = geom_f[GF * g + 3];
    G.pos = geom_pos(geom_i, geom_f, frames, p_n_env, e, g);
    const device float *x = frames + 12 * ((size_t)geom_i[GI * g + 2] * p_n_env + e), *L = geom_f + GF * g + 7;
    float3 R[3];
    for (int r = 0; r < 3; ++r)
        R[r] = float3(x[3 + 3 * r] * L[0] + x[4 + 3 * r] * L[3] + x[5 + 3 * r] * L[6],
                      x[3 + 3 * r] * L[1] + x[4 + 3 * r] * L[4] + x[5 + 3 * r] * L[7],
                      x[3 + 3 * r] * L[2] + x[4 + 3 * r] * L[5] + x[5 + 3 * r] * L[8]);
    G.rot.r0 = R[0]; G.rot.r1 = R[1]; G.rot.r2 = R[2];
    ccd_reset(G, 0.0f);
    return G;
}

inline void clear_counts(device atomic_uint *counts, constant SceneParams &p, uint t) {
    // the previous step's list lengths and overflow counts go into sticky maxima (counts n_env + 6 ... + 10) that
    // only the host resets, so an overflow in any step of a multi-step command buffer is seen
    if (t >= p.n_env && t < p.n_env + 5)
        atomic_fetch_max_explicit(counts + t + 6, atomic_load_explicit(counts + t, memory_order_relaxed), memory_order_relaxed);
    if (t < p.n_env + 6) atomic_store_explicit(counts + t, 0u, memory_order_relaxed);
}

kernel void rc_clear(SCENE_ARGS) {
    clear_counts(counts, p, t);
    uint stride = p.n_pair + 1;
    if (t < stride) {
        atomic_store_explicit(porder + t, 0u, memory_order_relaxed);
        atomic_store_explicit(porder + stride + t, 0u, memory_order_relaxed);
    }
    if (t < 6) atomic_store_explicit(porder + 2 * stride + t, uint(t % 3 != 0), memory_order_relaxed);
}

#define xp(g) geom_pos(geom_i, geom_f, frames, p.n_env, e, g)

// World centre of a side's bounding sphere: anchor geom's pose applied to its local centre.
inline float3 side_centre(const device int *geom_i, const device float *geom_f, const device float *frames, uint n_env,
                          uint e, int anchor, const device float *c) {
    Geom G = scene_geom(geom_i, geom_f, frames, n_env, e, anchor);
    return G.pos + rmul(G.rot, float3(c[0], c[1], c[2]));
}

inline bool within(float3 a, float3 b, float r) { float3 d = a - b; return dot(d, d) <= r * r; }

// A partial SIMD group can straddle groups and its culled pair lists can
// differ. Reserve one contiguous range per distinct active pair, not per hit.
inline uint pair_rank(device atomic_uint *order, uint k, uint lane) {
    uint pending = uint(simd_vote::vote_t(simd_ballot(true))), rank = 0;
    while (pending) {
        uint leader = ctz(pending), key = simd_shuffle(k, ushort(leader));
        uint peers = uint(simd_vote::vote_t(simd_ballot(k == key))), base = 0;
        if (lane == leader) base = atomic_fetch_add_explicit(order + key, popcount(peers), memory_order_relaxed);
        base = simd_shuffle(base, ushort(leader));
        if (k == key) rank = base + popcount(peers & ((1u << lane) - 1u));
        pending &= ~peers;
    }
    return rank;
}

// One thread per (env, group): side spheres, then each geom against the other side's sphere,
// then the candidate pairs among surviving geoms (bounding spheres + margin + gap per pair).
kernel void rc_broad(SCENE_ARGS, uint lane [[thread_index_in_simdgroup]]) {
    if (t >= p.n_env * p.n_group) return;
    uint q = t / p.n_env, e = t % p.n_env;   // group-major
    const device int *G = grp_i + 7 * q;
    const device float *F = grp_f + 9 * q;
    float ra = F[3], rb = F[7], mm = F[8] + RC_SLACK;
    float3 ca = side_centre(geom_i, geom_f, frames, p.n_env, e, G[0], F), cb = side_centre(geom_i, geom_f, frames, p.n_env, e, G[1], F + 4);
    bool bounded = ra < 1e29f && rb < 1e29f;
    if (bounded && !within(ca, cb, ra + rb + mm)) return;
    int pa[RC_MAXG], pb[RC_MAXG], na = 0, nb = 0;
    for (int i = 0; i < G[3]; ++i) {
        int g = grp_geom[G[2] + i];
        if (rb >= 1e29f || geom_i[GI * g] == G_PLANE || within(xp(g), cb, geom_f[GF * g + 3] + rb + mm)) pa[na++] = i;
    }
    for (int j = 0; j < G[5]; ++j) {
        int g = grp_geom[G[4] + j];
        if (ra >= 1e29f || geom_i[GI * g] == G_PLANE || within(xp(g), ca, geom_f[GF * g + 3] + ra + mm)) pb[nb++] = j;
    }
    // Two passes over the surviving pairs: count, reserve one block of temp slots per SIMD group
    // (one atomic on the shared counter instead of one per hit), then write each hit with its
    // rank within its pair.
    uint hits = 0;
    for (int pass = 0; pass < 2; ++pass) {
        uint slot = 0;
        if (pass == 1) {
            uint before = simd_prefix_exclusive_sum(hits), total = simd_sum(hits), base = 0;
            if (simd_is_first()) base = atomic_fetch_add_explicit(counts + p.n_env + 4, total, memory_order_relaxed);
            slot = simd_broadcast_first(base) + before;
        }
        for (int i = 0; i < na; ++i)
            for (int j = 0; j < nb; ++j) {
                int k = grp_pair[G[6] + pa[i] * G[5] + pb[j]];
                if (k < 0) continue;
                int g1 = pair_i[3 * k], g2 = pair_i[3 * k + 1];
                if (geom_i[GI * g1] != G_PLANE && !within(xp(g1), xp(g2),
                                         geom_f[GF * g1 + 3] + geom_f[GF * g2 + 3] + pair_f[2 * k] + pair_f[2 * k + 1] + RC_SLACK)) continue;
                if (pass == 0) { hits += 1; continue; }
                uint rank = pair_rank(porder, uint(k), lane);
                if (slot < 2 * p.capacity) { temp[3 * slot] = e; temp[3 * slot + 1] = k; temp[3 * slot + 2] = rank; }
                slot += 1;
            }
    }
}

kernel void rc_scan(SCENE_ARGS, uint lid [[thread_index_in_threadgroup]]) {
    if (p.list == 2) porder += p.n_pair + 1;
    threadgroup uint partial[1024];
    uint n = p.n_pair, chunk = (n + 1023) / 1024;
    uint lo = min(lid * chunk, n), hi = min(lo + chunk, n);
    uint sum = 0;
    for (uint i = lo; i < hi; ++i) sum += atomic_load_explicit(porder + i, memory_order_relaxed);
    partial[lid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0) {
        uint acc = 0;
        for (uint i = 0; i < 1024; ++i) { uint v = partial[i]; partial[i] = acc; acc += v; }
        atomic_store_explicit(porder + n, acc, memory_order_relaxed);   // total
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint acc = partial[lid];
    for (uint i = lo; i < hi; ++i) {
        uint v = atomic_load_explicit(porder + i, memory_order_relaxed);
        atomic_store_explicit(porder + i, acc, memory_order_relaxed);
        acc += v;
    }
    threadgroup_barrier(mem_flags::mem_device);
    if (lid == 0 && p.list != 2) {
        uint total = atomic_load_explicit(porder + n, memory_order_relaxed);
        uint n0 = p.n_prim_pairs < n ? atomic_load_explicit(porder + p.n_prim_pairs, memory_order_relaxed) : total;
        atomic_store_explicit(counts + p.n_env, n0, memory_order_relaxed);
        atomic_store_explicit(counts + p.n_env + 1, total - n0, memory_order_relaxed);
        // Freeze the solver before it can consume an incomplete contact list.
        device atomic_uint *pending = counts + p.n_env + 11;
        if (n0 > p.capacity || total - n0 > p.capacity || atomic_load_explicit(pending, memory_order_relaxed))
            atomic_fetch_add_explicit(pending, 1u, memory_order_relaxed);
    }
}

kernel void rc_scatter(SCENE_ARGS) {
    if (atomic_load_explicit(counts + p.n_env + 11, memory_order_relaxed)) return;
    bool epa = p.list == 2;
    uint n = atomic_load_explicit(counts + p.n_env + (epa ? 2 : 4), memory_order_relaxed);
    if (epa) { porder += p.n_pair + 1; work += 4 * p.capacity; }
    for (uint w = t; w < n; w += p.grid) {
        uint e = temp[3 * w], k = temp[3 * w + 1], rank = temp[3 * w + 2];
        uint dest = atomic_load_explicit(porder + k, memory_order_relaxed) + rank;
        work[2 * dest] = e; work[2 * dest + 1] = k;
    }
}

inline void write_contacts(thread const PairContacts &C, device atomic_uint *counts, device float *contacts,
                           uint max_con, uint e, uint k) {
    uint base = atomic_fetch_add_explicit(counts + e, uint(C.n), memory_order_relaxed);
    for (int i = 0; i < C.n; ++i) {
        if (base + i >= max_con) break;
        Rot F = make_frame_t(C.normal[i], C.tangent);
        float3 rows[3] = {F.r0, F.r1, F.r2};
        device float *c = contacts + RC_CW * ((size_t)e * max_con + base + i);
        c[0] = C.dist[i]; c[1] = C.pos[i].x; c[2] = C.pos[i].y; c[3] = C.pos[i].z;
        for (int r = 0; r < 3; ++r) { c[4 + 3 * r] = rows[r].x; c[5 + 3 * r] = rows[r].y; c[6 + 3 * r] = rows[r].z; }
        c[13] = as_type<float>(k);
    }
}

inline Meshes scene_meshes(SCENE_MESH_PARAMS) {
    Meshes M = {vert, vertadr, vertnum, graphadr, graph, polyadr, polynormal, polyvertadr, polyvertnum, polyvert,
                polymapadr, polymapnum, polymap};
    return M;
}

// Primitive pairs from list 0, or a tiled pair-major grid (list 3).
kernel void rc_prim(SCENE_ARGS) {
    Meshes M = scene_meshes(SCENE_MESH_ARGS);
    bool direct = p.list == 3;
    if (!direct && atomic_load_explicit(counts + p.n_env + 11, memory_order_relaxed)) return;
    uint n = direct ? p.n_env * p.n_pair : min(atomic_load_explicit(counts + p.n_env, memory_order_relaxed), p.capacity);
    for (uint w = t; w < n; w += p.grid) {
        uint e, k;
        if (direct) {
            // Visit every pair for a small tile of environments while the
            // centres and frames are hot. Pack the last partial tile tightly.
            constexpr uint tile = 128;
            uint base = w / (tile * p.n_pair) * tile;
            uint offset = w - base * p.n_pair, width = min(tile, p.n_env - base);
            e = base + offset % width;
            k = offset / width;
        } else {
            e = work[2 * w];
            k = work[2 * w + 1];
        }
        int i = pair_i[3 * k], j = pair_i[3 * k + 1];
        if (direct && geom_i[GI * i] != G_PLANE) {
            float margin = pair_f[2 * k], gap = pair_f[2 * k + 1];
#if RC_CACHE_CENTRES
            const device float4 *centres = (const device float4 *)temp;
            float4 x = centres[(size_t)i * p.n_env + e], y = centres[(size_t)j * p.n_env + e];
            if (!within(x.xyz, y.xyz, x.w + y.w + margin + gap + RC_SLACK)) continue;
#else
            if (!within(xp(i), xp(j), geom_f[GF * i + 3] + geom_f[GF * j + 3] + margin + gap + RC_SLACK)) continue;
#endif
        }
        Geom g1 = scene_geom(geom_i, geom_f, frames, p.n_env, e, i);
        Geom g2 = scene_geom(geom_i, geom_f, frames, p.n_env, e, j);
        PairContacts C;
        C.n = 0; C.tangent = float3(0.0f);
        primitive(M, g1, g2, pair_f[2 * k] + pair_f[2 * k + 1], C);
        if (C.n > 0) write_contacts(C, counts, contacts, p.max_con, e, k);
    }
}

// List 1 (CCD pairs, after list 0): GJK only; pairs that may have contacts move to list 2.
kernel void rc_gjk(SCENE_ARGS, uint lane [[thread_index_in_simdgroup]], uint threads [[threads_per_threadgroup]]) {
    if (atomic_load_explicit(counts + p.n_env + 11, memory_order_relaxed)) return;
    porder += p.n_pair + 1;
    Meshes M = scene_meshes(SCENE_MESH_ARGS);
    uint base = atomic_load_explicit(counts + p.n_env, memory_order_relaxed);
    uint n = min(atomic_load_explicit(counts + p.n_env + 1, memory_order_relaxed), 2 * p.capacity - base);
    for (uint w = t; w < n; w += p.grid) {
        uint e = work[2 * (base + w)], k = work[2 * (base + w) + 1];
        Geom g1 = scene_geom(geom_i, geom_f, frames, p.n_env, e, pair_i[3 * k]);
        Geom g2 = scene_geom(geom_i, geom_f, frames, p.n_env, e, pair_i[3 * k + 1]);
        if (ccd_gjk(M, g1, g2, pair_f[2 * k] + pair_f[2 * k + 1], p.tol, p.iterations)) {
            uint slot = atomic_fetch_add_explicit(counts + p.n_env + 2, 1u, memory_order_relaxed);
            temp[3 * slot] = e; temp[3 * slot + 1] = k; temp[3 * slot + 2] = pair_rank(porder, k, lane);
            if (slot == 0) {
                // Leave both indirect grid widths zero for empty EPA lists.
                atomic_store_explicit(porder + p.n_pair + 1, 1u, memory_order_relaxed);
                atomic_store_explicit(porder + p.n_pair + 4, p.grid / threads, memory_order_relaxed);
            }
        }
    }
}
