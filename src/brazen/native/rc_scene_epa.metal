// The scene pass's mjc_Convex for list 2 (CCD pairs GJK found overlapping), in three kernels so
// that the four perturbation passes run as their own work items: an item's five CCDs no longer
// run one after another in one thread, the latency that bound this stage (measured: a quarter
// of the items took 85 % of the time).
//   rc_narrow  : the first pass (with C's large-box clipping and its full-box redo); pairs that
//                need perturbation passes get a record, the others write their contacts
//   rc_perturb : one perturbation pass per work item (record, pass)
//   rc_merge   : per record, the passes' contacts joined in C's order, then written
// Records live in temp (free once the broadphase hits are scattered): RC_REC words each.
// Difference from C: every pass starts from the first pass's support warm starts instead of the
// previous pass's; they only choose among equal support values (mesh hill climbing ties).
#define RC_REC 48   // e, pair, clipped, warm starts 4, first contact (dist, pos, normal), then 4 x (n, dist, pos, normal)

inline uint rec_capacity(constant SceneParams &p) { return (6 * p.capacity) / RC_REC; }

// the first pass's geoms of pair k in env e: C's clipped large box, or the full geoms
inline void first_pass_geoms(const device int *geom_i, const device float *geom_f, const device float *frames,
                             const device int *pair_i, constant SceneParams &p, uint e, uint k, bool clipped,
                             float reach, thread Geom &g1, thread Geom &g2) {
    g1 = scene_geom(geom_i, geom_f, frames, p.n_env, e, pair_i[3 * k]);
    g2 = scene_geom(geom_i, geom_f, frames, p.n_env, e, pair_i[3 * k + 1]);
    if (!clipped) return;
    Geom o1 = g1, o2 = g2;
    if (o1.type == G_BOX && o2.type != G_BOX) clip_box(g1, o2, reach); else clip_box(g2, o1, reach);
}

kernel void rc_narrow(SCENE_ARGS) {
    Meshes M = scene_meshes(SCENE_MESH_ARGS);
    uint n = min(atomic_load_explicit(counts + p.n_env + 2, memory_order_relaxed), p.capacity);
    uint base = 2 * p.capacity;
    for (uint w = t; w < n; w += p.grid) {   // a fixed grid strides over the work list
        uint e = work[2 * (base + w)], k = work[2 * (base + w) + 1];
        float reach = pair_f[2 * k] + pair_f[2 * k + 1];
        int t1 = geom_i[GI * pair_i[3 * k]], t2 = geom_i[GI * pair_i[3 * k + 1]];
        bool box = (t1 == G_BOX) != (t2 == G_BOX);   // convex_clipped: one large box
        float other_rb = geom_f[GF * pair_i[3 * k + (t1 == G_BOX ? 1 : 0)] + 3];
        PairContacts C;
        Geom g1, g2;
        bool more = false, clipped = false;
        for (int attempt = box ? 0 : 1; attempt < 2; ++attempt) {   // one call site of the CCD
            clipped = attempt == 0;
            first_pass_geoms(geom_i, geom_f, frames, pair_i, p, e, k, clipped, reach, g1, g2);
            C.n = 0; C.tangent = float3(0.0f);
            more = convex_first(M, g1, g2, reach, reach, p.tol, p.iterations, C);
            if (!clipped || C.n == EPA_OVERFLOW || C.n <= 0 || C.dist[0] > -other_rb) break;
        }
        if (C.n == EPA_OVERFLOW) { atomic_fetch_add_explicit(counts + p.n_env + 3, 1u, memory_order_relaxed); continue; }
        if (!more) {
            if (C.n > 0) write_contacts(C, counts, contacts, p.max_con, e, k);
            continue;
        }
        uint slot = atomic_fetch_add_explicit(counts + p.n_env + 5, 1u, memory_order_relaxed);
        if (slot >= rec_capacity(p)) continue;   // counted; the host raises
        device uint *r = temp + RC_REC * slot;
        r[0] = e; r[1] = k; r[2] = clipped ? 1u : 0u;
        r[3] = as_type<uint>(g1.vertindex); r[4] = as_type<uint>(g1.meshindex);
        r[5] = as_type<uint>(g2.vertindex); r[6] = as_type<uint>(g2.meshindex);
        r[7] = as_type<uint>(C.dist[0]);
        for (int i = 0; i < 3; ++i) { r[8 + i] = as_type<uint>(comp(C.pos[0], i)); r[11 + i] = as_type<uint>(comp(C.normal[0], i)); }
    }
}

inline float3 rec3(const device uint *r) { return float3(as_type<float>(r[0]), as_type<float>(r[1]), as_type<float>(r[2])); }

kernel void rc_perturb(SCENE_ARGS) {
    Meshes M = scene_meshes(SCENE_MESH_ARGS);
    uint n = min(atomic_load_explicit(counts + p.n_env + 5, memory_order_relaxed), rec_capacity(p));
    for (uint w = t; w < 4 * n; w += p.grid) {
        device uint *r = temp + RC_REC * (w / 4);
        int pass = int(w % 4);
        uint e = r[0], k = r[1];
        float reach = pair_f[2 * k] + pair_f[2 * k + 1];
        Geom g1, g2;
        first_pass_geoms(geom_i, geom_f, frames, pair_i, p, e, k, r[2] != 0u, reach, g1, g2);
        ccd_reset(g1, reach); ccd_reset(g2, reach);
        g1.vertindex = as_type<int>(r[3]); g1.meshindex = as_type<int>(r[4]);
        g2.vertindex = as_type<int>(r[5]); g2.meshindex = as_type<int>(r[6]);
        PairContacts T;
        convex_perturb(M, g1, g2, reach, p.tol, p.iterations, rec3(r + 11), rec3(r + 8), pass, T);
        device uint *o = r + 16 + 8 * pass;
        o[0] = as_type<uint>(T.n);
        if (T.n == 1) {
            o[1] = as_type<uint>(T.dist[0]);
            for (int i = 0; i < 3; ++i) { o[2 + i] = as_type<uint>(comp(T.pos[0], i)); o[5 + i] = as_type<uint>(comp(T.normal[0], i)); }
        }
    }
}

kernel void rc_merge(SCENE_ARGS) {
    uint n = min(atomic_load_explicit(counts + p.n_env + 5, memory_order_relaxed), rec_capacity(p));
    for (uint w = t; w < n; w += p.grid) {
        const device uint *r = temp + RC_REC * w;
        uint e = r[0], k = r[1];
        float reach = pair_f[2 * k] + pair_f[2 * k + 1];
        float tolerance = 1e-3f * min(geom_f[GF * pair_i[3 * k] + 3], geom_f[GF * pair_i[3 * k + 1] + 3]);
        PairContacts C;
        C.n = 1; C.tangent = float3(0.0f);
        C.dist[0] = as_type<float>(r[7]); C.pos[0] = rec3(r + 8); C.normal[0] = rec3(r + 11);
        bool overflow = false;
        for (int pass = 0; pass < 4; ++pass) {
            const device uint *o = r + 16 + 8 * pass;
            PairContacts T;
            T.n = as_type<int>(o[0]); T.tangent = float3(0.0f);
            if (T.n == EPA_OVERFLOW) { overflow = true; break; }
            if (T.n == 1) { T.dist[0] = as_type<float>(o[1]); T.pos[0] = rec3(o + 2); T.normal[0] = rec3(o + 5); }
            convex_merge(C, T, tolerance, reach);
        }
        if (overflow) { atomic_fetch_add_explicit(counts + p.n_env + 3, 1u, memory_order_relaxed); continue; }
        write_contacts(C, counts, contacts, p.max_con, e, k);
    }
}
