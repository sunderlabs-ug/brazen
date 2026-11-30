// The scene pass's mjc_Convex for list 2 (CCD pairs GJK found overlapping): one CCD pass per pair
// with its contact budget, multi-contact included (rc_ccd.metal), on the geoms with a large box
// clipped to the other geom's neighbourhood (rc_narrow.metal, convex_clipped). With MuJoCo 4's
// default flags no supported pair takes perturbation passes.
kernel void rc_narrow(SCENE_ARGS) {
    Meshes M = scene_meshes(SCENE_MESH_ARGS);
    uint n = min(atomic_load_explicit(counts + p.n_env + 2, memory_order_relaxed), p.capacity);
    uint base = 2 * p.capacity;
    for (uint w = t; w < n; w += p.grid) {   // a fixed grid strides over the work list
        uint e = work[2 * (base + w)], k = work[2 * (base + w) + 1];
        Geom g1 = scene_geom(geom_i, geom_f, frames, p.n_env, e, pair_i[3 * k]);
        Geom g2 = scene_geom(geom_i, geom_f, frames, p.n_env, e, pair_i[3 * k + 1]);
        PairContacts C;
        C.n = 0; C.tangent = float3(0.0f);
        convex_clipped(M, g1, g2, pair_f[2 * k] + pair_f[2 * k + 1], p.tol, p.iterations, C);
        if (C.n == EPA_OVERFLOW) { atomic_fetch_add_explicit(counts + p.n_env + 3, 1u, memory_order_relaxed); continue; }
        if (C.n > 0) write_contacts(C, counts, contacts, p.max_con, e, k);
    }
}
