// Test entry point: one thread per geom pair, narrowphase only (brazen/collision/metal.py).
struct PairParamsK { uint n; float margin; float gap; float tol; int iterations; };

kernel void rc_pairs(const device float *vert [[buffer(0)]], const device int *vertadr [[buffer(1)]],
                     const device int *vertnum [[buffer(2)]], const device int *graphadr [[buffer(3)]],
                     const device int *graph [[buffer(4)]], const device int *polyadr [[buffer(5)]],
                     const device float *polynormal [[buffer(6)]], const device int *polyvertadr [[buffer(7)]],
                     const device int *polyvertnum [[buffer(8)]], const device int *polyvert [[buffer(9)]],
                     const device int *polymapadr [[buffer(10)]], const device int *polymapnum [[buffer(11)]],
                     const device int *polymap [[buffer(12)]], const device int *gi [[buffer(13)]],
                     const device float *gf [[buffer(14)]], device int *out_n [[buffer(15)]],
                     device float *out_dist [[buffer(16)]], device float *out_pos [[buffer(17)]],
                     device float *out_frame [[buffer(18)]], constant PairParamsK &p [[buffer(30)]],
                     uint t [[thread_position_in_grid]]) {
    if (t >= p.n) return;
    Meshes M = {vert, vertadr, vertnum, graphadr, graph, polyadr, polynormal, polyvertadr, polyvertnum, polyvert,
                polymapadr, polymapnum, polymap};
    Geom g[2];
    for (int k = 0; k < 2; ++k) {
        const device int *ti = gi + 4 * t + 2 * k;
        const device float *f = gf + 32 * t + 16 * k;
        g[k].type = ti[0]; g[k].mesh = ti[1];
        g[k].pos = float3(f[0], f[1], f[2]);
        g[k].rot.r0 = float3(f[3], f[4], f[5]); g[k].rot.r1 = float3(f[6], f[7], f[8]); g[k].rot.r2 = float3(f[9], f[10], f[11]);
        g[k].size = float3(f[12], f[13], f[14]); g[k].rbound = f[15];
        ccd_reset(g[k], 0.0f);
    }
    PairContacts C = narrowphase(M, g[0], g[1], p.margin, p.gap, p.tol, p.iterations);
    out_n[t] = C.n;
    for (int i = 0; i < NP_MAX; ++i) {
        out_dist[NP_MAX * t + i] = i < C.n ? C.dist[i] : 0.0f;
        for (int c = 0; c < 3; ++c) out_pos[3 * (NP_MAX * t + i) + c] = i < C.n ? comp(C.pos[i], c) : 0.0f;
        Rot F = make_frame_t(i < C.n ? C.normal[i] : float3(1.0f, 0.0f, 0.0f), C.tangent);
        float3 rows[3] = {F.r0, F.r1, F.r2};
        for (int k = 0; k < 3; ++k) for (int c = 0; c < 3; ++c) out_frame[9 * (NP_MAX * t + i) + 3 * k + c] = comp(rows[k], c);
    }
}
