// Noslip post-pass of the float32 step (golden: brazen/noslip.py, ported from MuJoCo 4.0.1
// engine_solver.c solNoSlip and inertiaScale; Copyright 2021 DeepMind
// Technologies Limited, Apache License 2.0, http://www.apache.org/licenses/LICENSE-2.0;
// modified: float32, Metal). Instead of the dense AR = J M^-1 J' + R of C, the residual of
// row i is J_i (a0 + u) - aref_i with u = M^-1 J' f updated by the friction columns,
// and the diagonal blocks are J_b M^-1 J_a' (the same quantities; R cancels in the no-slip
// residual). The Gauss-Seidel order is C's; lanes own dofs and share each row's dot products.

// TW_L: chol(M) -> M^-1 in place (lanes solve columns into registers; written after all are solved)
#define INV_BATCHES ((NV + LANES - 1) / LANES)
inline void inverse_mass(TG float *w, uint lane) {
    TG float *L = w + TW_L;
    float x[INV_BATCHES][NV];
    for (int b = 0; b < INV_BATCHES; ++b) {
        int j = b * LANES + int(lane);
        if (j >= NV) continue;
        UNROLL_FULL for (int i = 0; i < NV; ++i) x[b][i] = i == j ? 1.0f : 0.0f;
        UNROLL_FULL for (int i = 0; i < NV; ++i) { float s = x[b][i]; UNROLL_FULL for (int k = 0; k < i; ++k) s -= L[i * NV + k] * x[b][k]; x[b][i] = s / L[i * NV + i]; }
        UNROLL_FULL for (int i = NV - 1; i >= 0; --i) { float s = x[b][i]; UNROLL_FULL for (int k = i + 1; k < NV; ++k) s -= L[k * NV + i] * x[b][k]; x[b][i] = s / L[i * NV + i]; }
    }
    SYNC();
    for (int b = 0; b < INV_BATCHES; ++b) {
        int j = b * LANES + int(lane);
        if (j < NV) UNROLL_FULL for (int i = 0; i < NV; ++i) L[i * NV + j] = x[b][i];
    }
    SYNC();
}

// island label of each row (smallest dof of its connected component, -1 for an empty row)
// into SC_XA. Lanes form masks directly from row-major J; reach_i (bits of the dofs sharing a row with dof i, as bits in
// TW_TMP) gathers them by SIMD ORs and is closed under connection by repeated squaring.
#if WIDE
inline ulong ld64(const TG float *p) { return ulong(as_type<uint>(p[0])) | (ulong(as_type<uint>(p[1])) << 32); }
inline void st64(TG float *p, ulong m) { p[0] = as_type<float>(uint(m)); p[1] = as_type<float>(uint(m >> 32)); }
#endif
inline dmask ld_mask(const TG float *p, int i) {
#if NV > 64
    return {ld64(p + 4 * i), ld64(p + 4 * i + 2)};
#elif WIDE
    return ld64(p + 2 * i);
#else
    return as_type<uint>(p[i]);
#endif
}
inline void st_mask(TG float *p, int i, dmask m) {
#if NV > 64
    st64(p + 4 * i, m.lo); st64(p + 4 * i + 2, m.hi);
#elif WIDE
    st64(p + 2 * i, m);
#else
    p[i] = as_type<float>(m);
#endif
}

inline void row_islands(device float *sc, const device float *J, TG float *w, int nr, uint lane) {
    if (!ISLANDS) {
        for (int r = lane; r < nr; r += LANES) sc[SC_XA + r] = 0.0f;
        SYNC();
        return;
    }
    TG float *reach = w + TW_TMP;   // Up to 4 floats per dof in TMP, U and COL (unused until after labeling)
    for (int i = lane; i < NV; i += LANES) st_mask(reach, i, DBIT(i));
    SYNC();
    for (int r0 = 0; r0 < nr; r0 += LANES) {
        int r = r0 + int(lane);
        dmask m = {};
        if (r < nr) UNROLL_FULL for (int i = 0; i < NV; ++i) if (J[r * NV + i] != 0.0f) m = merge_mask(m, DBIT(i));
        if (r < nr) sc[SC_XA + r] = any_dof(m) ? float(first_dof(m)) : -1.0f;   // the row's lowest dof
        for (int i = 0; i < NV; ++i) {
            dmask v = dor(has_dof(m, i) ? m : dmask{});
            if (i % LANES == int(lane)) st_mask(reach, i, merge_mask(ld_mask(reach, i), v));
        }
    }
    SYNC();
    UNROLL_FULL for (int pass = 0; pass < (WIDE ? 7 : 6); ++pass) {   // 2^passes >= NV dofs: paths of any length
        dmask next[(NV + LANES - 1) / LANES];
        for (int i = lane, k = 0; i < NV; i += LANES, ++k) {
            dmask m = ld_mask(reach, i), n = m;
            UNROLL_FULL for (int j = 0; j < NV; ++j) if (has_dof(m, j)) n = merge_mask(n, ld_mask(reach, j));
            next[k] = n;
        }
        SYNC();
        for (int i = lane, k = 0; i < NV; i += LANES, ++k) st_mask(reach, i, next[k]);
        SYNC();
    }
    for (int r = lane; r < nr; r += LANES) {
        int lo = int(sc[SC_XA + r]);
        sc[SC_XA + r] = lo >= 0 ? float(first_dof(ld_mask(reach, lo))) : -1.0f;
    }
    SYNC();
}

// The mass and J are fixed across sweeps. Cache the block matrix in Newton's
// retired cone workspace (or JA for a scalar). Only lane zero solves the QCQP.
template <int N> inline float noslip_block(device float *sc, const device float *J, TG float *w,
        int r0, int c, bool first, float a0, thread float &u, uint lane) {
#if PYRAMIDAL   // c is the pair's first row: 2 x 2 floats, two per contact row
    device float *cache = sc + (c < 0 ? SC_JA + r0 : SC_HC + 2 * (r0 - int(sc[SC_CON])));
#else
    device float *cache = c < 0 ? sc + SC_JA + r0 : sc + SC_HC + 36 * c;
#endif
    // A lane only needs its own entries of B = M^-1 J_block'. Keep these
    // local to the active block instead of reserving MAXROWS x NV per env.
    float B[N][INV_BATCHES];
    for (int i = lane, k = 0; i < NV; i += LANES, ++k) {
        UNROLL_FULL for (int a = 0; a < N; ++a) {
            float x = 0.0f;
            UNROLL_FULL for (int j = 0; j < NV; ++j) x += w[TW_L + i * NV + j] * J[(r0 + a) * NV + j];
            B[a][k] = x;
        }
    }
    float res[N], dl[N] = {}, change = 0.0f;
    UNROLL_FULL for (int b = 0; b < N; ++b) {
        float rp = 0.0f;
#if LANES > 1 && !WIDE
        if (lane < NV) rp = J[(r0 + b) * NV + lane] * (a0 + u);
#else
        for (int i = lane; i < NV; i += LANES) rp += J[(r0 + b) * NV + i] * (w[TW_A0 + i] + w[TW_U + i]);
#endif
        res[b] = lsum(rp) - sc[SC_AREF + r0 + b];
        if (first) UNROLL_FULL for (int a = 0; a < N; ++a) {
            float p = 0.0f;
            for (int i = lane, k = 0; i < NV; i += LANES, ++k) p += J[(r0 + b) * NV + i] * B[a][k];
            float value = lsum(p);
            if (lane == 0) cache[b * N + a] = value;
        }
    }
    if (lane == 0) {
        float Ac[N * N], old[N], v[N];
        UNROLL_FULL for (int a = 0; a < N * N; ++a) Ac[a] = cache[a];
        UNROLL_FULL for (int a = 0; a < N; ++a) old[a] = sc[SC_FORCE + r0 + a];
        if (c < 0) {
            float arinv = 1.0f / max(1e-15f, Ac[0]), fl = sc[SC_FL + r0];
            v[0] = clamp(old[0] - res[0] * arinv, -fl, fl);
            dl[0] = v[0] - old[0];
            change = 0.5f * dl[0] * dl[0] / arinv + dl[0] * res[0];
        } else {
            float bc[N];
#if PYRAMIDAL
            UNROLL_FULL for (int a = 0; a < N; ++a) { bc[a] = res[a]; UNROLL_FULL for (int b = 0; b < N; ++b) bc[a] -= Ac[a * N + b] * old[b]; }
            edge_pair(Ac, bc, old, v);
#else
            const device float *cd = sc + SC_CON + 8 * c;
            float mu[N], fnorm = sc[SC_FORCE + r0 - 1];
            UNROLL_FULL for (int a = 0; a < N; ++a) { mu[a] = cd[3 + a]; Ac[a * N + a] = max(1e-10f, Ac[a * N + a]); }
            UNROLL_FULL for (int a = 0; a < N; ++a) { bc[a] = res[a]; UNROLL_FULL for (int b = 0; b < N; ++b) bc[a] -= Ac[a * N + b] * old[b]; }
            if (fnorm < 1e-15f) UNROLL_FULL for (int a = 0; a < N; ++a) v[a] = 0.0f;
            else if (qcqp<N>(Ac, bc, mu, fnorm, v)) {
                float t = 0.0f;
                UNROLL_FULL for (int a = 0; a < N; ++a) t += v[a] * v[a] / (mu[a] * mu[a]);
                t = sqrt(fnorm * fnorm / max(1e-15f, t));
                UNROLL_FULL for (int a = 0; a < N; ++a) v[a] *= t;
            }
#endif
            UNROLL_FULL for (int a = 0; a < N; ++a) dl[a] = v[a] - old[a];
            UNROLL_FULL for (int a = 0; a < N; ++a) { change += dl[a] * res[a]; UNROLL_FULL for (int b = 0; b < N; ++b) change += 0.5f * dl[a] * Ac[a * N + b] * dl[b]; }
            if (change > 1e-10f) { change = 0.0f; UNROLL_FULL for (int a = 0; a < N; ++a) { v[a] = old[a]; dl[a] = 0.0f; } }   // C restores
        }
        UNROLL_FULL for (int a = 0; a < N; ++a) sc[SC_FORCE + r0 + a] = v[a];
    }
    UNROLL_FULL for (int a = 0; a < N; ++a) dl[a] = lfirst(dl[a]);
#if LANES > 1 && !WIDE
    if (lane < NV) UNROLL_FULL for (int a = 0; a < N; ++a) u += dl[a] * B[a][0];
#else
    for (int i = lane, k = 0; i < NV; i += LANES, ++k) {
        float s = w[TW_U + i];
        UNROLL_FULL for (int a = 0; a < N; ++a) s += dl[a] * B[a][k];
        w[TW_U + i] = s;
    }
#endif
    return lfirst(change);
}

// JD stores dry row ids and negative contact ids (-1 - c; -1 - first row of an edge pair when
// pyramidal) in sweep order.
inline int island_blocks(device float *sc, int isl, int nr, int nc, uint lane) {
    device float *ids = sc + SC_JD;
    int n = 0;
    for (int q0 = 0; q0 < nr; q0 += LANES) {
        int q = q0 + int(lane);
        bool take = q < nr && sc[SC_XA + q] == float(isl) && int(sc[SC_KIND + q]) == R_FRICTION;
        uint m = lballot(take);
        if (take) { int k = n + int(popcount(m & ((1u << lane) - 1u))); ids[k] = float(q); }
        n += int(popcount(m));
    }
    for (int c0 = 0; c0 < nc; c0 += LANES) {
        int c = c0 + int(lane), s0 = 0, dim = 0;
        if (c < nc) { s0 = int(sc[SC_CON + 8 * c]); dim = int(sc[SC_CON + 8 * c + 1]); }
        bool take = c < nc && dim > 1 && sc[SC_XA + s0] == float(isl);
#if PYRAMIDAL
        int pairs = take ? dim - 1 : 0, k = n;
#ifdef __METAL_VERSION__
        k += simd_prefix_exclusive_sum(pairs);
        n += simd_sum(pairs);
#else
        n += pairs;
#endif
        for (int j = 0; j < pairs; ++j) ids[k + j] = float(-1 - (s0 + 2 * j));
#else
        uint m = lballot(take);
        if (take) { int k = n + int(popcount(m & ((1u << lane) - 1u))); ids[k] = float(-1 - c); }
        n += int(popcount(m));
#endif
    }
    SYNC();
    return n;
}

// Gauss-Seidel sweeps per island over dry-friction rows, then elliptic contacts' friction rows or pyramid edge pairs;
// SC_FORCE updated in place. Returns the most sweeps an island with blocks ran. Needs TW_L =
// chol(M). Block descriptors come from the lanes (lane k holds block b0 + k).
// MuJoCo 4's inertiaScale: 1 / trace of M over the dofs of every tree an island row touches
// (all dofs when islands are disabled)
inline float island_scale(const device float *sc, const device float *J, TG float *w, int isl, int nr, uint lane) {
    float tr = 0.0f;
#if ISLANDS
    dmask used = {};   // dofs an island row touches
    for (int i = lane; i < NV; i += LANES) {
        bool hit = false;
        for (int r = 0; r < nr && !hit; ++r) hit = sc[SC_XA + r] == float(isl) && J[r * NV + i] != 0.0f;
        if (hit) used = merge_mask(used, DBIT(i));
    }
    used = dor(used);
    for (int i = lane; i < NV; i += LANES) {
        bool in = false;
        for (int j = 0; j < NV; ++j) in = in || (has_dof(used, j) && D_TREE[j] == D_TREE[i]);
        if (in) tr += w[TW_M + i * NV + i];
    }
#else
    for (int i = lane; i < NV; i += LANES) tr += w[TW_M + i * NV + i];
#endif
    return 1.0f / max(1e-15f, lsum(tr));
}

inline int noslip(device float *sc, device float *J, TG float *w, int nr, int nc, uint lane) {
    row_islands(sc, J, w, nr, lane);
    inverse_mass(w, lane);
    // Newton leaves J' f in TW_GRAD.
    for (int i = lane; i < NV; i += LANES) {
        float s = 0.0f;
        UNROLL_FULL for (int j = 0; j < NV; ++j) s += w[TW_L + i * NV + j] * w[TW_GRAD + j];
        w[TW_U + i] = s;
    }
    float u = lane < NV ? w[TW_U + lane] : 0.0f;
    float a0 = lane < NV ? w[TW_A0 + lane] : 0.0f;
    dmask islands = {};
    for (int r = lane; r < nr; r += LANES) if (sc[SC_XA + r] >= 0.0f) islands = merge_mask(islands, DBIT(int(sc[SC_XA + r])));
    islands = dor(islands);
    const device float *ids = sc + SC_JD;
    int most = 0;
    while (any_dof(islands)) {
        int isl = first_dof(islands);
        islands = drop_first(islands);
        int nb = island_blocks(sc, isl, nr, nc, lane);
        if (nb == 0) continue;
        float scale = island_scale(sc, J, w, isl, nr, lane);
        float first = 0.0f;
        for (int r = lane; r < nr; r += LANES)
            if (sc[SC_XA + r] == float(isl)) first += 0.5f * sc[SC_FORCE + r] * sc[SC_FORCE + r] / sc[SC_D + r];
        first = lsum(first);
        int iter = 0;
        while (iter < NOSLIP_IT) {
            float improvement = iter == 0 ? first : 0.0f;
            for (int b0 = 0; b0 < nb; b0 += LANES) {
                int mine = min(b0 + int(lane), nb - 1);
                float id = ids[mine];
                for (int k = 0; k < min(LANES, nb - b0); ++k) {
                    int key = int(lrow(id, ids + b0, k)), c = -1 - key;
#if PYRAMIDAL
                    int r0 = c < 0 ? key : c;
#else
                    int r0 = c < 0 ? key : int(sc[SC_CON + 8 * c]) + 1;
                    int n = c < 0 ? 1 : int(sc[SC_CON + 8 * c + 1]) - 1;
#endif
                    if (c < 0) improvement -= noslip_block<1>(sc, J, w, r0, c, iter == 0, a0, u, lane);
#if PYRAMIDAL
                    else improvement -= noslip_block<2>(sc, J, w, r0, c, iter == 0, a0, u, lane);
#else
                    else if (HAS_DIM3 && n == 2) improvement -= noslip_block<2>(sc, J, w, r0, c, iter == 0, a0, u, lane);
                    else if (HAS_DIM4 && n == 3) improvement -= noslip_block<3>(sc, J, w, r0, c, iter == 0, a0, u, lane);
                    else if (HAS_DIM6 && n == 5) improvement -= noslip_block<5>(sc, J, w, r0, c, iter == 0, a0, u, lane);
#endif
                }
            }
            iter += 1;
            if (improvement * scale < NOSLIP_TOL) break;
        }
        most = max(most, iter);
    }
    SYNC();
    return most;
}
