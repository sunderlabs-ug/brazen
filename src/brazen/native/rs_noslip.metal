// Noslip post-pass of the float32 step (golden: brazen/noslip.py, ported from MuJoCo 4.0.1
// engine_solver.c solNoSlip and inertiaScale; Copyright 2021 DeepMind
// Technologies Limited, Apache License 2.0, http://www.apache.org/licenses/LICENSE-2.0;
// modified: float32, Metal). Instead of the dense AR = J M^-1 J' + R of C, the residual of
// row i is J_i (a0 + u) - aref_i with u = M^-1 J' f kept up to date through an explicit M^-1,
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
// into SC_XA. Lanes over rows form each row's dof mask from J' (still intact: noslip's
// columns overwrite it later); reach_i (bits of the dofs sharing a row with dof i, as bits in
// TW_TMP) gathers them by SIMD ORs and is closed under connection by repeated squaring.
inline dmask ld_mask(const TG float *p, int i) {
#if WIDE
    return dmask(as_type<uint>(p[2 * i])) | (dmask(as_type<uint>(p[2 * i + 1])) << 32);
#else
    return as_type<uint>(p[i]);
#endif
}
inline void st_mask(TG float *p, int i, dmask m) {
#if WIDE
    p[2 * i] = as_type<float>(uint(m)); p[2 * i + 1] = as_type<float>(uint(m >> 32));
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
    const device float *JT = J + NV * MAXROWS;
    TG float *reach = w + TW_TMP;   // WIDE: two floats per dof, into TW_U (free until noslip's columns)
    for (int i = lane; i < NV; i += LANES) st_mask(reach, i, DBIT(i));
    SYNC();
    for (int r0 = 0; r0 < nr; r0 += LANES) {
        int r = r0 + int(lane);
        dmask m = 0;
        if (r < nr) UNROLL_FULL for (int i = 0; i < NV; ++i) if (JT[i * MAXROWS + r] != 0.0f) m |= DBIT(i);
        if (r < nr) sc[SC_XA + r] = m ? float(ctz(m)) : -1.0f;   // the row's lowest dof
        for (int i = 0; i < NV; ++i) {
            dmask v = dor(((m >> i) & 1) ? m : dmask(0));
            if (i % LANES == int(lane)) st_mask(reach, i, ld_mask(reach, i) | v);
        }
    }
    SYNC();
    UNROLL_FULL for (int pass = 0; pass < (WIDE ? 7 : 6); ++pass) {   // 2^passes > NV dofs: paths of any length
        dmask next[(NV + LANES - 1) / LANES];
        for (int i = lane, k = 0; i < NV; i += LANES, ++k) {
            dmask m = ld_mask(reach, i), n = m;
            UNROLL_FULL for (int j = 0; j < NV; ++j) if ((m >> j) & 1) n |= ld_mask(reach, j);
            next[k] = n;
        }
        SYNC();
        for (int i = lane, k = 0; i < NV; i += LANES, ++k) st_mask(reach, i, next[k]);
        SYNC();
    }
    for (int r = lane; r < nr; r += LANES) {
        int lo = int(sc[SC_XA + r]);
        sc[SC_XA + r] = lo >= 0 ? float(ctz(ld_mask(reach, lo))) : -1.0f;
    }
    SYNC();
}

// columns M^-1 J_r' of every row into B (J + NV MAXROWS, J's layout); lane i forms entry i
// and later only reads its own entries, so no barrier is needed
inline void row_columns(device float *J, const TG float *w, int nr, uint lane) {
    device float *B = J + NV * MAXROWS;
    for (int i = lane; i < NV; i += LANES)
        for (int r = 0; r < nr; ++r) {
            float s = 0.0f;
            UNROLL_FULL for (int j = 0; j < NV; ++j) s += w[TW_L + i * NV + j] * J[r * NV + j];
            B[r * NV + i] = s;
        }
}

// One Gauss-Seidel block of N rows from r0: dry friction (c < 0, N = 1) or contact c's friction.
// Lanes own dofs (u = M^-1 J' f in TW_U, entry i on its lane); block matrix and residuals are
// SIMD sums, and every lane solves the block redundantly (same values, no shared memory), so
// the block needs no barrier. Returns the cost change.
template <int N> inline float noslip_block(device float *sc, const device float *J, TG float *w, int r0, int c, uint lane) {
    const device float *B = J + NV * MAXROWS;
    float Ac[N * N], res[N], old[N], v[N], dl[N], change = 0.0f;
    UNROLL_FULL for (int b = 0; b < N; ++b) {
        float rp = 0.0f;
        for (int i = lane; i < NV; i += LANES) rp += J[(r0 + b) * NV + i] * (w[TW_A0 + i] + w[TW_U + i]);
        res[b] = lsum(rp) - sc[SC_AREF + r0 + b];
        old[b] = sc[SC_FORCE + r0 + b];
        UNROLL_FULL for (int a = 0; a < N; ++a) {   // entry (b, a): J_b . M^-1 J_a'
            float p = 0.0f;
            for (int i = lane; i < NV; i += LANES) p += J[(r0 + b) * NV + i] * B[(r0 + a) * NV + i];
            Ac[b * N + a] = lsum(p);
        }
    }
    if (c < 0) {
        float arinv = 1.0f / max(1e-15f, Ac[0]), fl = sc[SC_FL + r0];
        v[0] = clamp(old[0] - res[0] * arinv, -fl, fl);
        dl[0] = v[0] - old[0];
        change = 0.5f * dl[0] * dl[0] / arinv + dl[0] * res[0];
    } else {
        const device float *cd = sc + SC_CON + 8 * c;
        float mu[N], bc[N], fnorm = sc[SC_FORCE + r0 - 1];
        UNROLL_FULL for (int a = 0; a < N; ++a) { mu[a] = cd[3 + a]; Ac[a * N + a] = max(1e-10f, Ac[a * N + a]); }
        UNROLL_FULL for (int a = 0; a < N; ++a) { bc[a] = res[a]; UNROLL_FULL for (int b = 0; b < N; ++b) bc[a] -= Ac[a * N + b] * old[b]; }
        if (fnorm < 1e-15f) UNROLL_FULL for (int a = 0; a < N; ++a) v[a] = 0.0f;
        else if (qcqp<N>(Ac, bc, mu, fnorm, v)) {
            float t = 0.0f;
            UNROLL_FULL for (int a = 0; a < N; ++a) t += v[a] * v[a] / (mu[a] * mu[a]);
            t = sqrt(fnorm * fnorm / max(1e-15f, t));
            UNROLL_FULL for (int a = 0; a < N; ++a) v[a] *= t;
        }
        UNROLL_FULL for (int a = 0; a < N; ++a) dl[a] = v[a] - old[a];
        UNROLL_FULL for (int a = 0; a < N; ++a) { change += dl[a] * res[a]; UNROLL_FULL for (int b = 0; b < N; ++b) change += 0.5f * dl[a] * Ac[a * N + b] * dl[b]; }
        if (change > 1e-10f) { change = 0.0f; UNROLL_FULL for (int a = 0; a < N; ++a) { v[a] = old[a]; dl[a] = 0.0f; } }   // C restores
    }
    UNROLL_FULL for (int a = 0; a < N; ++a) sc[SC_FORCE + r0 + a] = v[a];   // every lane stores the same value
    for (int i = lane; i < NV; i += LANES) {
        float s = w[TW_U + i];
        UNROLL_FULL for (int a = 0; a < N; ++a) s += dl[a] * B[(r0 + a) * NV + i];
        w[TW_U + i] = s;
    }
    return change;
}

// Island isl's Gauss-Seidel blocks in MuJoCo's order (dry-friction rows, then contacts'
// friction blocks) as first row, rows and contact (-1: dry friction) at SC_HC (three arrays of
// MAXROWS, free after Newton), compacted in order with lane ballots; returns the count.
static_assert(!NOSLIP_IT || HC_STRIDE * MAXCON >= 3 * MAXROWS, "noslip block lists live in SC_HC");
inline int island_blocks(device float *sc, int isl, int nr, int nc, uint lane) {
    device float *R0 = sc + SC_HC, *RN = R0 + MAXROWS, *RC = RN + MAXROWS;
    int n = 0;
    for (int q0 = 0; q0 < nr; q0 += LANES) {
        int q = q0 + int(lane);
        bool take = q < nr && sc[SC_XA + q] == float(isl) && int(sc[SC_KIND + q]) == R_FRICTION;
        uint m = lballot(take);
        if (take) { int k = n + int(popcount(m & ((1u << lane) - 1u))); R0[k] = float(q); RN[k] = 1.0f; RC[k] = -1.0f; }
        n += int(popcount(m));
    }
    for (int c0 = 0; c0 < nc; c0 += LANES) {
        int c = c0 + int(lane), s0 = 0, dim = 0;
        if (c < nc) { s0 = int(sc[SC_CON + 8 * c]); dim = int(sc[SC_CON + 8 * c + 1]); }
        bool take = c < nc && dim > 1 && sc[SC_XA + s0] == float(isl);
        uint m = lballot(take);
        if (take) { int k = n + int(popcount(m & ((1u << lane) - 1u))); R0[k] = float(s0 + 1); RN[k] = float(dim - 1); RC[k] = float(c); }
        n += int(popcount(m));
    }
    SYNC();
    return n;
}

// Gauss-Seidel sweeps per island over dry-friction rows and elliptic contacts' friction rows;
// SC_FORCE updated in place. Returns the most sweeps an island with blocks ran. Needs TW_L =
// chol(M). Block descriptors come from the lanes (lane k holds block b0 + k).
// MuJoCo 4's inertiaScale: 1 / trace of M over the dofs of every tree an island row touches
// (all dofs when islands are disabled)
inline float island_scale(const device float *sc, const device float *J, TG float *w, int isl, int nr, uint lane) {
    float tr = 0.0f;
#if ISLANDS
    dmask used = 0;   // dofs an island row touches
    for (int i = lane; i < NV; i += LANES) {
        bool hit = false;
        for (int r = 0; r < nr && !hit; ++r) hit = sc[SC_XA + r] == float(isl) && J[r * NV + i] != 0.0f;
        if (hit) used |= DBIT(i);
    }
    used = dor(used);
    for (int i = lane; i < NV; i += LANES) {
        bool in = false;
        for (int j = 0; j < NV; ++j) in = in || (((used >> j) & 1u) && D_TREE[j] == D_TREE[i]);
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
    row_columns(J, w, nr, lane);
    jtmul(J, sc + SC_FORCE, w + TW_TMP, nr, lane);
    for (int i = lane; i < NV; i += LANES) {
        float s = 0.0f;
        UNROLL_FULL for (int j = 0; j < NV; ++j) s += w[TW_L + i * NV + j] * w[TW_TMP + j];
        w[TW_U + i] = s;
    }
    dmask islands = 0;
    for (int r = lane; r < nr; r += LANES) if (sc[SC_XA + r] >= 0.0f) islands |= DBIT(int(sc[SC_XA + r]));
    islands = dor(islands);
    const device float *R0 = sc + SC_HC, *RN = R0 + MAXROWS, *RC = RN + MAXROWS;
    int most = 0;
    while (islands) {
        int isl = int(ctz(islands));
        islands &= islands - 1;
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
                float r0m = R0[mine], rnm = RN[mine], rcm = RC[mine];
                for (int k = 0; k < min(LANES, nb - b0); ++k) {
                    int r0 = int(lrow(r0m, R0 + b0, k)), n = int(lrow(rnm, RN + b0, k)), c = int(lrow(rcm, RC + b0, k));
                    if (c < 0) improvement -= noslip_block<1>(sc, J, w, r0, -1, lane);
                    else if (HAS_DIM3 && n == 2) improvement -= noslip_block<2>(sc, J, w, r0, c, lane);
                    else if (HAS_DIM4 && n == 3) improvement -= noslip_block<3>(sc, J, w, r0, c, lane);
                    else if (HAS_DIM6 && n == 5) improvement -= noslip_block<5>(sc, J, w, r0, c, lane);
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
