// Cholesky factorization and solves of the float32 step's NV x NV systems on threadgroup
// memory, lanes sharing the column updates. (A register variant, a column per lane with
// shuffles, measured slower: its live registers cost the whole kernel occupancy.)

// In place: the SPD matrix in L (row-major NV x NV, threadgroup, lower triangle read) becomes
// its lower Cholesky factor; lanes share the column updates. Returns false (on every lane)
// when it is not positive definite.
inline bool chol_factor(TG float *L, TG float *flag, uint lane) {
    for (int j = 0; j < NV; ++j) {
        if (lane == 0) {
            float t = L[j * NV + j];
            flag[0] = t > 0.0f ? 1.0f : 0.0f;
            L[j * NV + j] = t > 0.0f ? sqrt(t) : 1.0f;
        }
        SYNC();
        if (flag[0] == 0.0f) return false;
        float inv = 1.0f / L[j * NV + j];
        for (int i = j + 1 + lane; i < NV; i += LANES) L[i * NV + j] *= inv;
        SYNC();
        for (int e = lane; e < (NV - j - 1) * (NV - j - 1); e += LANES) {
            int i = j + 1 + e / (NV - j - 1), k = j + 1 + e % (NV - j - 1);
            if (k <= i) L[i * NV + k] -= L[i * NV + j] * L[k * NV + j];
        }
        SYNC();
    }
    return true;
}

// x <- (L L')^-1 x, column-oriented substitutions with lanes on the updates.
inline void chol_solve(const TG float *L, TG float *x, uint lane) {
    for (int i = 0; i < NV; ++i) {
        if (lane == 0) x[i] /= L[i * NV + i];
        SYNC();
        for (int k = i + 1 + lane; k < NV; k += LANES) x[k] -= L[k * NV + i] * x[i];
        SYNC();
    }
    for (int i = NV - 1; i >= 0; --i) {
        if (lane == 0) x[i] /= L[i * NV + i];
        SYNC();
        for (int k = lane; k < i; k += LANES) x[k] -= L[i * NV + k] * x[i];
        SYNC();
    }
}

#ifdef __METAL_VERSION__
// Register variants for NV <= LANES: lane i holds row i of the SPD matrix in a[0..i] (entries
// past i are scratch). In place a becomes row i of the lower Cholesky factor, by shuffles: no
// threadgroup traffic and no barriers. rinv is 1 / L_ii on lane i. Returns false (on every lane)
// when the matrix is not positive definite.
inline bool chol_factor_regs(thread float *a, thread float &rinv, uint lane) {
    UNROLL_FULL for (int j = 0; j < NV; ++j) {
        float d = simd_shuffle(a[j], ushort(j));
        if (!(d > 0.0f)) return false;
        float s = sqrt(d), r = 1.0f / s;
        if (int(lane) == j) { a[j] = s; rinv = r; } else a[j] *= r;
        UNROLL_FULL for (int k = j + 1; k < NV; ++k) a[k] -= a[j] * simd_shuffle(a[j], ushort(k));
    }
    return true;
}

// x <- (L L')^-1 x with x_i and row i of L (chol_factor_regs) on lane i: forward substitution
// by shuffles, backward by SIMD sums over the rows below.
inline float chol_solve_regs(const thread float *a, float rinv, float x, uint lane) {
    UNROLL_FULL for (int j = 0; j < NV; ++j) {
        float y = simd_shuffle(x * rinv, ushort(j));
        x = int(lane) == j ? y : (int(lane) > j ? x - a[j] * y : x);
    }
    UNROLL_FULL for (int jj = 0; jj < NV; ++jj) {
        int j = NV - 1 - jj;
        float s = simd_sum(int(lane) > j && int(lane) < NV ? a[j] * x : 0.0f);
        if (int(lane) == j) x = (x - s) * rinv;
    }
    return x;
}
#endif
