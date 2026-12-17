// Cholesky factorization and solves of the float32 step's NV x NV systems in scratch.

#if LANES > 1 && !WIDE
// Store each column of the lower triangle contiguously. Noslip's inverse
// mass pass requires the original row-major factor.
inline int factor_index(int row, int col) {
    return NOSLIP_IT ? row * NV + col : col * NV - col * (col + 1) / 2 + row;
}

// Each lane owns one matrix row. The next pivot is always at slot zero:
// slide the trailing row by one after each update to keep indexing static.
// Solve L y = b as columns arrive. Newton uses reciprocal multiplication and
// a parallel dot product, while the mass solve preserves sequential division.
template <bool NEWTON>
inline bool factor_solve(thread float *a, TG float *L, TG float *out, float b, int lane) {
    constexpr bool local_mass = RS_LOCAL && !NEWTON;
    float rinv = 0.0f, diag = 1.0f;
#pragma clang loop unroll(disable)
    for (int j = 0; j < NV; ++j) {
        float d = simd_shuffle(a[0], ushort(j));
        if (!(d > 0.0f)) return false;
        float s = sqrt(d), inv = 1.0f / s;
        float x = lane == j ? s : a[0] * inv;
        if ((NEWTON || local_mass) && lane < j) x = 0.0f;
        if (!NEWTON && !local_mass && lane >= j && lane < NV) L[factor_index(lane, j)] = x;
        if (lane == j) { rinv = inv; diag = s; }
        float y = simd_shuffle(b, ushort(j));
        y = NEWTON ? y * inv : y / s;
        b = lane == j ? y : (lane > j ? b - x * y : b);
        // Lane k now supplies column j+k. Newton keeps completed columns at
        // the back of the register array for the reverse dot products.
        float rot = simd_shuffle_down(x, ushort(j));
        // Zero the multiplier once in its owning lane, masking every completed
        // column without a conditional on every element of the trailing row.
        if ((NEWTON || local_mass) && lane + j >= NV) rot = 0.0f;
        // The retiring pivot lane can keep L[j+k,j] from the same shuffle.
        // Its later shifts are circular (x = 0), so slot i ends with L[i,j].
        float first = a[0];
        UNROLL_FULL for (int k = 1; k < NV; ++k) {
            float v = simd_shuffle(rot, ushort(k));
            a[k - 1] = local_mass && lane == j ? v : a[k] - x * v;
        }
        if (NEWTON || local_mass) a[NV - 1] = NEWTON ? x : first;
    }
    if (!NEWTON && !local_mass) SYNC();
#if RS_LOCAL
    // Constant indices keep both register factors addressable without spills.
#pragma clang loop unroll(full)
#else
#pragma clang loop unroll_count(4)
#endif
    for (int j = NV - 1; j >= 0; --j) {
        if (NEWTON) {
            float s = simd_sum(lane > j && lane < NV ? a[j] * b : 0.0f);
            if (lane == j) b = (b - s) * rinv;
        } else {
            // One shuffle broadcasts the quotient instead of both operands.
            float y = simd_shuffle(b / diag, ushort(j));
            if (lane == j) b = y;
            else if (lane < j) b -= (local_mass ? a[j] : L[factor_index(j, lane)]) * y;
        }
    }
    if (lane < NV) out[lane] = b;
    SYNC();
    return true;
}
#endif

// In place: the SPD matrix in L (row-major NV x NV, lower triangle read) becomes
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

#if WIDE
// M and M - dt qDeriv couple only ancestors and descendants. Eliminating
// descendants first introduces no fill. Each lane updates a separate ancestor
// row and its RHS. The unused upper triangle holds the L factor of L' D L.
// A contact can couple different branches, so Newton still uses dense Cholesky.
inline bool tree_solve(TG float *A, TG float *x, uint lane) {
    for (int i = NV - 1; i >= 0; --i) {
        float d = A[i * NV + i];
        if (!(d > 0.0f)) return false;
        for (int j = lane; j < i; j += LANES) {
            if (!D_RELATED[i * NV + j]) continue;
            float l = A[i * NV + j] / d;
            A[j * NV + i] = l;
            for (int k = j; k >= 0; k = D_PARENT[k]) A[j * NV + k] -= l * A[i * NV + k];
            x[j] -= l * x[i];
        }
        SYNC();
    }
    for (int i = 0; i < NV; ++i) {
        if (lane == 0) {
            float y = x[i] / A[i * NV + i];
            for (int k = D_PARENT[i]; k >= 0; k = D_PARENT[k]) y -= A[k * NV + i] * x[k];
            x[i] = y;
        }
    }
    SYNC();
    return true;
}
#endif

// Solve in place for one right-hand side. The mass matrix is symmetric,
// whereas the velocity derivative needs precisely the lower triangle.
template <bool MASS>
inline bool solve_spd(TG float *w, TG float *rhs, uint lane) {
    TG float *L = w + TW_L;
#if LANES > 1 && !WIDE && NV >= 8
    float row[NV];
    UNROLL_FULL for (int j = 0; j < NV; ++j) {
        row[j] = lane < NV ? (MASS ? w[TW_M + j * NV + lane] : L[lane * NV + j]) : 0.0f;
    }
    float b = lane < NV ? rhs[lane] : 0.0f;
    if (!MASS) SYNC();   // the input and the factor share TW_L
    return factor_solve<false>(row, L, rhs, b, lane);
#else
    if (MASS) {
        for (int i = lane; i < NV * NV; i += LANES) L[i] = w[TW_M + i];
        SYNC();
    }
#if WIDE
    return tree_solve(L, rhs, lane);
#else
    if (!chol_factor(L, w + TW_SCALAR, lane)) return false;
    chol_solve(L, rhs, lane);
    return true;
#endif
#endif
}
