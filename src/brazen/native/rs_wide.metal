// Newton's Hessian and direction past 32 dofs on Metal. Each lane owns OWN rows of the symmetric
// matrix (dof lane, lane + 32, ...) in its own memory. A constraint row touches only the dofs on
// its links' root paths, so most entries are zero: every lane also keeps the nonzero pattern of
// its rows as bits, and the elimination visits only those. Leaves are eliminated first (L' D L),
// which adds no fill on a tree. Contacts between two branches add their fill to the pattern.
// Values and patterns travel by SIMD shuffles, so no step needs a barrier.
#if WIDE && defined(__METAL_VERSION__)
#define UNROLL_DIM _Pragma("unroll")
#define EACH_OWN(b) _Pragma("unroll") for (int b = 0; b < OWN; ++b)
struct WideRows { float h[OWN][NV]; uint nz[OWN][OWN]; };   // values; nonzero columns, 32 per word

inline uint word_of(dmask m, int k) {
#if NV > 64
    return uint((k < 2 ? m.lo : m.hi) >> (32 * (k & 1)));
#else
    return uint(m >> (32 * k));
#endif
}

// Add J_s' W J_s for DIM constraint rows s = st.. to the owned Hessian rows. W is the cone block
// hc, or the diagonal weights when hc is null.
template <int DIM> inline void wide_rows(const device float *sc, const device float *J, int st, bool block,
                                         const device float *hc, thread WideRows &H, uint lane) {
    float jc[DIM][OWN], bv[DIM][OWN];
    uint nz[OWN];
    EACH_OWN(b) {
        int j = LANES * b + int(lane);
        bool any = false;
        UNROLL_DIM for (int a = 0; a < DIM; ++a) { jc[a][b] = j < NV ? J[(st + a) * NV + j] : 0.0f; any = any || jc[a][b] != 0.0f; }
        nz[b] = lballot(any);
        UNROLL_DIM for (int a = 0; a < DIM; ++a) {
            float v = 0.0f;
            if (block) UNROLL_DIM for (int c = 0; c < DIM; ++c) v += hc[a * DIM + c] * jc[c][b];
            else v = sc[SC_XA + st + a] * jc[a][b];
            bv[a][b] = v;
        }
    }
    EACH_OWN(b) if ((nz[b] >> lane) & 1u) EACH_OWN(k) H.nz[b][k] |= nz[k];
    EACH_OWN(k) for (uint bits = nz[k]; bits; bits &= bits - 1u) {
        ushort from = ushort(ctz(bits));
        float ji[DIM];
        UNROLL_DIM for (int a = 0; a < DIM; ++a) ji[a] = simd_shuffle(jc[a][k], from);
        EACH_OWN(b) {
            float v = 0.0f;
            UNROLL_DIM for (int a = 0; a < DIM; ++a) v += ji[a] * bv[a][b];
            H.h[b][LANES * k + from] += v;
        }
    }
}

// H = M + J' W J at the current iterate (weights and cone blocks from eval_rows(store)).
inline void wide_hessian(const device float *sc, const device float *J, const TG float *w, int nr, int nc,
                         thread WideRows &H, uint lane) {
    int first_con = nc > 0 ? int(sc[SC_CON]) : nr;
    EACH_OWN(b) {
        int j = LANES * b + int(lane);
        for (int i = 0; i < NV; ++i) H.h[b][i] = j < NV ? w[TW_M + j * NV + i] : 0.0f;
        dmask path = j < NV ? link_mask(D_LINK[j]) : dmask{};   // M couples a dof with its root path
        EACH_OWN(k) H.nz[b][k] = word_of(path, k);
    }
    for (int r = 0; r < first_con; ++r)
        if (sc[SC_XA + r] != 0.0f) wide_rows<1>(sc, J, r, false, sc, H, lane);
#if !PYRAMIDAL
    for (int c = 0; c < nc; ++c) {
        int zone = int(sc[SC_ZONE + c]);
        if (zone == 0) continue;
        int st = int(sc[SC_CON + 8 * c]), dim = int(sc[SC_CON + 8 * c + 1]);
        const device float *hc = sc + SC_HC + 36 * c;
        if (HAS_DIM1 && dim == 1) wide_rows<1>(sc, J, st, zone == 2, hc, H, lane);
        else if (HAS_DIM3 && dim == 3) wide_rows<3>(sc, J, st, zone == 2, hc, H, lane);
        else if (HAS_DIM4 && dim == 4) wide_rows<4>(sc, J, st, zone == 2, hc, H, lane);
        else if (HAS_DIM6 && dim == 6) wide_rows<6>(sc, J, st, zone == 2, hc, H, lane);
    }
#endif
}

// TW_DIR = -H^-1 g. False (on every lane) when H is not positive definite.
inline bool wide_direction(TG float *w, thread WideRows &H, uint lane) {
    float x[OWN], d[OWN];
    EACH_OWN(b) { int j = LANES * b + int(lane); x[b] = j < NV ? -w[TW_GRAD + j] : 0.0f; d[b] = 1.0f; }
    for (int p = OWN - 1; p >= 0; --p)
        for (int q = min(LANES, NV - LANES * p) - 1; q >= 0; --q) {
            int i = LANES * p + q;
            ushort own = ushort(q);
            float pivot = simd_shuffle(H.h[p][i], own);
            if (!(pivot > 0.0f)) return false;
            if (int(lane) == q) d[p] = pivot;
            uint nz[OWN];   // columns below i in row i
            EACH_OWN(k) nz[k] = simd_shuffle(H.nz[p][k], own) & (k < p ? ~0u : k == p ? (1u << q) - 1u : 0u);
            float xi = simd_shuffle(x[p], own), l[OWN];
            EACH_OWN(b) {
                bool in = (nz[b] >> lane) & 1u;
                l[b] = in ? H.h[b][i] / pivot : 0.0f;
                if (in) EACH_OWN(k) H.nz[b][k] |= nz[k];
                x[b] -= l[b] * xi;
            }
            EACH_OWN(k) for (uint bits = nz[k]; bits; bits &= bits - 1u) {
                int c = LANES * k + int(ctz(bits));
                float v = simd_shuffle(H.h[p][c], own);
                EACH_OWN(b) H.h[b][c] -= l[b] * v;
            }
        }
    // Roots first: a solved entry moves to the rows below it. Entries outside the pattern are zero.
    EACH_OWN(b) x[b] /= d[b];
    for (int i = 0; i < NV; ++i) {
        float y = simd_shuffle(x[i / LANES], ushort(i % LANES));
        EACH_OWN(b) if (LANES * b + int(lane) > i) x[b] -= H.h[b][i] / d[b] * y;
    }
    EACH_OWN(b) { int j = LANES * b + int(lane); if (j < NV) w[TW_DIR + j] = x[b]; }
    SYNC();
    return true;
}
#endif
