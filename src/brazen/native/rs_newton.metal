// Newton solver pieces of MuJoCo's primal constraint problem in float32 (golden: brazen/newton.py):
// cost 1/2 (a - a0)' M (a - a0) + sum of row costs at x = J a - aref, with equality,
// friction-loss (Huber), limit and elliptic-cone contact costs. Rows before the first contact
// stride over lanes one row each, contacts one contact each; sums reduce across the SIMD group.

// Cost, slope and curvature of contact c's DIM rows (elliptic cone; DIM a template constant so
// the small arrays stay in registers), with eval_rows' stores.
template <int DIM> inline float3 cone_rows(device float *sc, int c, float alpha, bool store) {
    const device float *cd = sc + SC_CON + 8 * c;
    int s = int(cd[0]);
    float mu = cd[2], x[DIM], jd[DIM], f[DIM], cost = 0.0f, slope = 0.0f, curv = 0.0f;
    UNROLL_FULL for (int j = 0; j < DIM; ++j) { jd[j] = sc[SC_JD + s + j]; x[j] = sc[SC_JA + s + j] + alpha * jd[j]; f[j] = 0.0f; }
    int zone;
    if (DIM == 1) {
        zone = x[0] < 0.0f ? 1 : 0;
    } else {
        float N = mu * x[0], T2 = 0.0f;
        UNROLL_FULL for (int j = 1; j < DIM; ++j) { float u = x[j] * cd[2 + j]; T2 += u * u; }
        float T = sqrt(T2);
        if (N >= mu * T || (T <= 0.0f && N >= 0.0f)) zone = 0;
        else if (mu * N + T <= 0.0f || (T <= 0.0f && N < 0.0f)) zone = 1;
        else zone = 2;
        if (zone == 2) {
            float dm = sc[SC_D + s] / (mu * mu * (1.0f + mu * mu)), nmt = N - mu * T, fn = -dm * nmt * mu;
            f[0] = fn;
            UNROLL_FULL for (int j = 1; j < DIM; ++j) f[j] = -fn / T * x[j] * cd[2 + j] * cd[2 + j];
            cost += 0.5f * dm * nmt * nmt;
            // cone Hessian (newton._cone_hessian) in row coordinates
            // entries made where used (no DIM x DIM array: registers are the kernel's occupancy)
            float t = max(T, 1e-15f), ttt = max(t * t * t, 1e-15f);
            device float *hc = sc + SC_HC + 36 * c;
            UNROLL_FULL for (int a = 0; a < DIM; ++a) {
                float ua = a == 0 ? N : x[a] * cd[2 + a], sa = a == 0 ? mu : cd[2 + a];
                UNROLL_FULL for (int b = 0; b <= a; ++b) {
                    float ub = b == 0 ? N : x[b] * cd[2 + b], sb = b == 0 ? mu : cd[2 + b];
                    float v = a == 0 ? 1.0f : (b == 0 ? -mu / t * ua : mu * N / ttt * ua * ub + (a == b ? mu * mu - mu * N / t : 0.0f));
                    v *= dm * sa * sb;
                    curv += (a == b ? 1.0f : 2.0f) * jd[a] * v * jd[b];
                    if (store) { hc[a * DIM + b] = v; hc[b * DIM + a] = v; }
                }
            }
        }
    }
    if (zone == 1) UNROLL_FULL for (int j = 0; j < DIM; ++j) {
        float D = sc[SC_D + s + j];
        f[j] = -D * x[j]; cost += 0.5f * D * x[j] * x[j]; curv += D * jd[j] * jd[j];
    }
    UNROLL_FULL for (int j = 0; j < DIM; ++j) slope -= f[j] * jd[j];
    if (store) {
        sc[SC_ZONE + c] = float(zone);
        UNROLL_FULL for (int j = 0; j < DIM; ++j) { sc[SC_FORCE + s + j] = f[j]; sc[SC_XA + s + j] = zone == 1 ? sc[SC_D + s + j] : 0.0f; }
    }
    return float3(cost, slope, curv);
}

// Cost, slope and curvature of the row costs at x = JA + alpha JD (per lane, reduced by the
// caller). With store, forces go to SC_FORCE, Hessian weights to SC_XA (D for rows in their
// quadratic zone, else 0), cone zones to SC_ZONE and surface-zone cone blocks to SC_HC.
inline float3 eval_rows(device float *sc, float alpha, int nr, int nc, bool store, uint lane) {
    float cost = 0.0f, slope = 0.0f, curv = 0.0f;
    int first_con = nc > 0 ? int(sc[SC_CON]) : nr;
    for (int i = lane; i < first_con; i += LANES) {
        float D = sc[SC_D + i], jd = sc[SC_JD + i], xi = sc[SC_JA + i] + alpha * jd, f = 0.0f, wq = 0.0f;
        int kind = int(sc[SC_KIND + i]);
        if (kind == R_FRICTION) {
            float fl = sc[SC_FL + i], rf = fl / D;
            if (xi <= -rf) { f = fl; cost -= fl * (0.5f * rf + xi); }
            else if (xi >= rf) { f = -fl; cost -= fl * (0.5f * rf - xi); }
            else { f = -D * xi; wq = D; cost += 0.5f * D * xi * xi; }
        } else if (kind == R_EQUALITY || xi < 0.0f) { f = -D * xi; wq = D; cost += 0.5f * D * xi * xi; }
        slope -= f * jd;
        curv += wq * jd * jd;
        if (store) { sc[SC_FORCE + i] = f; sc[SC_XA + i] = wq; }
    }
#if !PYRAMIDAL
    for (int c = lane; c < nc; c += LANES) {
        int dim = int(sc[SC_CON + 8 * c + 1]);
        float3 r = float3(0.0f);   // only the model's condims are compiled (HAS_DIM*)
        if (HAS_DIM1 && dim == 1) r = cone_rows<1>(sc, c, alpha, store);
        else if (HAS_DIM3 && dim == 3) r = cone_rows<3>(sc, c, alpha, store);
        else if (HAS_DIM4 && dim == 4) r = cone_rows<4>(sc, c, alpha, store);
        else if (HAS_DIM6 && dim == 6) r = cone_rows<6>(sc, c, alpha, store);
        cost += r.x; slope += r.y; curv += r.z;
    }
#endif
    return float3(lsum(cost), lsum(slope), lsum(curv));
}

// v_r = J_r . x (- aref) for every row, lanes over rows (reading J's rows, which the Hessian pass
// of the same iteration also reads: Newton does not touch J')
inline void jmul(device float *sc, const device float *J, const TG float *x, device float *out, int nr, bool aref, uint lane) {
    for (int r = lane; r < nr; r += LANES) {
        float s = 0.0f;
        UNROLL_FULL for (int i = 0; i < NV; ++i) s += J[r * NV + i] * x[i];
        out[r] = aref ? s - sc[SC_AREF + r] : s;
    }
    SYNC();
}

// out_i = sum_r J_ri f_r, lanes over dofs
inline void jtmul(const device float *J, const device float *f, TG float *out, int nr, uint lane) {
    for (int i = lane; i < NV; i += LANES) {
        float s = 0.0f;
        UNROLL8
        for (int r = 0; r < nr; ++r) s += J[r * NV + i] * f[r];
        out[i] = s;
    }
    SYNC();
}

// Hessian contribution of contact c's DIM rows from st into column j (h): zone 1 rows by their
// weights, surface-zone cones by their block (SC_HC); only the rows' nonzero dofs i are visited.
// Returns the rows' share of (J' f)_j.
template <int DIM> inline float cone_hessian(const device float *sc, const device float *J, int c, int st, HCOL float *h, int j, uint lane) {
    float jc[DIM], bv[DIM], g = 0.0f;
    dmask m = 0;
    UNROLL_FULL for (int a = 0; a < DIM; ++a) {
        jc[a] = j < NV ? J[(st + a) * NV + j] : 0.0f;
        m |= row_dofs(J + (st + a) * NV, lane);
        g += jc[a] * sc[SC_FORCE + st + a];
    }
    if (sc[SC_ZONE + c] == 2.0f) {
        const device float *hc = sc + SC_HC + 36 * c;
        UNROLL_FULL for (int a = 0; a < DIM; ++a) { float v = 0.0f; UNROLL_FULL for (int b = 0; b < DIM; ++b) v += hc[a * DIM + b] * jc[b]; bv[a] = v; }
    } else {
        UNROLL_FULL for (int a = 0; a < DIM; ++a) bv[a] = sc[SC_XA + st + a] * jc[a];
    }
    UNROLL_FULL for (int i = 0; i < NV; ++i) {
        if (!((m >> i) & 1u)) continue;
        float v = 0.0f;
        UNROLL_FULL for (int a = 0; a < DIM; ++a) v += lrow(jc[a], J + (st + a) * NV, i) * bv[a];
        h[i] += v;
    }
    return g;
}

// Column j of H = M + J' W J with W the row weights (D in a row's quadratic zone) and the
// surface-zone cone blocks (from eval_rows(store)), in registers, and (J' f)_j (returned) in the
// same pass over the rows. On the GPU lane j computes column j; rows add rank-1 (cones rank-DIM)
// updates over their nonzero dofs, whose entries come from the owning lanes. Rows with zero
// weight add no Hessian term; contacts in the free zone (no force either) are skipped.
inline float hessian_column(device float *sc, const device float *J, const TG float *w, int nr, int nc, int j, uint lane, HCOL float *h) {
    int first_con = nc > 0 ? int(sc[SC_CON]) : nr;
    float g = 0.0f;
    UNROLL_FULL for (int i = 0; i < NV; ++i) h[i] = j < NV ? w[TW_M + i * NV + j] : 0.0f;
    UNROLL8
    for (int r = 0; r < first_con; ++r) {
        const device float *Jr = J + r * NV;
        float d = sc[SC_XA + r], jj = j < NV ? Jr[j] : 0.0f;
        g += jj * sc[SC_FORCE + r];
        if (d == 0.0f) continue;
        float b = d * jj;
        dmask m = row_dofs(Jr, lane);
        UNROLL_FULL for (int i = 0; i < NV; ++i) if ((m >> i) & 1u) h[i] += lrow(jj, Jr, i) * b;
    }
    for (int c = 0; c < nc; ++c) {
        if (sc[SC_ZONE + c] == 0.0f) continue;
        int st = int(sc[SC_CON + 8 * c]), dim = int(sc[SC_CON + 8 * c + 1]);
        if (HAS_DIM1 && dim == 1) g += cone_hessian<1>(sc, J, c, st, h, j, lane);
        else if (HAS_DIM3 && dim == 3) g += cone_hessian<3>(sc, J, c, st, h, j, lane);
        else if (HAS_DIM4 && dim == 4) g += cone_hessian<4>(sc, J, c, st, h, j, lane);
        else if (HAS_DIM6 && dim == 6) g += cone_hessian<6>(sc, J, c, st, h, j, lane);
    }
    return g;
}

#if defined(__METAL_VERSION__) && !WIDE
// Contact c's rows st.. (DIM) into column j (h) as cone_hessian. The weights (the surface-zone
// cone block when `block`, else the rows' diagonal weights) are read where used: every lane
// reads the same address, and keeping the block in registers cost the kernel occupancy. Every
// dof is updated (zero entries add zero): a branch per dof costs more than its multiply-add.
// Returns the rows' share of (J' f)_j.
template <int DIM> inline float cone_hessian_lanes(const device float *sc, const device float *J, int st, int c, bool block, thread float *h, int j, uint lane) {
    float jc[DIM], bv[DIM], g = 0.0f;
    const device float *hc = sc + SC_HC + 36 * c;
    UNROLL_FULL for (int a = 0; a < DIM; ++a) {
        jc[a] = j < NV ? J[(st + a) * NV + j] : 0.0f;
        g += jc[a] * sc[SC_FORCE + st + a];
    }
    UNROLL_FULL for (int a = 0; a < DIM; ++a) {
        float v = 0.0f;
        UNROLL_FULL for (int b = 0; b < DIM; ++b)
            v += (block ? hc[a * DIM + b] : (a == b ? sc[SC_XA + min(st + a, MAXROWS - 1)] : 0.0f)) * jc[b];
        bv[a] = v;
    }
    UNROLL_FULL for (int i = 0; i < NV; ++i) {
        float v = 0.0f;
        UNROLL_FULL for (int a = 0; a < DIM; ++a) v += simd_shuffle(jc[a], ushort(i)) * bv[a];
        h[i] += v;
    }
    return g;
}

// hessian_column for lane j = column j on the GPU, with its device reads made parallel and no
// per-dof branches: rows before the first contact load without a branch around them, and per chunk of 32 contacts each
// lane first loads one contact's zone, first row and dim, which the contact loop takes by shuffles.
inline float hessian_column_lanes(device float *sc, const device float *J, const TG float *w, int nr, int nc, uint lane, thread float *h) {
    int j = int(lane), first_con = nc > 0 ? int(sc[SC_CON]) : nr;
    float g = 0.0f;
    UNROLL_FULL for (int i = 0; i < NV; ++i) h[i] = j < NV ? w[TW_M + i * NV + j] : 0.0f;
    UNROLL8
    for (int r = 0; r < first_con; ++r) {
        const device float *Jr = J + r * NV;
        float d = sc[SC_XA + r], jj = j < NV ? Jr[j] : 0.0f, b = d * jj;
        g += jj * sc[SC_FORCE + r];
        if (d == 0.0f) continue;
        UNROLL_FULL for (int i = 0; i < NV; ++i) h[i] += simd_shuffle(jj, ushort(i)) * b;
    }
#if !PYRAMIDAL
    for (int c0 = 0; c0 < nc; c0 += LANES) {
        int c = min(c0 + j, nc - 1);
        const device float *cd = sc + SC_CON + 8 * c;
        float zone = c0 + j < nc ? sc[SC_ZONE + c] : 0.0f;
        int st = int(cd[0]), dim = int(cd[1]);
        for (int q = 0; q < min(LANES, nc - c0); ++q) {
            ushort own = ushort(q);
            float zq = simd_shuffle(zone, own);
            if (zq == 0.0f) continue;
            int sq = simd_shuffle(st, own), dq = simd_shuffle(dim, own), cq = c0 + q;
            if (HAS_DIM1 && dq == 1) g += cone_hessian_lanes<1>(sc, J, sq, cq, zq == 2.0f, h, j, lane);
            else if (HAS_DIM3 && dq == 3) g += cone_hessian_lanes<3>(sc, J, sq, cq, zq == 2.0f, h, j, lane);
            else if (HAS_DIM4 && dq == 4) g += cone_hessian_lanes<4>(sc, J, sq, cq, zq == 2.0f, h, j, lane);
            else if (HAS_DIM6 && dq == 6) g += cone_hessian_lanes<6>(sc, J, sq, cq, zq == 2.0f, h, j, lane);
        }
    }
#endif
    return g;
}
#endif

// H and J' f at the current iterate in one pass over the rows: on the GPU lane j holds column j
// (= row j, H is symmetric) in h; WIDE and the CPU build (one lane) write the columns to TW_L,
// lanes over columns. J' f goes to TW_TMP.
inline void hessian_grad(device float *sc, const device float *J, TG float *w, int nr, int nc, uint lane, thread float *h) {
#if defined(__METAL_VERSION__) && !WIDE
    float g = hessian_column_lanes(sc, J, w, nr, nc, lane, h);
    if (int(lane) < NV) w[TW_TMP + lane] = g;
#elif defined(__METAL_VERSION__)   // WIDE: lane j builds column j as row j of TW_L
    for (int j = lane; j < NV; j += LANES) w[TW_TMP + j] = hessian_column(sc, J, w, nr, nc, j, lane, w + TW_L + j * NV);
#else
    for (int j = lane; j < NV; j += LANES) {
        w[TW_TMP + j] = hessian_column(sc, J, w, nr, nc, j, lane, h);
        for (int i = 0; i < NV; ++i) w[TW_L + i * NV + j] = h[i];
    }
#endif
    SYNC();
}

// Newton direction TW_DIR = -H^-1 TW_GRAD from hessian_grad's H; false when H is not positive
// definite. Blocked Newton borrows TW_L only when noslip needs no mass factor.
inline bool newton_direction(TG float *w, thread float *h, uint lane) {
#if defined(__METAL_VERSION__) && !WIDE
#if !NOSLIP_IT && NV >= 8
    // Keep only one block of the Newton factor live at a time.
    TG float *L = w + TW_L;
    int i = min(int(lane), NV - 1);
    if (lane < NV) {
        UNROLL_FULL for (int j = 0; j < NV; ++j) L[i * NV + j] = h[j];
    }
    SYNC();
    if (!chol_factor(L, w + TW_SCALAR, lane)) return false;
    float x = chol_solve_regs(L + i * NV, 1.0f / L[i * NV + i], -w[TW_GRAD + i], lane);
#else
    float rinv = 0.0f;
    if (!chol_factor_regs(h, rinv, lane)) return false;
    float x = chol_solve_regs(h, rinv, int(lane) < NV ? -w[TW_GRAD + lane] : 0.0f, lane);
#endif
    if (int(lane) < NV) w[TW_DIR + lane] = x;
    SYNC();
#else
    if (!chol_factor(w + TW_L, w + TW_SCALAR, lane)) return false;
    for (int i = lane; i < NV; i += LANES) w[TW_DIR + i] = -w[TW_GRAD + i];
    SYNC();
    chol_solve(w + TW_L, w + TW_DIR, lane);
#endif
    return true;
}

