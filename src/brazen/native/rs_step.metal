// One float32 step of one env after kinematics and collision (golden: brazen/step.step), in
// three parts. The fused path prepares dynamics with kinematics and combines the
// constraint rows, Newton and integration. The CPU runs the three parts back to back.
//   rs_prepare : smooth dynamics, the unconstrained acceleration, constraint rows
//   rs_newton  : Newton on the primal problem
//   rs_noslip (optional), then rs_integrate
// Every lane of the env's SIMD group calls them; lane 0 writes the stats.
#define RS_OK 0
#define RS_ROWS_OVERFLOW 1
#define RS_HESSIAN 2
#define RS_IMPLICIT 3
#define RS_MASS 4
#define RS_NONFINITE 6   // 5: RS_CONTACTS_OVERFLOW (rs_kernels.metal)

inline bool smooth_solve(device float *st, device float *sc, TG float *w, RS_DYN float *inertia, uint lane) {
    RS_DYN float *comp = inertia + 13 * NL;
#if RS_LOCAL
    // Composite inertia dies before force accumulation. Both die before factorization.
    RS_DYN float *forces = comp;
#else
    device float *forces = sc + SC_F;
#endif
    link_inertias(inertia, comp, sc, st, lane);
    mass_matrix(comp, sc, st, w + TW_M, lane);
    bias_force(inertia, forces, sc, st + ST_QD, w, lane);
    passive_actuation(sc, st, w, lane);
    for (int i = lane; i < NV; i += LANES) w[TW_A0 + i] = w[TW_SMOOTH + i];
    SYNC();
    return solve_spd<true>(w, w + TW_A0, lane);
}

#if !RS_LOCAL
inline int rs_prepare(device float *st, device float *sc, device float *J, TG float *w, const device float *contacts, int ncon, uint lane) {
    if (!smooth_solve(st, sc, w, sc + SC_INER, lane)) return RS_MASS;
    return build_rows(sc, J, st, contacts, ncon, lane) ? RS_OK : RS_ROWS_OVERFLOW;
}
#endif

template <typename Jacobian>
inline int rs_newton(device float *st, device float *sc, Jacobian J, TG float *w, uint lane) {
    int nr = int(sc[SC_COUNT]), nc = int(sc[SC_COUNT + 1]);
#if RS_TINY_NO_CONTACT
    // With no constraint costs, the unconstrained acceleration minimizes the primal.
    if (nr == 0) {
        bool bad = false;
        for (int i = lane; i < NV; i += LANES) { w[TW_QACC + i] = w[TW_A0 + i]; bad = bad || !isfinite(w[TW_A0 + i]); }
        if (lballot(bad)) return RS_NONFINITE;
        if (lane == 0) {
            st[ST_STATS] = 0.0f; st[ST_STATS + 1] = 0.0f; st[ST_STATS + 2] = 0.0f;
        }
        SYNC();
        return RS_OK;
    }
#endif
    bool converged;
    int it = newton_solve(sc, J, w, st + ST_WARM, nr, nc, lane, converged);
    if (it < 0) return it == -1 ? RS_HESSIAN : RS_NONFINITE;
    if (lane == 0) {
        st[ST_STATS] = float(it); st[ST_STATS + 1] = float(nr); st[ST_STATS + 2] = float(nc);
        if (!converged) st[ST_STATS + 4] += 1.0f;
    }
    return RS_OK;
}

#if NOSLIP_IT > 0
inline int rs_noslip(device float *st, device float *sc, device float *J, TG float *w, uint lane) {
    int nr = int(sc[SC_COUNT]), nc = int(sc[SC_COUNT + 2]);
    if (lane == 0) st[ST_STATS + 3] = 0.0f;
    if (nr == 0) return RS_OK;
    for (int r = lane; r < nr; r += LANES) sc[SC_FN + r] = sc[SC_FORCE + r];
    SYNC();
    // Narrow Metal keeps the Newton factor in registers and preserves chol(M).
#if !defined(__METAL_VERSION__) || WIDE
    for (int i = lane; i < NV * NV; i += LANES) w[TW_L + i] = w[TW_M + i];
    SYNC();
    if (!chol_factor(w + TW_L, w + TW_SCALAR, lane)) return RS_MASS;
#endif
    int sweeps = noslip(sc, J, w, nr, nc, lane);
    for (int r = lane; r < nr; r += LANES) sc[SC_XA + r] = sc[SC_FORCE + r] - sc[SC_FN + r];
    SYNC();
    jtmul(J, sc + SC_XA, w + TW_GRAD, nr, lane);
    if (lane == 0) st[ST_STATS + 3] = float(sweeps);
    return RS_OK;
}
#endif

inline int rs_integrate(device float *st, device float *sc, device float *J, TG float *w, uint lane) {
    int nr = int(sc[SC_COUNT]);
    bool corrected = NOSLIP_IT > 0 && nr > 0;
    for (int i = lane; i < NV; i += LANES) {
        if (!corrected) w[TW_GRAD + i] = 0.0f;
        float next = w[TW_QACC + i];
        if (corrected) for (int j = 0; j < NV; ++j) next += w[TW_L + i * NV + j] * w[TW_GRAD + j];
        st[ST_WARM + i] = next;
    }
    if (!NOSLIP_IT && lane == 0) st[ST_STATS + 3] = 0.0f;
    SYNC();
    if (!integrate(sc, J, st, w, nr, lane)) return RS_IMPLICIT;
    screw_update(st, lane);
    return RS_OK;
}

#if !defined(__METAL_VERSION__) || RS_TINY_NO_CONTACT
inline int rs_finish(device float *st, device float *sc, device float *J, TG float *w, uint lane) {
#if NOSLIP_IT > 0
    int status = rs_noslip(st, sc, J, w, lane);
    if (status != RS_OK) return status;
#endif
    return rs_integrate(st, sc, J, w, lane);
}

inline int rs_step(device float *st, device float *sc, device float *J, TG float *w, const device float *contacts, int ncon, uint lane) {
    int s = rs_prepare(st, sc, J, w, contacts, ncon, lane);
    if (s == RS_OK) s = rs_newton(st, sc, J, w, lane);
    return s == RS_OK ? rs_finish(st, sc, J, w, lane) : s;
}
#endif
