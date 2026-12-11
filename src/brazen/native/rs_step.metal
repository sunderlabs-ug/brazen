// One float32 step of one env after kinematics and collision (golden: brazen/step.step), in
// three parts that run as separate GPU kernels (each gets the register budget of its own code,
// and the work area travels through SC_W between them) and back to back in the CPU build:
//   rs_prepare : smooth dynamics, the unconstrained acceleration, constraint rows
//   rs_newton  : Newton on the primal problem
//   rs_finish  : noslip and implicitfast integration
// Every lane of the env's SIMD group calls them; lane 0 writes the stats.
#define RS_OK 0
#define RS_ROWS_OVERFLOW 1
#define RS_HESSIAN 2
#define RS_IMPLICIT 3
#define RS_MASS 4

inline int rs_prepare(device float *st, device float *sc, device float *J, TG float *w, const device float *contacts, int ncon, uint lane) {
    link_inertias(sc, st, lane);
    mass_matrix(sc, st, w + TW_M, lane);
    bias_force(sc, st + ST_QD, w, lane);
    passive_actuation(sc, st, w, lane);
    for (int i = lane; i < NV * NV; i += LANES) w[TW_L + i] = w[TW_M + i];
    SYNC();
    if (!chol_factor(w + TW_L, w + TW_SCALAR, lane)) return RS_MASS;
    for (int i = lane; i < NV; i += LANES) w[TW_A0 + i] = w[TW_SMOOTH + i];
    SYNC();
    chol_solve(w + TW_L, w + TW_A0, lane);
    return build_rows(sc, J, st, contacts, ncon, lane) ? RS_OK : RS_ROWS_OVERFLOW;
}

inline int rs_newton(device float *st, device float *sc, device float *J, TG float *w, uint lane) {
    int nr = int(sc[SC_COUNT]), nc = int(sc[SC_COUNT + 1]);
#if RS_TINY_NO_CONTACT
    // With no constraint costs, the unconstrained acceleration minimizes the primal.
    if (nr == 0) {
        for (int i = lane; i < NV; i += LANES) w[TW_QACC + i] = w[TW_A0 + i];
        if (lane == 0) {
            st[ST_STATS] = 0.0f; st[ST_STATS + 1] = 0.0f; st[ST_STATS + 2] = 0.0f;
        }
        SYNC();
        return RS_OK;
    }
#endif
    bool converged;
    int it = newton_solve(sc, J, w, st + ST_WARM, nr, nc, lane, converged);
    if (it < 0) return RS_HESSIAN;
    if (lane == 0) {
        st[ST_STATS] = float(it); st[ST_STATS + 1] = float(nr); st[ST_STATS + 2] = float(nc);
        if (!converged) st[ST_STATS + 4] += 1.0f;
    }
    return RS_OK;
}

inline int rs_finish(device float *st, device float *sc, device float *J, TG float *w, uint lane) {
    int nr = int(sc[SC_COUNT]), nc = int(sc[SC_COUNT + 1]);
    // TW_GRAD becomes J' (f - f_newton): what noslip changed (zero without noslip)
    for (int i = lane; i < NV; i += LANES) w[TW_GRAD + i] = 0.0f;
    SYNC();
    int sweeps = 0;
    if (NOSLIP_IT > 0 && nr > 0) {
        for (int r = lane; r < nr; r += LANES) sc[SC_FN + r] = sc[SC_FORCE + r];
        SYNC();
        // Narrow Metal keeps Newton's factor in registers, so TW_L still holds chol(M).
#if !defined(__METAL_VERSION__) || WIDE
        for (int i = lane; i < NV * NV; i += LANES) w[TW_L + i] = w[TW_M + i];
        SYNC();
        chol_factor(w + TW_L, w + TW_SCALAR, lane);
#endif
        sweeps = noslip(sc, J, w, nr, nc, lane);
        for (int r = lane; r < nr; r += LANES) sc[SC_XA + r] = sc[SC_FORCE + r] - sc[SC_FN + r];
        SYNC();
        jtmul(J, sc + SC_XA, w + TW_GRAD, nr, lane);
    }
    // the next step's warmstart: the solver's qacc (noslip's change through M^-1, in TW_L)
    for (int i = lane; i < NV; i += LANES) {
        float s = w[TW_QACC + i];
        if (NOSLIP_IT > 0 && nr > 0) for (int j = 0; j < NV; ++j) s += w[TW_L + i * NV + j] * w[TW_GRAD + j];
        st[ST_WARM + i] = s;
    }
    SYNC();
    if (!integrate(sc, J, st, w, nr, lane)) return RS_IMPLICIT;
    screw_update(st, lane);
    if (lane == 0) st[ST_STATS + 3] = float(sweeps);
    return RS_OK;
}

inline int rs_step(device float *st, device float *sc, device float *J, TG float *w, const device float *contacts, int ncon, uint lane) {
    int s = rs_prepare(st, sc, J, w, contacts, ncon, lane);
    if (s == RS_OK) s = rs_newton(st, sc, J, w, lane);
    return s == RS_OK ? rs_finish(st, sc, J, w, lane) : s;
}
