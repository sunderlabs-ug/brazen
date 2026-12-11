// Newton iteration (golden: brazen/newton.solve) of the float32 step: the direction from the
// Hessian with the cone blocks (rs_newton.newton_direction), and a safeguarded 1-D Newton line
// search on the cost along it (the cost is convex and piecewise quadratic in the step length,
// so a few slope/curvature evaluations replace bisection).
#ifndef NEWTON_ITERS      // RigidSim(model_iterations=True): min(50, the model's opt.iterations)
#define NEWTON_ITERS 50   // float32 converges in < 15 on the tasks
#endif
#ifndef LS_ITERS          // RigidSim(model_iterations=True): min(20, the model's opt.ls_iterations)
#define LS_ITERS 20       // safeguarded Newton on the slope: a few evaluations in practice
#endif

// Pyramidal contacts reduce to independent rows, so J' f is cheap to compute
// before deciding whether another Newton direction is needed.
#if PYRAMIDAL && defined(__METAL_VERSION__) && !WIDE
#define RS_DEFER_HESSIAN 1
#endif

#if RS_DEFER_HESSIAN && (!ISLANDS || SINGLE_TREE)
// For a single island we select the same candidate for every dof. Project both
// candidates in one pass over J, keeping their residuals in JA and the idle JD.
template <typename Jacobian>
inline void warmstart(device float *sc, Jacobian J, TG float *w, const device float *warm, int nr, int nc, uint lane) {
    const TG float *a0 = w + TW_A0;
    float cw = 0.0f, cs = 0.0f, gauss = 0.0f;
    bool used = false;
    for (int r = lane; r < nr; r += LANES) {
        float x = 0.0f, y = 0.0f;
        UNROLL_FULL for (int i = 0; i < NV; ++i) {
            float j = J[r * NV + i];
            x += j * warm[i];
            y += j * a0[i];
            used |= (j != 0.0f);
        }
        x -= sc[SC_AREF + r];
        y -= sc[SC_AREF + r];
        sc[SC_JA + r] = x;
        sc[SC_JD + r] = y;
        float f = 0.0f, weight = 0.0f, d = sc[SC_D + r];
        scalar_row(sc, r, x, d, cw, f, weight);
        scalar_row(sc, r, y, d, cs, f, weight);
    }
    if (lane < NV) {
        float s = 0.0f;
        for (int j = 0; j < NV; ++j) s += w[TW_M + lane * NV + j] * (warm[j] - a0[j]);
        gauss = 0.5f * s * (warm[lane] - a0[lane]);
    }
    bool smooth = lsum(cw) + lsum(gauss) > lsum(cs);
    if (ISLANDS && nr > 0 && !lor(uint(used))) smooth = true;
    if (lane < NV) w[TW_QACC + lane] = smooth ? a0[lane] : warm[lane];
    for (int r = lane; r < nr; r += LANES) {
        if (smooth) sc[SC_JA + r] = sc[SC_JD + r];
        sc[SC_JD + r] = 0.0f;
    }
    SYNC();
}
#else
// Total cost (Gauss + rows) at the acceleration x (TW_DIR as scratch is not touched)
template <typename Jacobian>
inline float total_cost(device float *sc, Jacobian J, TG float *w, const TG float *x, int nr, int nc, uint lane) {
    jmul(sc, J, x, sc + SC_JA, nr, true, lane);
    for (int r = lane; r < nr; r += LANES) sc[SC_JD + r] = 0.0f;
    SYNC();
    float rows = eval_rows(sc, 0.0f, nr, nc, false, lane).x, gauss = 0.0f;
    for (int i = lane; i < NV; i += LANES) {
        float s = 0.0f;
        for (int j = 0; j < NV; ++j) s += w[TW_M + i * NV + j] * (x[j] - w[TW_A0 + j]);
        gauss += 0.5f * s * (x[i] - w[TW_A0 + i]);
    }
    SYNC();
    return rows + lsum(gauss);
}

// MuJoCo's warmstart (engine_forward.c warmstart): start from the last step's qacc unless the
// unconstrained acceleration costs less; dofs of kinematic trees without any constraint row
// take the unconstrained acceleration.
template <typename Jacobian>
inline void warmstart(device float *sc, Jacobian J, TG float *w, const device float *warm, int nr, int nc, uint lane) {
    TG float *a = w + TW_QACC;
    for (int i = lane; i < NV; i += LANES) a[i] = warm[i];
    SYNC();
    float cost_warm = total_cost(sc, J, w, a, nr, nc, lane);
    float cost_smooth = total_cost(sc, J, w, w + TW_A0, nr, nc, lane);
    bool smooth = cost_warm > cost_smooth;
    dmask used = 0;   // dofs that some row touches
    for (int r = lane; r < nr; r += LANES)
        UNROLL_FULL for (int i = 0; i < NV; ++i) if (J[r * NV + i] != 0.0f) used |= DBIT(i);
    used = dor(used);
    for (int i = lane; i < NV; i += LANES) {
        bool island = false;
        for (int j = 0; j < NV; ++j) island = island || (((used >> j) & 1u) && D_TREE[j] == D_TREE[i]);
        if (smooth || (ISLANDS && nr > 0 && !island)) a[i] = w[TW_A0 + i];
    }
    SYNC();
    jmul(sc, J, a, sc + SC_JA, nr, true, lane);
    for (int r = lane; r < nr; r += LANES) sc[SC_JD + r] = 0.0f;
    SYNC();
}
#endif

// Solves for qacc (TW_QACC) and row forces (SC_FORCE) from the warmstart; returns Newton
// iterations, -1 when a Hessian is not positive definite. Leaves qfrc_constraint = J' f in TW_GRAD.
// `converged` is whether an iterate passed the gradient test; the iteration cap and a step below
// float32 resolution end the solve without it.
template <typename Jacobian>
inline int newton_solve(device float *sc, Jacobian J, TG float *w, const device float *warm, int nr, int nc, uint lane,
                        thread bool &converged) {
    TG float *a = w + TW_QACC, *g = w + TW_GRAD, *dir = w + TW_DIR;
    const TG float *a0 = w + TW_A0, *M = w + TW_M;
    warmstart(sc, J, w, warm, nr, nc, lane);
    float scale = 1.0f;
    for (int i = lane; i < NV; i += LANES) {
        float s = 0.0f;
        for (int j = 0; j < NV; ++j) s += M[i * NV + j] * a0[j];
        float t = 0.0f;
        UNROLL8 for (int r = 0; r < nr; ++r) t += J[r * NV + i] * sc[SC_D + r] * sc[SC_AREF + r];
        scale = max(scale, max(fabs(s), fabs(t)));
    }
    scale = lmax(scale);
    SYNC();
    int it = 0;
    converged = false;   // left at the gradient test: the force, J a - aref and J' f of the last iterate are in place
    // Row data at the iterate: J a - aref here, then moved with each step (as MuJoCo moves Jaref);
    // forces and Hessian weights from this evaluation, then from the line search's last one,
    // which is at the next iterate. Per iteration one pass over J gives H and J' f, one J' d.
    eval_rows(sc, 0.0f, nr, nc, true, lane);
    SYNC();
    for (; it < NEWTON_ITERS; ++it) {
        float h[NV];
#if RS_DEFER_HESSIAN
        // At convergence only the gradient is needed. Avoid rebuilding the dense Hessian.
#if RS_FUSED_SOLVE
        float jf = lane < NV ? jt_column(J, sc + SC_FORCE, nr, lane) : 0.0f;
        float residual = 0.0f;
#else
        jtmul(J, sc + SC_FORCE, w + TW_TMP, nr, lane);
#endif
#else
        hessian_grad(sc, J, w, nr, nc, lane, h);
#endif
        float gmax = 0.0f;
        for (int i = lane; i < NV; i += LANES) {
            float s = 0.0f;
            for (int j = 0; j < NV; ++j) s += M[i * NV + j] * (a[j] - a0[j]);
#if RS_FUSED_SOLVE
            residual = s;
            g[i] = s - jf;
#else
            g[i] = s - w[TW_TMP + i];
#endif
            gmax = max(gmax, fabs(g[i]));
        }
        gmax = lmax(gmax);
        SYNC();
        if (gmax < 1e-6f * scale) { converged = true; break; }
#if RS_DEFER_HESSIAN
        hessian_column_lanes(sc, J, w, nr, 0, lane, h);
#endif
        if (!newton_direction(w, h, lane)) return -1;
        jmul(sc, J, dir, sc + SC_JD, nr, false, lane);
        float dMr = 0.0f, dMd = 0.0f;
        for (int i = lane; i < NV; i += LANES) {
#if RS_FUSED_SOLVE
            float md = 0.0f, mr = residual;   // already evaluated M (a - a0) above
            for (int j = 0; j < NV; ++j) md += M[i * NV + j] * dir[j];
#else
            float md = 0.0f, mr = 0.0f;
            for (int j = 0; j < NV; ++j) { md += M[i * NV + j] * dir[j]; mr += M[i * NV + j] * (a[j] - a0[j]); }
#endif
            dMd += dir[i] * md; dMr += dir[i] * mr;
        }
        dMd = lsum(dMd); dMr = lsum(dMr);
        // safeguarded Newton on the slope s(alpha) = dMr + alpha dMd + rows' slope
        float3 r0 = eval_rows(sc, 0.0f, nr, nc, false, lane), r = r0;
        float s0 = dMr + r0.y, lo = 0.0f, hi = -1.0f, alpha = 0.0f, s = s0, c = dMd + r0.z;
        for (int k = 0; k < LS_ITERS; ++k) {
            float next = c > 0.0f ? alpha - s / c : -1.0f;
            if (hi > 0.0f && !(next > lo && next < hi)) next = 0.5f * (lo + hi);
            else if (hi < 0.0f && !(next > lo)) next = lo > 0.0f ? 2.0f * lo : 1.0f;
            alpha = next;
            r = eval_rows(sc, alpha, nr, nc, true, lane);   // the last one is at the accepted step
            s = dMr + alpha * dMd + r.y; c = dMd + r.z;
            if (s < 0.0f) lo = alpha; else hi = alpha;
            if (fabs(s) <= 1e-5f * fabs(s0)) break;
        }
        float step = 0.0f, amax = 0.0f;
        for (int i = lane; i < NV; i += LANES) { a[i] += alpha * dir[i]; step = max(step, fabs(alpha * dir[i])); amax = max(amax, fabs(a[i])); }
        for (int r = lane; r < nr; r += LANES) sc[SC_JA + r] += alpha * sc[SC_JD + r];
        step = lmax(step); amax = lmax(amax);
        SYNC();
        if (step <= 1e-7f * max(1.0f, amax)) { ++it; break; }
    }
#if !RS_FUSED_SOLVE
    if (converged) {
        for (int i = lane; i < NV; i += LANES) g[i] = w[TW_TMP + i];   // J' f from the test above
        SYNC();
        return it;
    }
    jtmul(J, sc + SC_FORCE, g, nr, lane);   // the forces of the last step's line search
#endif
    return it;
}
