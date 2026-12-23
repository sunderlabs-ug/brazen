// Newton iteration (golden: brazen/newton.solve) of the float32 step: the direction from the
// Hessian with the cone blocks (newton_direction), and a safeguarded 1-D Newton line
// search on the cost along it (the cost is convex and piecewise quadratic in the step length,
// so a few slope/curvature evaluations replace bisection).
#ifndef NEWTON_ITERS      // RigidSim(model_iterations=True): min(50, the model's opt.iterations)
#define NEWTON_ITERS 50   // float32 converges in < 15 on the tasks
#endif
#ifndef LS_ITERS          // RigidSim(model_iterations=True): min(20, the model's opt.ls_iterations)
#define LS_ITERS 20       // safeguarded Newton on the slope: a few evaluations in practice
#endif

#if defined(__METAL_VERSION__)
#define RS_DEFER_HESSIAN 1
#endif

// Project both candidates and collect the constrained trees in a single pass
// over J. Unconstrained trees never contribute to these residuals.
template <typename Jacobian>
inline void warmstart(device float *sc, Jacobian J, TG float *w, const device float *warm, int nr, int nc, uint lane) {
    const TG float *a0 = w + TW_A0;
    dmask used = {};
    float gauss = 0.0f;
    for (int r = lane; r < nr; r += LANES) {
        float x = 0.0f, y = 0.0f;
        UNROLL_FULL for (int i = 0; i < NV; ++i) {
            float j = J[r * NV + i];
            x += j * warm[i];
            y += j * a0[i];
            if (j != 0.0f) used = merge_mask(used, DBIT(i));
        }
        sc[SC_JA + r] = x - sc[SC_AREF + r];
        sc[SC_JD + r] = y - sc[SC_AREF + r];
    }
    for (int i = lane; i < NV; i += LANES) {
        float s = 0.0f;
        for (int j = 0; j < NV; ++j) s += w[TW_M + i * NV + j] * (warm[j] - a0[j]);
        gauss += 0.5f * s * (warm[i] - a0[i]);
    }
    used = dor(used);
    SYNC();
    float cw = eval_rows(sc, 0.0f, nr, nc, false, lane).x;
    float cs = eval_rows(sc, 0.0f, nr, nc, false, lane, SC_JD).x;
    bool smooth = cw + lsum(gauss) > cs;
    for (int i = lane; i < NV; i += LANES) {
        bool island = false;
        for (int j = 0; j < NV; ++j) island = island || (has_dof(used, j) && D_TREE[j] == D_TREE[i]);
        w[TW_QACC + i] = smooth || (ISLANDS && nr > 0 && !island) ? a0[i] : warm[i];
    }
    SYNC();
    for (int r = lane; r < nr; r += LANES) {
        if (smooth) sc[SC_JA + r] = sc[SC_JD + r];
        sc[SC_JD + r] = 0.0f;
    }
    SYNC();
}

// Solve (D H D) y = -D g, d = D y when the diagonal spans more than five decades.
// TW_L still holds chol(M) on narrow Metal, so keep the scaled Newton factor in registers.
inline bool newton_direction(TG float *w, thread float *h, uint lane) {
#if defined(__METAL_VERSION__) && !WIDE
    float diag = 0.0f;
    UNROLL_FULL for (int i = 0; i < NV; ++i) if (lane == i) diag = h[i];
    float smallest = simd_min(lane < NV ? diag : FLT_MAX);
    if (!(smallest > 0.0f)) return false;
    bool scale = simd_max(diag) > 1e5f * smallest;
    float d = 1.0f;
    if (scale) {
        d = lane < NV ? rsqrt(diag) : 1.0f;
        UNROLL_FULL for (int i = 0; i < NV; ++i) h[i] *= d * simd_shuffle(d, ushort(i));
    }
    float x = lane < NV ? -w[TW_GRAD + lane] * d : 0.0f;
    if (!factor_solve<true>(h, w + TW_L, w + TW_DIR, x, lane)) return false;
    if (scale && lane < NV) w[TW_DIR + lane] *= d;
#else
    TG float *H = w + TW_L, *d = w + TW_U;
    float lo = 1e30f, hi = 0.0f;
    for (int i = lane; i < NV; i += LANES) {
        float v = H[i * NV + i];
        lo = min(lo, v); hi = max(hi, v);
    }
    lo = -lmax(-lo); hi = lmax(hi);
    if (!(lo > 0.0f)) return false;
    bool scale = hi > 1e5f * lo;
    for (int i = lane; i < NV; i += LANES) {
        d[i] = scale ? 1.0f / sqrt(H[i * NV + i]) : 1.0f;
        w[TW_DIR + i] = -w[TW_GRAD + i] * d[i];
    }
    SYNC();
    if (scale) {
        for (int k = lane; k < NV * NV; k += LANES) H[k] *= d[k / NV] * d[k % NV];
        SYNC();
    }
    if (!chol_factor(H, w + TW_SCALAR, lane)) return false;
    chol_solve(H, w + TW_DIR, lane);
    if (scale) for (int i = lane; i < NV; i += LANES) w[TW_DIR + i] *= d[i];
#endif
    SYNC();
    return true;
}

// Solves for qacc (TW_QACC) and row forces (SC_FORCE) from the warmstart; returns Newton
// iterations, -1 when a Hessian is not positive definite, -2 when the gradient is not finite. Leaves qfrc_constraint = J' f in TW_GRAD.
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
    // forces and Hessian weights always describe the current iterate.
    eval_rows(sc, 0.0f, nr, nc, true, lane);
    SYNC();
    bool small_step = false;
    for (; it <= NEWTON_ITERS; ++it) {
        if (it > 0 && (it & 3) == 0) {
            jmul(sc, J, a, sc + SC_JA, nr, true, lane);
            eval_rows(sc, 0.0f, nr, nc, true, lane);
            SYNC();
        }
#if RS_DEFER_HESSIAN && WIDE
        WideRows h;
#else
        float h[NV];
#endif
#if RS_DEFER_HESSIAN
        // At convergence only the gradient is needed. Avoid rebuilding the dense Hessian.
#if RS_LOCAL
        float jf = lane < NV ? jt_column(J, sc + SC_FORCE, nr, lane) : 0.0f;
#else
        jtmul(J, sc + SC_FORCE, w + TW_TMP, nr, lane);
#endif
#else
        hessian_grad(sc, J, w, nr, nc, lane, h);
#endif
        float gmax = 0.0f;
#if RS_DEFER_HESSIAN
        float residual[OWN];
#endif
        for (int i = lane; i < NV; i += LANES) {
            float s = 0.0f;
            for (int j = 0; j < NV; ++j) s += M[i * NV + j] * (a[j] - a0[j]);
#if RS_DEFER_HESSIAN
            residual[i / LANES] = s;
#endif
#if RS_LOCAL
            g[i] = s - jf;
#else
            g[i] = s - w[TW_TMP + i];
#endif
            gmax = max(gmax, isfinite(g[i]) ? fabs(g[i]) : INFINITY);   // max() would drop a NaN
        }
        gmax = lmax(gmax);
        SYNC();
        if (gmax == INFINITY) return -2;
        if (gmax < 1e-6f * scale) { converged = true; break; }
        // Test the accepted iterate even when the step was below float precision
        // or used the last allowed direction. Never count a new direction here.
        if (small_step || it == NEWTON_ITERS) break;
#if RS_DEFER_HESSIAN
#if WIDE
        wide_hessian(sc, J, w, nr, nc, h, lane);
        if (!wide_direction(w, h, lane)) return -1;
#else
        hessian_column_lanes(sc, J, w, nr, nc, lane, h);
#endif
#endif
#if !RS_DEFER_HESSIAN || !WIDE
        if (!newton_direction(w, h, lane)) return -1;
#endif
        jmul(sc, J, dir, sc + SC_JD, nr, false, lane);
        float dMr = 0.0f, dMd = 0.0f;
        for (int i = lane; i < NV; i += LANES) {
#if RS_DEFER_HESSIAN
            float md = 0.0f, mr = residual[i / LANES];   // already evaluated M (a - a0) above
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
        if (!(s0 < 0.0f)) break;   // keep the current iterate and report non-convergence
        for (int k = 0; k < LS_ITERS; ++k) {
            float next = c > 0.0f ? alpha - s / c : -1.0f;
            if (hi > 0.0f && !(next > lo && next < hi)) next = 0.5f * (lo + hi);
            else if (hi < 0.0f && !(next > lo)) next = lo > 0.0f ? 2.0f * lo : 1.0f;
            alpha = next;
            r = eval_rows(sc, alpha, nr, nc, false, lane);
            s = dMr + alpha * dMd + r.y; c = dMd + r.z;
            if (s < 0.0f) lo = alpha; else hi = alpha;
            if (fabs(s) <= 1e-5f * fabs(s0)) break;
        }
        // Every fourth step refreshes the exact residual and row weights at the
        // top of the next iteration, before even the final convergence check.
        if ((it & 3) != 3) eval_rows(sc, alpha, nr, nc, true, lane);
        SYNC();
        float step = 0.0f, amax = 0.0f;
        for (int i = lane; i < NV; i += LANES) { a[i] += alpha * dir[i]; step = max(step, fabs(alpha * dir[i])); amax = max(amax, fabs(a[i])); }
        for (int r = lane; r < nr; r += LANES) sc[SC_JA + r] += alpha * sc[SC_JD + r];
        step = lmax(step); amax = lmax(amax);
        SYNC();
        small_step = step <= 1e-7f * max(1.0f, amax);
    }
#if !RS_LOCAL
    if (converged) {
        for (int i = lane; i < NV; i += LANES) g[i] = w[TW_TMP + i];   // J' f from the test above
        SYNC();
        return it;
    }
    jtmul(J, sc + SC_FORCE, g, nr, lane);   // the forces of the last step's line search
#endif
    return it;
}
