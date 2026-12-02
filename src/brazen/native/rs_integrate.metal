// implicitfast integration of the float32 step (golden: brazen/step.step, gyro.py; the free-body
// gyroscopic block solve is ported from MuJoCo 4.0.1 engine_derivative.c mjd_freeMhat /
// mjd_freeBias_vel and engine_util_solve.c mju_factorLU6 / mju_solveLU6, Copyright 2021 DeepMind
// Technologies Limited, Apache License 2.0, http://www.apache.org/licenses/LICENSE-2.0; modified:
// float32, Metal, delta form).

// mjd_freeBias_vel for free link k (A += DT * B): C = -m [s]x K + [w]x Iw - [Iw w]x, rot = R' C R,
// lin = K R; Iw about the centre of mass and s = com - origin come from the link's spatial inertia
// at the env origin (SC_INER: m, m c, I about the origin; payload and per-env inertia included).
inline void add_free_bias(const device float *sc, int k, float3 wl, thread float *A) {
    const device float *X = sc + SC_INER + 13 * k;
    float m = X[0];
    float3 c = ld3(X + 1) / m, s = c - ld3(sc + SC_P + 3 * k);
    float R[9], Iw[9], cv[3] = {c.x, c.y, c.z};
    for (int i = 0; i < 9; ++i) R[i] = sc[SC_R + 9 * k + i];
    for (int r = 0; r < 3; ++r)
        for (int q = 0; q < 3; ++q) Iw[3 * r + q] = X[4 + 3 * r + q] - m * ((r == q ? dot(c, c) : 0.0f) - cv[r] * cv[q]);
    float3 w = m3v(R, wl), ws = cross(w, s);
    float3 Iww = float3(Iw[0] * w.x + Iw[1] * w.y + Iw[2] * w.z, Iw[3] * w.x + Iw[4] * w.y + Iw[5] * w.z,
                        Iw[6] * w.x + Iw[7] * w.y + Iw[8] * w.z);
    float wds = dot(w, s);
    float K[9] = {s.x * w.x - wds, s.x * w.y - ws.z, s.x * w.z + ws.y, s.y * w.x + ws.z, s.y * w.y - wds, s.y * w.z - ws.x,
                  s.z * w.x - ws.y, s.z * w.y + ws.x, s.z * w.z - wds};
    float C[9];
    for (int q = 0; q < 3; ++q) {
        float3 sk = cross(s, float3(K[q], K[3 + q], K[6 + q])), wi = cross(w, float3(Iw[q], Iw[3 + q], Iw[6 + q]));
        C[q] = -m * sk.x + wi.x + (q == 1 ? Iww.z : (q == 2 ? -Iww.y : 0.0f));
        C[3 + q] = -m * sk.y + wi.y + (q == 0 ? -Iww.z : (q == 2 ? Iww.x : 0.0f));
        C[6 + q] = -m * sk.z + wi.z + (q == 0 ? Iww.y : (q == 1 ? -Iww.x : 0.0f));
    }
    for (int r = 0; r < 3; ++r)
        for (int q = 0; q < 3; ++q) {
            float lin = 0.0f, rot = 0.0f;
            for (int a = 0; a < 3; ++a) {
                lin += K[3 * r + a] * R[3 * a + q];
                float cr = 0.0f;
                for (int b = 0; b < 3; ++b) cr += C[3 * a + b] * R[3 * b + q];
                rot += R[3 * a + r] * cr;
            }
            A[6 * r + 3 + q] += DT * (-m * lin);
            A[6 * (r + 3) + 3 + q] += DT * rot;
        }
}

// mju_factorLU6 + mju_solveLU6 in place on b; false when singular
inline bool solve_lu6(thread float *A, thread float *b) {
    int piv[6];
    for (int k = 0; k < 6; ++k) {
        piv[k] = k;
        int mr = k;
        for (int i = k + 1; i < 6; ++i) if (fabs(A[6 * i + k]) > fabs(A[6 * mr + k])) mr = i;
        if (fabs(A[6 * mr + k]) < 1e-15f) return false;
        if (mr != k) { piv[k] = mr; for (int j = 0; j < 6; ++j) { float x = A[6 * k + j]; A[6 * k + j] = A[6 * mr + j]; A[6 * mr + j] = x; } }
        float inv = 1.0f / A[6 * k + k];
        for (int i = k + 1; i < 6; ++i) { A[6 * i + k] *= inv; for (int j = k + 1; j < 6; ++j) A[6 * i + j] -= A[6 * i + k] * A[6 * k + j]; }
    }
    for (int i = 0; i < 6; ++i) {
        if (piv[i] != i) { float x = b[i]; b[i] = b[piv[i]]; b[piv[i]] = x; }
        for (int j = 0; j < i; ++j) b[i] -= A[6 * i + j] * b[j];
    }
    for (int i = 5; i >= 0; --i) { for (int j = i + 1; j < 6; ++j) b[i] -= A[6 * i + j] * b[j]; b[i] /= A[6 * i + i]; }
    return true;
}

// qacc = (M - dt qDeriv)^-1 (smooth + J' f), formed as a + (M - dt qDeriv)^-1 (dt qDeriv a +
// J' df) from Newton's a (M a = smooth + J' f_newton) and noslip's change df (TW_GRAD): the
// direct form cancels in float32 for a small part's rotational inertia (1e-7 kg m^2 next to an
// arm's 1), where it put 4e-3 rad/s of noise per step into the spin of a held peg.
// Standalone free bodies then re-solve their decoupled 6x6 block with the gyroscopic derivative
// (a lane each), in the same delta form: x = A^-1 (dt qDeriv a + J' df - dt B a), A = M - dt
// qDeriv + dt B. qvel and qpos advance (positions with the new velocity).
inline bool solve_velocity(device float *sc, const device float *qd, TG float *w, int nr, uint lane) {
    TG float *vnew = w + TW_DIR;
    const TG float *a = w + TW_QACC;
#if RS_TINY_NO_CONTACT
    // Undamped Euler with no active rows needs only the already solved smooth acceleration.
    if (nr == 0) {
        for (int i = lane; i < NV; i += LANES) vnew[i] = qd[i] + DT * a[i];
        return true;
    }
#endif
    TG float *H = w + TW_L, *rhs = w + TW_TMP;
    for (int e = lane; e < NV * NV; e += LANES) H[e] = w[TW_M + e] - DT * sc[SC_QDER + e];
    for (int i = lane; i < NV; i += LANES) {
        float s = 0.0f;
        for (int j = 0; j < NV; ++j) s += sc[SC_QDER + i * NV + j] * a[j];
        rhs[i] = DT * s + w[TW_GRAD + i];
    }
    SYNC();
    TG float *xfb = w + TW_COL, *own = w + TW_COL + NV;   // free-block accelerations and their mask
    for (int i = lane; i < NV; i += LANES) own[i] = 0.0f;
    SYNC();
#if !EULER
    for (int k = lane; k < NL; k += LANES) {
        if (!L_FREEGYRO[k]) continue;
        int d = L_DADR[k];
        float A[36], B[36], blk[6];
        for (int r = 0; r < 6; ++r)
            for (int c = 0; c < 6; ++c) {
                A[6 * r + c] = w[TW_M + (d + r) * NV + d + c] - DT * sc[SC_QDER + (d + r) * NV + d + c];
                B[6 * r + c] = 0.0f;
            }
        add_free_bias(sc, k, float3(qd[d + 3], qd[d + 4], qd[d + 5]), B);   // DT * B
        for (int r = 0; r < 6; ++r) {
            float ba = 0.0f;
            for (int c = 0; c < 6; ++c) { A[6 * r + c] += B[6 * r + c]; ba += B[6 * r + c] * a[d + c]; }
            blk[r] = rhs[d + r] - ba;
        }
        if (solve_lu6(A, blk))
            for (int r = 0; r < 6; ++r) { xfb[d + r] = blk[r]; own[d + r] = 1.0f; }
    }
    SYNC();
#endif
    if (!chol_factor(H, w + TW_SCALAR, lane)) return false;
    chol_solve(w + TW_L, rhs, lane);
    for (int i = lane; i < NV; i += LANES) vnew[i] = qd[i] + DT * ((own[i] != 0.0f ? xfb[i] : rhs[i]) + a[i]);
    return true;
}

inline bool integrate(device float *sc, const device float *J, device float *st, TG float *w, int nr, uint lane) {
    device float *q = st + ST_Q, *qd = st + ST_QD;
    if (!solve_velocity(sc, qd, w, nr, lane)) return false;
    SYNC();
    const TG float *vmid = w + TW_DIR;
    for (int k = lane; k < NL; k += LANES) {
        int qa = L_QADR[k], d = L_DADR[k];
        if (qa < 0) continue;
        if (L_JTYPE[k] == J_FREE) {
            for (int i = 0; i < 3; ++i) q[qa + i] += DT * vmid[d + i];
            float n = 1.0f / sqrt(q[qa + 3] * q[qa + 3] + q[qa + 4] * q[qa + 4] + q[qa + 5] * q[qa + 5] + q[qa + 6] * q[qa + 6]);
            float4 qq = float4(q[qa + 3] * n, q[qa + 4] * n, q[qa + 5] * n, q[qa + 6] * n);
            float3 om = float3(vmid[d + 3], vmid[d + 4], vmid[d + 5]);
            float wn = length(om);
            if (wn >= 1e-15f) qq = qmul(qq, axis_quat(om / wn, DT * wn));
            q[qa + 3] = qq.x; q[qa + 4] = qq.y; q[qa + 5] = qq.z; q[qa + 6] = qq.w;
#if HAS_BALL
        } else if (L_JTYPE[k] == J_BALL) {   // mju_quatIntegrate with the body-frame angular velocity
            float n = 1.0f / sqrt(q[qa] * q[qa] + q[qa + 1] * q[qa + 1] + q[qa + 2] * q[qa + 2] + q[qa + 3] * q[qa + 3]);
            float4 qq = float4(q[qa] * n, q[qa + 1] * n, q[qa + 2] * n, q[qa + 3] * n);
            float3 om = float3(vmid[d], vmid[d + 1], vmid[d + 2]);
            float wn = length(om);
            if (wn >= 1e-15f) qq = qmul(qq, axis_quat(om / wn, DT * wn));
            q[qa] = qq.x; q[qa + 1] = qq.y; q[qa + 2] = qq.z; q[qa + 3] = qq.w;
#endif
        } else {
            q[qa] += DT * vmid[d];
        }
    }
    SYNC();
    for (int i = lane; i < NV; i += LANES) qd[i] = vmid[i];
    SYNC();
    return true;
}
