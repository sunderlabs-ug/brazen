// implicitfast integration of the float32 step (golden: brazen/step.step, midpoint.py; the
// midpoint rule is ported from MuJoCo 3.10.0 engine_forward.c mj_midpoint / midpointNewton,
// Copyright 2021 DeepMind Technologies Limited, Apache License 2.0,
// http://www.apache.org/licenses/LICENSE-2.0; modified: float32, Metal).

inline float4 qmul(float4 a, float4 b) {
    return float4(a.x * b.x - a.y * b.y - a.z * b.z - a.w * b.w, a.x * b.y + a.y * b.x + a.z * b.w - a.w * b.z,
                  a.x * b.z - a.y * b.w + a.z * b.x + a.w * b.y, a.x * b.w + a.y * b.z - a.z * b.y + a.w * b.x);
}
inline float4 qneg(float4 q) { return float4(q.x, -q.y, -q.z, -q.w); }
inline float3 qrot(float3 v, float4 q) {   // mji_rotVecQuat, quaternion (w, x, y, z) in .xyzw
    float3 u = float3(q.y, q.z, q.w);
    float3 t = q.x * v + cross(u, v);
    return v + 2.0f * cross(u, t);
}
inline float4 axis_quat(float3 axis, float angle) {
    if (angle == 0.0f) return float4(1.0f, 0.0f, 0.0f, 0.0f);
    float s = sin(angle * 0.5f);
    return float4(cos(angle * 0.5f), axis.x * s, axis.y * s, axis.z * s);
}

inline float3 midpoint_newton(float3 I, float3 w, float3 tau, float h) {
    float i2h = 2.0f / h;
    float3 dI = float3(I.z - I.y, I.x - I.z, I.y - I.x), i2hI = i2h * I, wm = w;
    for (int it = 0; it < 100; ++it) {
        float3 Iw = I * wm, f = i2hI * (wm - w) + cross(wm, Iw) - tau;
        float fn = length(f);
        if (fn < 1e-6f * (1.0f + i2h * length(Iw))) break;
        float J[9] = {i2hI.x, wm.z * dI.x, wm.y * dI.x, wm.z * dI.y, i2hI.y, wm.x * dI.y, wm.y * dI.z, wm.x * dI.z, i2hI.z};
        float Mx[3][4] = {{J[0], J[1], J[2], -f.x}, {J[3], J[4], J[5], -f.y}, {J[6], J[7], J[8], -f.z}};
        for (int i = 0; i < 3; ++i) {
            float piv = Mx[i][i];
            for (int j = i; j < 4; ++j) Mx[i][j] /= piv;
            for (int k = 0; k < 3; ++k) if (k != i) { float fac = Mx[k][i]; for (int j = i; j < 4; ++j) Mx[k][j] -= fac * Mx[i][j]; }
        }
        float3 delta = float3(Mx[0][3], Mx[1][3], Mx[2][3]);
        float step = 1.0f;
        for (int ls = 0; ls < 20; ++ls) {
            float3 wt = wm + step * delta, ft = i2hI * (wt - w) + cross(wt, I * wt) - tau;
            if (length(ft) < fn) { wm = wt; break; }
            step *= 0.5f;
        }
    }
    return wm;
}

// mj_midpoint for free link k: next velocity (linear world, angular body) into vn, given the old
// velocity v6 and external force f6 (qfrc + qfrc_bias); returns the midpoint angular velocity
// (body) in wmid.
inline void mj_midpoint(int k, float4 xquat, thread const float *v6, thread const float *f6, thread float *vn) {
    float4 iq = float4(FB_IQUAT[4 * k], FB_IQUAT[4 * k + 1], FB_IQUAT[4 * k + 2], FB_IQUAT[4 * k + 3]), iqn = qneg(iq);
    float3 I = lc3(FB_INERTIA + 3 * k), ipos = lc3(FB_IPOS + 3 * k);
    float3 w = qrot(float3(v6[3], v6[4], v6[5]), iqn), tau = qrot(float3(f6[3], f6[4], f6[5]), iqn);
    bool aligned = ipos.x == 0.0f && ipos.y == 0.0f && ipos.z == 0.0f;
    float4 x2i = qmul(iqn, qneg(xquat));
    float3 force = qrot(float3(f6[0], f6[1], f6[2]), x2i), rcom = qrot(ipos, iqn);
    float3 tcom = aligned ? tau : tau - cross(rcom, force);
    float3 wm = midpoint_newton(I, w, tcom, DT);
    float3 wnew = qrot(2.0f * wm - w, iq), wmb = qrot(wm, iq);
    vn[3] = wnew.x; vn[4] = wnew.y; vn[5] = wnew.z;
    if (aligned) return;
    float3 v = qrot(float3(v6[0], v6[1], v6[2]), x2i), vcom = v + cross(w, rcom);
    float i2h = 2.0f / DT, mass = FB_MASS[k];
    float3 b = force / mass + i2h * vcom;
    if (FB_GRAVITY != 0.0f) b += qrot(float3(GX, GY, GZ), x2i);
    float denom = i2h * i2h + dot(wm, wm);
    float3 vcm = (i2h * b + (dot(wm, b) / i2h) * wm - cross(wm, b)) / denom;
    float3 vnew = 2.0f * (vcm - cross(wm, rcom)) - v;
    float wn = length(wmb);
    float3 axis = wn < 1e-15f ? float3(1.0f, 0.0f, 0.0f) : wmb / wn;
    float4 xn = qmul(xquat, axis_quat(axis, DT * wn));
    float3 vw = qrot(qrot(vnew, iq), xn);
    vn[0] = vw.x; vn[1] = vw.y; vn[2] = vw.z;
}

// qacc = (M - dt qDeriv)^-1 (smooth + J' f), formed as a + (M - dt qDeriv)^-1 (dt qDeriv a +
// J' df) from Newton's a (M a = smooth + J' f_newton) and noslip's change df (TW_GRAD): the
// direct form cancels in float32 for a small part's rotational inertia (1e-7 kg m^2 next to an
// arm's 1), where it put 4e-3 rad/s of noise per step into the spin of a held peg.
// Then midpoint for unconstrained free bodies (a lane each), and qvel and qpos advance
// (positions with the midpoint velocity).
inline bool integrate(device float *sc, const device float *J, device float *st, TG float *w, int nr, uint lane) {
    TG float *H = w + TW_L, *rhs = w + TW_TMP;
    const TG float *a = w + TW_QACC;
    for (int e = lane; e < NV * NV; e += LANES) H[e] = w[TW_M + e] - DT * sc[SC_QDER + e];
    for (int i = lane; i < NV; i += LANES) {
        float s = 0.0f;
        for (int j = 0; j < NV; ++j) s += sc[SC_QDER + i * NV + j] * a[j];
        rhs[i] = DT * s + w[TW_GRAD + i];
    }
    SYNC();
    if (!chol_factor(H, w + TW_SCALAR, lane)) return false;
    chol_solve(w + TW_L, rhs, lane);
    device float *q = st + ST_Q, *qd = st + ST_QD;
    TG float *vnew = w + TW_DIR, *vmid = w + TW_COL;
    for (int i = lane; i < NV; i += LANES) { vnew[i] = qd[i] + DT * (rhs[i] + a[i]); vmid[i] = vnew[i]; }
    SYNC();
    for (int k = lane; k < NL; k += LANES) {
        if (!L_MIDPOINT[k]) continue;
        int d = L_DADR[k], qa = L_QADR[k];
        bool constrained = false;
        for (int r = 0; r < nr && !constrained; ++r)
            for (int i = d; i < d + 6; ++i) constrained = constrained || J[r * NV + i] != 0.0f;
        if (constrained) continue;
        float n = 1.0f / sqrt(q[qa + 3] * q[qa + 3] + q[qa + 4] * q[qa + 4] + q[qa + 5] * q[qa + 5] + q[qa + 6] * q[qa + 6]);
        float4 xq = float4(q[qa + 3] * n, q[qa + 4] * n, q[qa + 5] * n, q[qa + 6] * n);
        float v6[6], f6[6], vn[6];
        for (int i = 0; i < 6; ++i) { v6[i] = qd[d + i]; f6[i] = w[TW_SMOOTH + d + i] + w[TW_BIAS + d + i]; }   // no rows: J' f = 0
        mj_midpoint(k, xq, v6, f6, vn);
        bool aligned = FB_IPOS[3 * k] == 0.0f && FB_IPOS[3 * k + 1] == 0.0f && FB_IPOS[3 * k + 2] == 0.0f;
        for (int i = aligned ? 3 : 0; i < 6; ++i) { vmid[d + i] = 0.5f * (vn[i] + qd[d + i]); vnew[d + i] = vn[i]; }
    }
    SYNC();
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
        } else {
            q[qa] += DT * vmid[d];
        }
    }
    SYNC();
    for (int i = lane; i < NV; i += LANES) qd[i] = vnew[i];
    SYNC();
    return true;
}
