// Smooth dynamics of the float32 step (golden: brazen/dynamics.py and step.forward): RNEA bias with MuJoCo's dof-velocity terms,
// gravity compensation, joint springs and damping, actuators on joints and fixed tendons, and the
// implicitfast velocity derivative qDeriv on M's sparsity pattern (D_RELATED; Euler: damping only).
// Work is distributed over links, vector components and degrees of freedom.

inline void cross_motion(thread const float *a, thread const float *b, thread float *o) {
    float3 aw = float3(a[0], a[1], a[2]), av = float3(a[3], a[4], a[5]), bw = float3(b[0], b[1], b[2]), bv = float3(b[3], b[4], b[5]);
    float3 x = cross(aw, bw), y = cross(aw, bv) + cross(av, bw);
    o[0] = x.x; o[1] = x.y; o[2] = x.z; o[3] = y.x; o[4] = y.y; o[5] = y.z;
}

// qfrc_bias by RNEA (qacc = 0, gravity) with mj_comVel's dof-velocity terms, and gravity
// compensation; smooth <- gravcomp - bias. Link velocities and gravity-free velocity-product
// accelerations stay in SC_V / SC_ACC (connect rows need them).
inline void bias_force(const RS_DYN float *inertia, RS_DYN float *forces, device float *sc, const device float *qd, TG float *w, uint lane) {
    const device float *S = sc + SC_S;
    // During the forward pass the force slots hold acceleration and velocity.
    // Preserve the parent's gravity subtraction and addition in float32.
    for (int lv = 0; lv < LV_N; ++lv) {
        for (int x = LV_START[lv] + int(lane); x < LV_START[lv + 1]; x += LANES) {
            int k = LV_LINK[x];
            int j = L_PARENT[k], d = L_DADR[k], n = L_DNUM[k];
            float v[6], acc[6] = {0, 0, 0, -GX, -GY, -GZ};
            for (int a = 0; a < 6; ++a) v[a] = j >= 0 ? forces[12 * j + 6 + a] : 0.0f;
            if (j >= 0) {
                for (int a = 0; a < 3; ++a) acc[a] = forces[12 * j + a];
                acc[3] = (forces[12 * j + 3] + GX) - GX;
                acc[4] = (forces[12 * j + 4] + GY) - GY;
                acc[5] = (forces[12 * j + 5] + GZ) - GZ;
            }
            bool free_ = L_JTYPE[k] == J_FREE, rot3 = free_;   // rot3: three rotations that all see the velocity before them
#if HAS_BALL
            rot3 = rot3 || L_JTYPE[k] == J_BALL;
#endif
            if (free_) for (int i = d; i < d + 3; ++i) for (int a = 0; a < 6; ++a) v[a] += S[6 * i + a] * qd[i];
            for (int i = d + (free_ ? 3 : 0); d >= 0 && i < d + n; ++i) {
                float s[6], cd[6];
                for (int a = 0; a < 6; ++a) s[a] = S[6 * i + a];
                cross_motion(v, s, cd);
                if (!rot3) for (int a = 0; a < 6; ++a) v[a] += s[a] * qd[i];
                for (int a = 0; a < 6; ++a) acc[a] += cd[a] * qd[i];
            }
            if (rot3) for (int i = d + n - 3; i < d + n; ++i) for (int a = 0; a < 6; ++a) v[a] += S[6 * i + a] * qd[i];
            for (int a = 0; a < 6; ++a) {
                forces[12 * k + 6 + a] = v[a];
                forces[12 * k + a] = acc[a];
            }
            for (int a = 0; a < 3; ++a) sc[SC_ACC + 6 * k + a] = acc[a];
            sc[SC_ACC + 6 * k + 3] = acc[3] + GX; sc[SC_ACC + 6 * k + 4] = acc[4] + GY; sc[SC_ACC + 6 * k + 5] = acc[5] + GZ;
        }
        SYNC();
    }
    // Once the forward recursion is complete, all links can evaluate their
    // inertial and velocity-product forces in parallel.
    for (int k = lane; k < NL; k += LANES) {
        float v[6], acc[6];
        for (int a = 0; a < 6; ++a) {
            v[a] = forces[12 * k + 6 + a];
            sc[SC_V + 6 * k + a] = v[a];
            acc[a] = forces[12 * k + a];
        }
        float ma[6], mv[6];
        sp_momentum(inertia + 13 * k, acc, ma);
        sp_momentum(inertia + 13 * k, v, mv);
        float3 vw = float3(v[0], v[1], v[2]), vv = float3(v[3], v[4], v[5]);
        float3 fw = float3(mv[0], mv[1], mv[2]), fv = float3(mv[3], mv[4], mv[5]);
        float3 cw = cross(vw, fw) + cross(vv, fv), cv = cross(vw, fv);
        RS_DYN float *f = forces + 12 * k;
        f[0] = ma[0] + cw.x; f[1] = ma[1] + cw.y; f[2] = ma[2] + cw.z;
        f[3] = ma[3] + cv.x; f[4] = ma[4] + cv.y; f[5] = ma[5] + cv.z;
        float Rk[9];
        for (int i = 0; i < 9; ++i) Rk[i] = sc[SC_R + 9 * k + i];
        float3 grav = float3(GX, GY, GZ), mom = ld3(sc + SC_P + 3 * k) * L_GCMASS[k] + m3v(Rk, lc3(L_GCMOM + 3 * k));
        float3 t = cross(mom, -grav), fl = -grav * L_GCMASS[k];
        f[6] = t.x; f[7] = t.y; f[8] = t.z; f[9] = fl.x; f[10] = fl.y; f[11] = fl.z;
    }
    SYNC();
    gather_children<12, false>(forces, forces, lane);
    for (int i = lane; i < NV; i += LANES) {
        const RS_DYN float *f = forces + 12 * D_LINK[i];
        float b = 0.0f, c = 0.0f;
        for (int a = 0; a < 6; ++a) { b += S[6 * i + a] * f[a]; c += S[6 * i + a] * f[6 + a]; }
        w[TW_BIAS + i] = b;
        w[TW_SMOOTH + i] = c - b;
    }
    SYNC();
}

#if HAS_BALL
// component c of a ball joint's spring torque (mj_springdamper): -stiffness subQuat(q, springref)
inline float ball_spring(const device float *q, int k, int c) {
    int a = L_QADR[k];
    float n = 1.0f / sqrt(q[a] * q[a] + q[a + 1] * q[a + 1] + q[a + 2] * q[a + 2] + q[a + 3] * q[a + 3]);
    constant float *r = L_SPRINGQ + 4 * k;
    float4 aa = quat_axis_angle(qmul(float4(r[0], -r[1], -r[2], -r[3]), float4(q[a] * n, q[a + 1] * n, q[a + 2] * n, q[a + 3] * n)));
    return -L_STIFF[k] * aa.w * (c == 0 ? aa.x : (c == 1 ? aa.y : aa.z));
}
#endif

inline void applied_wrenches(const device float *sc, const device float *st, TG float *w, uint lane) {
    // applied wrenches (xfrc_applied): qfrc_i += S_i . (torque + p x force; force) over the links dof i moves
#if LANES > 1
    uint active = 0;
    for (int a = lane; a < 6 * NL; a += LANES) active |= uint(st[ST_XFRC + a] != 0.0f);
    if (!lor(active)) return;
#endif
    for (int i = lane; i < NV; i += LANES) {
        float s = 0.0f;
        for (int k = 0; k < NL; ++k) {
            if (!has_dof(link_mask(k), i)) continue;
            const device float *x = st + ST_XFRC + 6 * k;
            float3 f = ld3(x), t = ld3(x + 3) + cross(ld3(sc + SC_P + 3 * k), f);
            s += dot(ld3(sc + SC_S + 6 * i), t) + dot(ld3(sc + SC_S + 6 * i + 3), f);
        }
        w[TW_SMOOTH + i] += s;
    }
}

// Springs, damping, actuators (affine bias, force and joint actuator-force clamps) and qDeriv.
inline void passive_actuation(device float *sc, const device float *st, TG float *w, uint lane) {
    const device float *q = st + ST_Q, *qd = st + ST_QD, *ctrl = st + ST_CTRL;
#if NU <= 32 || (WIDE && NU <= NV * NV)
#define RS_LANE_ACTUATORS 1   // actuator forces in scratch that is free until the mass solve
#define RS_REG_FORCE (RS_LOCAL && NT == 0 && !FL_NPAIR)
#if RS_REG_FORCE
    float afrc = 0.0f;
#else
    TG float *afrc = w + (NU <= 32 ? TW_SCALAR : TW_L);
#endif
    for (int u = lane; u < NU; u += LANES) {
#else
    if (lane == 0) {
        float qa[NV];
        for (int i = 0; i < NV; ++i) qa[i] = 0.0f;
        for (int u = 0; u < NU; ++u) {
#endif
#if NT == 0   // every actuator drives one dof: no moment arms
            int k = A_TARGET[u];
            float len = A_GEAR[u] * q[L_QADR[k]], vel = A_GEAR[u] * qd[L_DADR[k]];
#else
            device float *mom = sc + SC_MOM + u * NV;
            for (int i = 0; i < NV; ++i) mom[i] = 0.0f;
            float len = 0.0f;
            if (A_TRN[u] == 0) {
                int k = A_TARGET[u];
                mom[L_DADR[k]] = A_GEAR[u];
                len = A_GEAR[u] * q[L_QADR[k]];
            } else {
                int t = A_TARGET[u];
                float s = 0.0f;
                for (int x = T_ADR[t]; x < T_ADR[t] + T_NUM[t]; ++x) { mom[W_DOF[x]] += A_GEAR[u] * W_COEF[x]; s += W_COEF[x] * q[W_QADR[x]]; }
                len = A_GEAR[u] * s;
            }
            float vel = 0.0f;
            for (int i = 0; i < NV; ++i) vel += mom[i] * qd[i];
#endif
            float c = A_CTRLLIM[u] ? clamp(ctrl[u], A_CTRLRANGE[2 * u], A_CTRLRANGE[2 * u + 1]) : ctrl[u];
            const device float *bias = st + ST_BIAS + 3 * u;
            float frc = st[ST_GAIN + u] * c + bias[0] + bias[1] * len + bias[2] * vel;
            float lo = A_FORCERANGE[2 * u], hi = A_FORCERANGE[2 * u + 1];
            bool clamped = false;
            if (A_FORCELIM[u]) { frc = clamp(frc, lo, hi); clamped = frc <= lo || frc >= hi; }
#if FL_NENV   // spec envelope: max |force| linear in the joint angle on a uniform grid (brazen/force_limits.py)
            if (A_ENV[u] >= 0) {
                int e = A_ENV[u];
                float t = clamp((q[L_QADR[A_TARGET[u]]] - ENV_Q0[e]) / ENV_DQ[e], 0.0f, float(ENV_N[e] - 1));
                int i = min(int(t), ENV_N[e] - 2), x = ENV_ADR[e] + i;
                float lim = ENV_F[x] + (t - float(i)) * (ENV_F[x + 1] - ENV_F[x]);
                if (fabs(frc) >= lim) { frc = clamp(frc, -lim, lim); clamped = true; }
            }
#endif
#if !RS_LOCAL
            sc[SC_DF + u] = clamped ? 0.0f : bias[2];
#endif
#if RS_LANE_ACTUATORS
#if RS_REG_FORCE
            afrc = frc;
#else
            afrc[u] = frc;
#endif
    }
    SYNC();
#if FL_NPAIR   // differential pairs: |force_a - force_b| <= limit (Spot's SH1/EL0)
    for (int p = lane; p < FL_NPAIR; p += LANES) {
        int a = FL_PAIR_A[p], b = FL_PAIR_B[p];
        float d = afrc[a] - afrc[b], l = FL_PAIR_L[p];
        if (fabs(d) >= l) { afrc[a] = afrc[b] + clamp(d, -l, l); sc[SC_DF + a] = 0.0f; }
    }
    SYNC();
#endif
    for (int i = lane; i < (RS_REG_FORCE ? LANES : NV); i += LANES) {
        float qa = 0.0f;
#if RS_REG_FORCE
        // Every actuator lane must participate, even when NU exceeds NV.
        UNROLL_FULL for (int u = 0; u < NU; ++u) {
            float f = simd_shuffle(afrc, ushort(u));
            if (i == L_DADR[A_TARGET[u]]) qa += A_GEAR[u] * f;
        }
        if (i >= NV) break;
#elif NT == 0
        UNROLL_FULL for (int u = 0; u < NU; ++u)
            if (i == L_DADR[A_TARGET[u]]) qa += A_GEAR[u] * afrc[u];
#else
        for (int u = 0; u < NU; ++u) qa += sc[SC_MOM + u * NV + i] * afrc[u];
#endif
        int k = D_LINK[i];
        bool own = i == L_DADR[k];   // the link's first dof: its joint's actuator-force clamp and spring
        if (own && L_ACTFRC[k]) {
            qa = clamp(qa, L_ACTFRCRANGE[2 * k], L_ACTFRCRANGE[2 * k + 1]);
            if (qa <= L_ACTFRCRANGE[2 * k] || qa >= L_ACTFRCRANGE[2 * k + 1])   // saturated joint: no actuator derivative
                for (int u = 0; u < NU; ++u) if (A_TRN[u] == 0 && A_TARGET[u] == k) sc[SC_DF + u] = 0.0f;
        }
        float s = qa - D_DAMPING[i] * qd[i];
#if HAS_BALL
        if (L_JTYPE[k] == J_BALL) s += ball_spring(q, k, i - L_DADR[k]);
        else
#endif
        if (own && L_JTYPE[k] != J_FREE && L_QADR[k] >= 0) s -= L_STIFF[k] * (q[L_QADR[k]] - L_SPRINGREF[k]);
        w[TW_SMOOTH + i] += s;
    }
#else
#if NT == 0
            qa[L_DADR[A_TARGET[u]]] += A_GEAR[u] * frc;
#else
            for (int i = 0; i < NV; ++i) qa[i] += mom[i] * frc;
#endif
        }
        for (int k = 0; k < NL; ++k) {
            if (!L_ACTFRC[k]) continue;
            float lo = L_ACTFRCRANGE[2 * k], hi = L_ACTFRCRANGE[2 * k + 1], v = clamp(qa[L_DADR[k]], lo, hi);
            qa[L_DADR[k]] = v;
            if (v <= lo || v >= hi)   // saturated joint: no actuator derivative
                for (int u = 0; u < NU; ++u) if (A_TRN[u] == 0 && A_TARGET[u] == k) sc[SC_DF + u] = 0.0f;
        }
        for (int i = 0; i < NV; ++i) w[TW_SMOOTH + i] += qa[i] - D_DAMPING[i] * qd[i];
        for (int k = 0; k < NL; ++k)
#if HAS_BALL
            if (L_JTYPE[k] == J_BALL) for (int c = 0; c < 3; ++c) w[TW_SMOOTH + L_DADR[k] + c] += ball_spring(q, k, c);
            else
#endif
            if (L_JTYPE[k] != J_FREE && L_QADR[k] >= 0) w[TW_SMOOTH + L_DADR[k]] -= L_STIFF[k] * (q[L_QADR[k]] - L_SPRINGREF[k]);
    }
#endif
    SYNC();
    applied_wrenches(sc, st, w, lane);
    SYNC();
#if LANES == 1 || !EULER || (EULERDAMP && HAS_DAMPING) || NOSLIP_IT > 0
    for (int e = lane; e < NV * NV; e += LANES) {
        int i = e / NV, j = e % NV;
        float v = i == j && (!EULER || EULERDAMP) ? -D_DAMPING[i] : 0.0f;   // mjDSBL_EULERDAMP: no implicit part
#if NT == 0
        if (!EULER && i == j)   // Euler: implicit in dof damping only (mj_EulerSkip)
            for (int u = 0; u < NU; ++u) if (i == L_DADR[A_TARGET[u]]) v += A_GEAR[u] * sc[SC_DF + u] * A_GEAR[u];
#else
        if (!EULER && D_RELATED[e])
            for (int u = 0; u < NU; ++u) v += sc[SC_MOM + u * NV + i] * sc[SC_DF + u] * sc[SC_MOM + u * NV + j];
#endif
        sc[SC_QDER + e] = D_RELATED[e] ? v : 0.0f;
    }
    SYNC();
#endif
}
