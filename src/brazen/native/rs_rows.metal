// Constraint rows of the float32 step (golden: brazen/constraints.py, jacobian.py): equalities
// (connect 3 rows with dJ/dt qdot, joint 1 row), dof friction loss, joint limits (hinge and
// slide per side, ball cone), fixed tendon length limits and elliptic
// contacts from the collision pass, in MuJoCo's row order, with MuJoCo's impedance,
// invweight, regularizer and reference acceleration. J is row-major, with a second
// transposed copy for noslip. rs_contacts.metal builds the contact rows.
#define RS_MINIMP 0.0001f
#define RS_MAXIMP 0.9999f

// Only the opt-in sweep can emit positive distances for this zero-margin, zero-gap pair.
inline bool swept_contact(int pair, float dist) {
#ifdef RS_SWEEP_PAIR
    return pair == RS_SWEEP_PAIR && dist > 0.0f;
#else
    return false;
#endif
}

inline int last_dof(int link) {
    for (; link >= 0; link = L_PARENT[link])
        if (L_DNUM[link]) return L_DADR[link] + L_DNUM[link] - 1;
    return -1;
}

// translational (jp) and rotational (jr) Jacobian rows (3 x NV, row-major) of a point on link
inline void point_jac(const device float *sc, int link, float3 pt, thread float *jp, thread float *jr, float sign) {
    const device float *S = sc + SC_S;
    for (int i = last_dof(link); i >= 0; i = D_PARENT[i]) {
        float3 w = ld3(S + 6 * i), v = ld3(S + 6 * i + 3) + cross(w, pt);
        jp[i] += sign * v.x; jp[NV + i] += sign * v.y; jp[2 * NV + i] += sign * v.z;
        if (jr) { jr[i] += sign * w.x; jr[NV + i] += sign * w.y; jr[2 * NV + i] += sign * w.z; }
    }
}

// (k, b, imp, D) of one row (constraint._efc_row)
inline float4 row_params(constant float *solref, constant float *solimp, float pos_imp, float iw) {
    float tc = max(solref[0], 2.0f * DT);
    float dmin = clamp(solimp[0], RS_MINIMP, RS_MAXIMP), dmax = clamp(solimp[1], RS_MINIMP, RS_MAXIMP);
    float width = max(1e-15f, solimp[2]), mid = clamp(solimp[3], RS_MINIMP, RS_MAXIMP), power = max(1.0f, solimp[4]);
    float k = solref[0] > 0.0f ? 1.0f / (dmax * dmax * tc * tc * solref[1] * solref[1]) : -solref[0] / (dmax * dmax);
    float b = solref[1] > 0.0f ? 2.0f / (dmax * tc) : -solref[1] / dmax;
    float x = fabs(pos_imp) / width, imp;
    if (x > 1.0f) imp = dmax;
    else {
        float y = x < mid ? pow(x, power) / pow(mid, power - 1.0f) : 1.0f - pow(1.0f - x, power) / pow(1.0f - mid, power - 1.0f);
        imp = clamp(dmin + y * (dmax - dmin), dmin, dmax);
    }
    return float4(k, b, imp, 1.0f / max(iw * (1.0f - imp) / imp, 1e-15f));
}

// Friction and scalar joint limits have one signed unit entry. Write the
// Jacobian directly and project velocity without a temporary dense row.
template <typename Jacobian>
inline void add_row(device float *sc, Jacobian J, thread int &nr, thread const float *row, constant float *solref, constant float *solimp,
                    float pos_aref, float pos_imp, float iw, int kind, float fl, float extra, const device float *qd,
                    int dof = -1, float sign = 1.0f) {
    if (nr >= MAXROWS) { nr = MAXROWS + 1; return; }
    int r = nr++;
    float4 p = row_params(solref, solimp, pos_imp, iw);
    float jv = dof >= 0 ? sign * qd[dof] : 0.0f;
    for (int i = 0; i < NV; ++i) {
        float value = dof >= 0 ? (i == dof ? sign : 0.0f) : row[i];
        J[r * NV + i] = value;
        if (NOSLIP_IT > 0) J[NV * MAXROWS + i * MAXROWS + r] = value;
        if (dof < 0) jv += value * qd[i];
    }
    sc[SC_AREF + r] = -p.x * p.z * pos_aref - p.y * jv - extra;
    sc[SC_D + r] = p.w; sc[SC_KIND + r] = float(kind); sc[SC_FL + r] = fl;
}

inline float3 world_point(const device float *sc, int link, constant float *local) {
    if (link < 0) return lc3(local) - ld3(sc + SC_ORIGIN);
    float Rk[9];
    for (int i = 0; i < 9; ++i) Rk[i] = sc[SC_R + 9 * link + i];
    return ld3(sc + SC_P + 3 * link) + m3v(Rk, lc3(local));
}

inline float3 point_jdot(const device float *sc, int link, float3 pt) {
    if (link < 0) return float3(0.0f);
    float3 w = ld3(sc + SC_V + 6 * link), v = ld3(sc + SC_V + 6 * link + 3) + cross(w, pt);
    return ld3(sc + SC_ACC + 6 * link + 3) + cross(ld3(sc + SC_ACC + 6 * link), pt) + cross(w, v);
}

template <typename Jacobian>
inline void friction_row(device float *sc, Jacobian J, thread int &nr, const device float *st, int i) {
    add_row(sc, J, nr, nullptr, D_FSOLREF + 2 * i, D_FSOLIMP + 5 * i, 0.0f, 0.0f, D_INVWEIGHT[i],
            R_FRICTION, st[ST_FRIC + i], 0.0f, st + ST_QD, i);
}

template <typename Jacobian>
inline void scalar_limits(device float *sc, Jacobian J, thread int &nr, const device float *qd,
                          int k, float lo, float hi) {
    int d = L_DADR[k];
    for (int side = 0; side < 2; ++side) {
        float pos = side == 0 ? lo : hi;
        if (!(pos < 0.0f)) continue;
        add_row(sc, J, nr, nullptr, L_SOLREF + 2 * k, L_SOLIMP + 5 * k, pos, pos, D_INVWEIGHT[d],
                R_LIMIT, 0.0f, 0.0f, qd, d, side == 0 ? 1.0f : -1.0f);
    }
}

template <typename Jacobian>
inline bool joint_rows(device float *sc, Jacobian J, const device float *st, uint lane) {
    const device float *q = st + ST_Q, *qd = st + ST_QD;
    int nr = 0, nfr = 0;
    float jr[3 * NV];
    if (lane == 0) {
        for (int e = 0; e < NEQ; ++e) {
            if (st[ST_EQACT + e] == 0.0f) continue;
            if (E_TYPE[e] == 0) {
                int a = E_OBJ1[e], b = E_OBJ2[e];
                float3 pa = world_point(sc, a, E_ANCHOR1 + 3 * e), pb = world_point(sc, b, E_ANCHOR2 + 3 * e), res = pa - pb;
                float3 jd = point_jdot(sc, a, pa) - point_jdot(sc, b, pb);
                for (int i = 0; i < 3 * NV; ++i) jr[i] = 0.0f;
                point_jac(sc, a, pa, jr, 0, 1.0f);
                point_jac(sc, b, pb, jr, 0, -1.0f);
                float r[3] = {res.x, res.y, res.z}, x[3] = {jd.x, jd.y, jd.z}, n = length(res);
                for (int i = 0; i < 3; ++i)
                    add_row(sc, J, nr, jr + i * NV, E_SOLREF + 2 * e, E_SOLIMP + 5 * e, r[i], n, E_IW[e], R_EQUALITY, 0.0f, x[i], qd);
            } else {
                int k1 = E_OBJ1[e], k2 = E_OBJ2[e];
                for (int i = 0; i < NV; ++i) jr[i] = 0.0f;
                jr[L_DADR[k1]] = 1.0f;
                constant float *c = E_POLY + 5 * e;
                float rhs = c[0];
                if (k2 >= 0) {
                    float dif = q[L_QADR[k2]] - L_QPOS0[k2];
                    rhs = c[0] + dif * (c[1] + dif * (c[2] + dif * (c[3] + dif * c[4])));
                    jr[L_DADR[k2]] -= c[1] + dif * (2.0f * c[2] + dif * (3.0f * c[3] + dif * 4.0f * c[4]));
                }
                float res = q[L_QADR[k1]] - L_QPOS0[k1] - rhs;
                add_row(sc, J, nr, jr, E_SOLREF + 2 * e, E_SOLIMP + 5 * e, res, res, E_IW[e], R_EQUALITY, 0.0f, 0.0f, qd);
            }
        }
    }
    int neq = nr;
#if LANES > 1 && NV >= 8 && !WIDE && NL <= LANES && !HAS_BALL
    // Prefix sums reserve disjoint rows in MuJoCo order. A joint can emit
    // both sides when its margins overlap, even in a single SIMD group.
    neq = simd_broadcast_first(neq);
    int k = int(lane);
    bool friction = k < NV && st[ST_FRIC + k] > 0.0f;
    float lo = 0.0f, hi = 0.0f;
    if (k < NL && L_QADR[k] >= 0 && L_JTYPE[k] != J_FREE && st[ST_LIM + k] != 0.0f) {
        float v = q[L_QADR[k]], margin = L_MARGIN[k];
        lo = v - L_RANGE[2 * k] - margin;
        hi = L_RANGE[2 * k + 1] - v - margin;
    }
    int count = int(lo < 0.0f) + int(hi < 0.0f);
    nfr = simd_sum(int(friction));
    nr = neq + nfr + simd_sum(count);
    if (nr > MAXROWS) return false;
    int frow = neq + simd_prefix_exclusive_sum(int(friction));
    int row = neq + nfr + simd_prefix_exclusive_sum(count);
    if (friction) friction_row(sc, J, frow, st, k);
    if (count) scalar_limits(sc, J, row, qd, k, lo, hi);
#else
    if (lane == 0) {
        for (int i = 0; i < NV; ++i)
            if (st[ST_FRIC + i] > 0.0f) friction_row(sc, J, nr, st, i);
        nfr = nr - neq;
        for (int k = 0; k < NL; ++k) {
            if (st[ST_LIM + k] == 0.0f || L_JTYPE[k] == J_FREE) continue;
            int a = L_QADR[k], d = L_DADR[k];
#if HAS_BALL
            if (L_JTYPE[k] == J_BALL) {   // cone: the rotation angle against max(range), one row along the axis
                float n = 1.0f / sqrt(q[a] * q[a] + q[a + 1] * q[a + 1] + q[a + 2] * q[a + 2] + q[a + 3] * q[a + 3]);
                float4 aa = quat_axis_angle(float4(q[a] * n, q[a + 1] * n, q[a + 2] * n, q[a + 3] * n));
                float value = fabs(aa.w);
                float3 dir = value < 1e-15f ? float3(1.0f, 0.0f, 0.0f) : (aa.w < 0.0f ? -1.0f : 1.0f) * float3(aa.x, aa.y, aa.z);
                float pos = max(L_RANGE[2 * k], L_RANGE[2 * k + 1]) - value - L_MARGIN[k];
                if (!(pos < 0.0f)) continue;
                for (int j = 0; j < NV; ++j) jr[j] = 0.0f;
                jr[d] = -dir.x; jr[d + 1] = -dir.y; jr[d + 2] = -dir.z;
                add_row(sc, J, nr, jr, L_SOLREF + 2 * k, L_SOLIMP + 5 * k, pos, pos, D_INVWEIGHT[d], R_LIMIT, 0.0f, 0.0f, qd);
                continue;
            }
#endif
            scalar_limits(sc, J, nr, qd, k, q[a] - L_RANGE[2 * k] - L_MARGIN[k],
                          L_RANGE[2 * k + 1] - q[a] - L_MARGIN[k]);
        }
    }
#endif
    if (lane == 0) {
#if NTLIM
        for (int x = 0; x < NTLIM; ++x) {   // fixed tendon length limits, after the joints' (mj_instantiateLimit)
            int t = T_LIMITED[x];
            float len = 0.0f;
            for (int w = T_ADR[t]; w < T_ADR[t] + T_NUM[t]; ++w) len += W_COEF[w] * q[W_QADR[w]];
            for (int side = 0; side < 2; ++side) {
                float pos = (side == 0 ? len - T_RANGE[2 * t] : T_RANGE[2 * t + 1] - len) - T_MARGIN[t];
                if (!(pos < 0.0f)) continue;
                for (int j = 0; j < NV; ++j) jr[j] = 0.0f;
                for (int w = T_ADR[t]; w < T_ADR[t] + T_NUM[t]; ++w) jr[W_DOF[w]] += (side == 0 ? 1.0f : -1.0f) * W_COEF[w];
                add_row(sc, J, nr, jr, T_SOLREF + 2 * t, T_SOLIMP + 5 * t, pos, pos, T_IW[t], R_LIMIT, 0.0f, 0.0f, qd);
            }
        }
#endif
        sc[SC_COUNT] = float(min(nr, MAXROWS)); sc[SC_COUNT + 1] = 0.0f;
        sc[SC_COUNT + 2] = float(neq); sc[SC_COUNT + 3] = nr <= MAXROWS ? float(nfr) : -1.0f;
    }
    SYNC();
    return sc[SC_COUNT + 3] >= 0.0f;
}
