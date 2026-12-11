// Constraint rows of the float32 step (golden: brazen/constraints.py, jacobian.py): equalities
// (connect 3 rows with dJ/dt qdot, joint 1 row), dof friction loss, joint limits (hinge and
// slide per side, ball cone), fixed tendon length limits and elliptic
// contacts from the collision pass, in MuJoCo's row order, with MuJoCo's impedance,
// invweight, regularizer and reference acceleration. J is stored row-major (SC_J + r NV
// + i) and, for noslip, transposed after it (J + NV MAXROWS + i MAXROWS + r). Equality, friction and limit
// rows are built on lane 0; contact rows (laid out by lane 0 first) one contact after another
// with the lanes over dofs.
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

inline void put_row(device float *sc, device float *J, int r, thread const float *row, constant float *solref, constant float *solimp,
                    float pos_aref, float pos_imp, float iw, int kind, float fl, float extra, const device float *qd) {
    float4 p = row_params(solref, solimp, pos_imp, iw);
    float jv = 0.0f;
    for (int i = 0; i < NV; ++i) {
        J[r * NV + i] = row[i];
        if (NOSLIP_IT > 0) J[NV * MAXROWS + i * MAXROWS + r] = row[i];
        jv += row[i] * qd[i];
    }
    sc[SC_AREF + r] = -p.x * p.z * pos_aref - p.y * jv - extra;
    sc[SC_D + r] = p.w; sc[SC_KIND + r] = float(kind); sc[SC_FL + r] = fl;
}

inline void add_row(device float *sc, device float *J, thread int &nr, thread const float *row, constant float *solref, constant float *solimp,
                    float pos_aref, float pos_imp, float iw, int kind, float fl, float extra, const device float *qd) {
    if (nr >= MAXROWS) { nr = MAXROWS + 1; return; }
    put_row(sc, J, nr, row, solref, solimp, pos_aref, pos_imp, iw, kind, fl, extra, qd);
    nr += 1;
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

// Rows a contact of condim dim takes: dim (elliptic) or 2 (dim - 1) pyramid edges.
inline int contact_rows(int dim) { return PYRAMIDAL && dim > 1 ? 2 * (dim - 1) : dim; }

// The pair's mixed friction; PAIR_FRICTION models take the sliding friction per env from the state.
inline void pair_friction(const device float *st, int k, thread float *fr) {
    for (int i = 0; i < 5; ++i) fr[i] = P_FRICTION[5 * k + i];
    if (PAIR_FRICTION) fr[0] = fr[1] = st[ST_PFRIC + k];
}

// Pyramid edges of one contact (mj_instantiateContact, mj_diagApprox, mj_makeImpedance): per
// friction direction j the rows J_n + mu_j J_tj and J_n - mu_j J_tj, all at the penetration, with
// one shared R = 2 mu^2 R_0, R_0 = (1 - imp) / imp (tran + mu_0^2 tran), mu = mu_0 sqrt(1 / impratio).
// Lanes hold their dofs' entries of the contact-frame rows (J written by the caller's frame rows).
inline void pyramid_rows(device float *sc, device float *J, int k, int r0, int dim, thread const float *fr, float pos_m,
                         thread const float *jv_frame, const device float *qd, uint lane) {
    float vf[6];
    UNROLL_FULL for (int r = 0; r < 6; ++r) vf[r] = r < dim ? lsum(jv_frame[r]) : 0.0f;
    float4 p = row_params(P_SOLREF + 2 * k, P_SOLIMP + 5 * k, pos_m, P_IW[k]);
    float tran = P_IW[k], imp = p.z;
    float R0 = max(1e-15f, (1.0f - imp) * (tran + fr[0] * fr[0] * tran) / imp);
    float mu = fr[0] * sqrt((R0 / max(1e-15f, IMPRATIO_F)) / R0);
    float D = 1.0f / (2.0f * mu * mu * R0);
    // the frame rows sit at r0 .. r0 + dim - 1; rewrite them as edges from the last pair down,
    // so that each frame row is read before an edge overwrites it
    for (int i = lane; i < NV; i += LANES) {
        float jn = J[r0 * NV + i], jt[5];
        for (int j = 1; j < dim; ++j) jt[j - 1] = J[(r0 + j) * NV + i];
        for (int j = 1; j < dim; ++j)
            for (int sgn = 0; sgn < 2; ++sgn) {
                int row = r0 + 2 * (j - 1) + sgn;
                float val = jn + (sgn == 0 ? 1.0f : -1.0f) * fr[j - 1] * jt[j - 1];
                J[row * NV + i] = val;
                if (NOSLIP_IT > 0) J[NV * MAXROWS + i * MAXROWS + row] = val;
            }
    }
    if (lane == 0)
        for (int j = 1; j < dim; ++j)
            for (int sgn = 0; sgn < 2; ++sgn) {
                int row = r0 + 2 * (j - 1) + sgn;
                float v = vf[0] + (sgn == 0 ? 1.0f : -1.0f) * fr[j - 1] * vf[j];
                sc[SC_AREF + row] = -p.x * p.z * pos_m - p.y * v;
                sc[SC_D + row] = D; sc[SC_KIND + row] = float(R_CONTACT); sc[SC_FL + row] = 0.0f;
            }
}

// Rows of one step; contacts: the collision pass's slots for this env (dist, pos 3, frame 9,
// pair id), ncon of them. Returns false (on every lane) when rows or contacts overflow.
inline bool build_rows(device float *sc, device float *J, const device float *st, const device float *contacts, int ncon, uint lane) {
    const device float *q = st + ST_Q, *qd = st + ST_QD;
    if (lane == 0) {
        int nr = 0;
        float jr[3 * NV];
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
        int neq = nr;
        for (int i = 0; i < NV; ++i) {
            float fl = st[ST_FRIC + i];
            if (!(fl > 0.0f)) continue;
            for (int j = 0; j < NV; ++j) jr[j] = j == i ? 1.0f : 0.0f;
            add_row(sc, J, nr, jr, D_FSOLREF + 2 * i, D_FSOLIMP + 5 * i, 0.0f, 0.0f, D_INVWEIGHT[i], R_FRICTION, fl, 0.0f, qd);
        }
        int nfr = nr - neq;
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
            for (int side = 0; side < 2; ++side) {
                float dist = side == 0 ? q[a] - L_RANGE[2 * k] : L_RANGE[2 * k + 1] - q[a];
                float pos = dist - L_MARGIN[k];
                if (!(pos < 0.0f)) continue;
                for (int j = 0; j < NV; ++j) jr[j] = 0.0f;
                jr[d] = side == 0 ? 1.0f : -1.0f;
                add_row(sc, J, nr, jr, L_SOLREF + 2 * k, L_SOLIMP + 5 * k, pos, pos, D_INVWEIGHT[d], R_LIMIT, 0.0f, 0.0f, qd);
            }
        }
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
        int nc = 0, ok = nr <= MAXROWS ? 1 : 0;
        for (int c = 0; c < ncon && ok; ++c) {   // lay out the contacts' rows
            const device float *ct = contacts + 14 * c;
            int k = as_type<int>(ct[13]);
            if (!(ct[0] < P_MARGIN[k]) && !swept_contact(k, ct[0])) continue;
            int nrow = contact_rows(P_DIM[k]);
            if (nc == MAXCON || nr + nrow > MAXROWS) { ok = 0; break; }
            device float *cd = sc + SC_CON + 8 * nc;
            float fr[5];
            pair_friction(st, k, fr);
            cd[0] = float(nr); cd[1] = float(P_DIM[k]); cd[2] = fr[0] / sqrt(IMPRATIO_F);
            for (int i = 0; i < 5; ++i) cd[3 + i] = fr[i];
            sc[SC_ZONE + nc] = float(c);   // the contact slot, until the solver reuses SC_ZONE
            nr += nrow;
            nc += 1;
        }
        sc[SC_COUNT] = float(min(nr, MAXROWS)); sc[SC_COUNT + 1] = float(nc);
        sc[SC_COUNT + 2] = float(neq); sc[SC_COUNT + 3] = ok ? float(nfr) : -1.0f;
    }
    SYNC();
    if (sc[SC_COUNT + 3] < 0.0f) return false;
    // contact rows: contacts in turn, lanes over dofs (dof i moves the contact's link through
    // L_DOFMASK; on both links' chains its terms cancel, as in point_jac's difference)
    int nc = int(sc[SC_COUNT + 1]);
    const device float *S = sc + SC_S;
    for (int c = 0; c < nc; ++c) {
        const device float *ct = contacts + 14 * int(sc[SC_ZONE + c]);
        int k = as_type<int>(ct[13]), r0 = int(sc[SC_CON + 8 * c]), dim = P_DIM[k];
        int l1 = P_LINK1[k], l2 = P_LINK2[k];
        dmask m1 = l1 >= 0 ? L_DOFMASK[l1] : dmask(0), m2 = l2 >= 0 ? L_DOFMASK[l2] : dmask(0);
        float3 pos = ld3(ct + 1);
        float jv[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (int i = lane; i < NV; i += LANES) {
            float s = float((m2 >> i) & 1u) - float((m1 >> i) & 1u);
            float3 w = ld3(S + 6 * i), v = ld3(S + 6 * i + 3) + cross(w, pos);
            float3 jp = v * s, jr = w * s;
            UNROLL_FULL for (int r = 0; r < 6; ++r) {
                if (r >= dim) break;
                const device float *F = ct + 4 + 3 * (r < 3 ? r : r - 3);
                float3 src = r < 3 ? jp : jr;
                float val = F[0] * src.x + F[1] * src.y + F[2] * src.z;
                J[(r0 + r) * NV + i] = val;
                if (NOSLIP_IT > 0) J[NV * MAXROWS + i * MAXROWS + r0 + r] = val;
                jv[r] += val * qd[i];
            }
        }
        float fr[5];
        pair_friction(st, k, fr);
        float pos_m = ct[0] - P_MARGIN[k];
        if (PYRAMIDAL && dim > 1) {
            pyramid_rows(sc, J, k, r0, dim, fr, pos_m, jv, qd, lane);
            continue;
        }
        UNROLL_FULL for (int r = 0; r < 6; ++r) {
            if (r >= dim) break;
            float iw = P_IW[k], v = lsum(jv[r]);
            if (r > 0) iw = iw / IMPRATIO_F * (r > 1 ? (fr[0] / fr[r - 1]) * (fr[0] / fr[r - 1]) : 1.0f);
            float4 p = row_params(P_SOLREF + 2 * k, P_SOLIMP + 5 * k, pos_m, iw);
            if (lane == 0) {
                float aref = -p.x * p.z * (r == 0 ? pos_m : 0.0f) - p.y * v;
                // Brake only the closing speed above the gap that can be traversed this step.
                if (r == 0 && swept_contact(k, ct[0])) aref = max(0.0f, (-v - pos_m / DT) / DT);
                sc[SC_AREF + r0 + r] = aref;
                sc[SC_D + r0 + r] = p.w; sc[SC_KIND + r0 + r] = float(R_CONTACT); sc[SC_FL + r0 + r] = 0.0f;
            }
        }
    }
    SYNC();
    // pyramidal cones are inequality rows (cost where J a < aref), solved row by row like limits
    if (PYRAMIDAL && lane == 0) sc[SC_COUNT + 1] = 0.0f;
    SYNC();
    return true;
}
