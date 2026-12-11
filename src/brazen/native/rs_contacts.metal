// Assemble the active contacts after the equality, friction and limit rows.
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
                         thread const float *jv_frame, uint lane) {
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
    if (!joint_rows(sc, J, st, lane)) return false;
    const device float *qd = st + ST_QD;
    // A prefix sum assigns consecutive row and contact slots in sorted order.
    int count = 0, base = int(sc[SC_COUNT]);
    for (int first = 0; first < ncon; first += LANES) {
        int c = first + int(lane);
        const device float *ct = contacts + 14 * min(c, ncon - 1);
        int k = as_type<int>(ct[13]);
        bool hit = c < ncon && (ct[0] < P_MARGIN[k] || swept_contact(k, ct[0]));
        int nrow = hit ? contact_rows(P_DIM[k]) : 0;
#ifdef __METAL_VERSION__
        int nc = count + simd_prefix_exclusive_sum(int(hit));
        int nr = base + simd_prefix_exclusive_sum(nrow);
        count += simd_sum(int(hit));
        base += simd_sum(nrow);
#else
        int nc = count, nr = base;
        count += int(hit);
        base += nrow;
#endif
        if (count > MAXCON || base > MAXROWS) return false;
        if (hit) {
            device float *cd = sc + SC_CON + 8 * nc;
            float fr[5];
            pair_friction(st, k, fr);
            cd[0] = float(nr); cd[1] = float(P_DIM[k]); cd[2] = fr[0] / sqrt(IMPRATIO_F);
            for (int i = 0; i < 5; ++i) cd[3 + i] = fr[i];
            sc[SC_ZONE + nc] = float(c);
        }
    }
    if (lane == 0) { sc[SC_COUNT] = float(base); sc[SC_COUNT + 1] = PYRAMIDAL ? 0.0f : float(count); }
    SYNC();
    // contact rows: contacts in turn, lanes over dofs (dof i moves the contact's link through
    // L_DOFMASK; on both links' chains its terms cancel, as in point_jac's difference)
    const device float *S = sc + SC_S;
    for (int c = 0; c < count; ++c) {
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
            UNROLL_FULL for (int r = 0; r < (HAS_DIM4 || HAS_DIM6 ? 6 : 3); ++r) {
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
            pyramid_rows(sc, J, k, r0, HAS_DIM4 || HAS_DIM6 ? dim : 3, fr, pos_m, jv, lane);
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
    return true;
}
