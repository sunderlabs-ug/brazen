// Composite rigid-body inertia and mass matrix with armature. An optional per-env
// payload adds a point mass at one body's centre of mass. LINK_DR models take mass,
// centre of mass and armature from the state.

// Accumulate each subtree in link order. Inertia adds the parent first, forces
// add it last. Keep this distinction to preserve the float32 summation order.
template <int WIDTH, bool INERTIA>
inline void gather_children(const RS_DYN float *src, RS_DYN float *dst, uint lane) {
#if defined(__METAL_VERSION__) && NL <= 32 && NV >= 8
    // Each lane owns one component. Children follow their parent in link order.
    if (lane < WIDTH) {
        float total[NL];
        UNROLL_FULL for (int k = NL - 1; k >= 0; --k) {
            float own = src[WIDTH * k + lane];
            float x = INERTIA ? own : 0.0f;
            for (int c = CH_ADR[k]; c < CH_ADR[k] + CH_NUM[k]; ++c) x += total[CH_LIST[c]];
            total[k] = INERTIA ? x : own + x;
            dst[WIDTH * k + lane] = total[k];
        }
    }
    SYNC();
#else
    for (int lv = LV_N - (INERTIA ? 1 : 2); lv >= 0; --lv) {
        for (int x = LV_START[lv] + int(lane); x < LV_START[lv + 1]; x += LANES) {
            int k = LV_LINK[x];
            for (int i = 0; i < WIDTH; ++i) {
                float own = src[WIDTH * k + i], sum = INERTIA ? own : 0.0f;
                for (int c = CH_ADR[k]; c < CH_ADR[k] + CH_NUM[k]; ++c) sum += dst[WIDTH * CH_LIST[c] + i];
                dst[WIDTH * k + i] = INERTIA ? sum : own + sum;
            }
        }
        SYNC();
    }
#endif
}

// spatial inertia at X: m, h (3), I (9); momentum of a motion (w, v): (I w + h x v, m v - h x w)
inline void sp_momentum(const RS_DYN float *X, thread const float *s, thread float *f) {
    float3 w = float3(s[0], s[1], s[2]), v = float3(s[3], s[4], s[5]), h = ld3(X + 1);
    float3 Iw = float3(X[4] * w.x + X[5] * w.y + X[6] * w.z, X[7] * w.x + X[8] * w.y + X[9] * w.z,
                       X[10] * w.x + X[11] * w.y + X[12] * w.z);
    float3 a = Iw + cross(h, v), b = v * X[0] - cross(h, w);
    f[0] = a.x; f[1] = a.y; f[2] = a.z; f[3] = b.x; f[4] = b.y; f[5] = b.z;
}

inline void link_inertias(RS_DYN float *inertia, RS_DYN float *comp, device float *sc, const device float *st, uint lane) {
    for (int k = lane; k < NL; k += LANES) {
        float Rk[9];
        for (int i = 0; i < 9; ++i) Rk[i] = sc[SC_R + 9 * k + i];
#if LINK_DR   // per-env mass and centre of mass (MJX's per-env body_mass, body_ipos; inertia about the com kept)
        float3 c = ld3(sc + SC_P + 3 * k) + m3v(Rk, ld3(st + ST_LCOM + 3 * k));
        float m = st[ST_LMASS + k];
#else
        float3 c = ld3(sc + SC_P + 3 * k) + m3v(Rk, lc3(L_COM + 3 * k));
        float m = L_MASS[k];
#endif
        RS_DYN float *X = inertia + 13 * k;
        X[0] = m; st3(X + 1, c * m);
        float cc = dot(c, c), cv[3] = {c.x, c.y, c.z};
        for (int r = 0; r < 3; ++r)
            for (int q = 0; q < 3; ++q) {
                float Ic = 0.0f;   // R I R^T
                for (int a = 0; a < 3; ++a)
                    for (int b = 0; b < 3; ++b) Ic += Rk[3 * r + a] * L_INERTIA[9 * k + 3 * a + b] * Rk[3 * q + b];
                X[4 + 3 * r + q] = Ic + m * ((r == q ? cc : 0.0f) - cv[r] * cv[q]);
            }
#if PAYLOAD_LINK >= 0
        // payload: a point mass at the body's centre of mass (MJX's body_mass change keeps the
        // body's inertia about its own centre of mass)
        if (k == PAYLOAD_LINK) {
            float dm = st[ST_PAYLOAD];
            float3 b = ld3(sc + SC_P + 3 * k) + m3v(Rk, float3(PAYLOAD_COM_X, PAYLOAD_COM_Y, PAYLOAD_COM_Z));
            float bb = dot(b, b), bv[3] = {b.x, b.y, b.z};
            X[0] += dm; X[1] += dm * b.x; X[2] += dm * b.y; X[3] += dm * b.z;
            for (int r = 0; r < 3; ++r)
                for (int q = 0; q < 3; ++q) X[4 + 3 * r + q] += dm * ((r == q ? bb : 0.0f) - bv[r] * bv[q]);
        }
#endif
    }
    SYNC();
    gather_children<13, true>(inertia, comp, lane);
}

inline void mass_matrix(const RS_DYN float *comp, const device float *sc, const device float *st, TG float *M, uint lane) {
    const device float *S = sc + SC_S;
    for (int i = lane; i < NV * NV; i += LANES) M[i] = 0.0f;
    SYNC();
    for (int i = lane; i < NV; i += LANES) {
        float s[6], F[6];
        for (int a = 0; a < 6; ++a) s[a] = S[6 * i + a];
        sp_momentum(comp + 13 * D_LINK[i], s, F);
        for (int j = i; j >= 0; j = D_PARENT[j]) {
            float v = 0.0f;
            for (int a = 0; a < 6; ++a) v += S[6 * j + a] * F[a];
            M[i * NV + j] = v + (j == i ? (LINK_DR ? st[ST_ARM + i] : D_ARMATURE[i]) : 0.0f);
            if (j != i) M[j * NV + i] = v;
        }
    }
    SYNC();
}
