#ifdef RS_PLANAR_AXIS
// Serial, contact-free steps with parallel hinges and in-plane slides. In a
// spatial vector only the angular component along the common normal and the
// two linear components in the plane can contribute to joint power. Order
// the plane axes cyclically so u cross v points along the positive normal.
constant int NORMAL = RS_PLANAR_AXIS, PLANE_U = (NORMAL + 1) % 3, PLANE_V = (NORMAL + 2) % 3;

inline float3 project_motion(const thread float *s) {
    return float3(s[NORMAL], s[3 + PLANE_U], s[3 + PLANE_V]);
}

// X = (mass, first moment along u and v, inertia about the normal).
inline float3 planar_momentum(float4 X, float3 s) {
    return float3(X.w * s.x + (X.y * s.z - X.z * s.y), X.x * s.y - X.z * s.x, X.x * s.z + X.y * s.x);
}

// Preserve the component order of the 6D dot product in rs_tree.metal.
inline float joint_power(float3 s, float3 f) {
    float x = s.x * f.x;
    if (PLANE_U < PLANE_V) return (x + s.y * f.y) + s.z * f.z;
    return (x + s.z * f.z) + s.y * f.y;
}

inline void planar_dynamics(thread float *sc, const thread float *st, thread float *w) {
    float4 comp[NL];
    float3 S[NL], v[NL], acc[NL], forces[NL];
    float3 gravity = float3(GX, GY, GZ);
    float3 g = float3(0, gravity[PLANE_U], gravity[PLANE_V]);
    // Link order is also dof order. Rotating about the normal leaves that
    // component of R I R' invariant. Keep the original parallel-axis sum.
    UNROLL_FULL for (int k = 0; k < NL; ++k) {
        float3 c = ld3(sc + SC_P + 3 * k) + m3v(sc + SC_R + 9 * k, lc3(L_COM + 3 * k));
        float m = L_MASS[k];
        float I = L_INERTIA[9 * k + 4 * NORMAL] + m * (dot(c, c) - c[NORMAL] * c[NORMAL]);
        float4 X = float4(m, m * c[PLANE_U], m * c[PLANE_V], I);
        comp[k] = X;
        S[k] = project_motion(sc + SC_S + 6 * k);
        int j = L_PARENT[k];
        float qd = st[ST_QD + k];
        float3 p = j < 0 ? float3(0) : v[j];
        float3 a = j < 0 ? -g : acc[j] - g;
        float3 cd = float3(0, p.z * S[k].x - p.x * S[k].z, p.x * S[k].y - p.y * S[k].x);
        a += cd * qd;
        acc[k] = a + g;
        v[k] = p + S[k] * qd;
        float3 ma = planar_momentum(X, a), mv = planar_momentum(X, v[k]);
        forces[k] = ma + float3(v[k].y * mv.z - v[k].z * mv.y, -v[k].x * mv.z, v[k].x * mv.y);
    }
    // Accumulate inertia and bias together, then emit the lower triangle
    // consumed by chol_factor. Unrelated branches contribute zero.
    UNROLL_FULL for (int k = NL - 1; k >= 0; --k) {
        float3 children = float3(0);
        UNROLL_FULL for (int c = CH_ADR[k]; c < CH_ADR[k] + CH_NUM[k]; ++c) {
            comp[k] += comp[CH_LIST[c]];
            children += forces[CH_LIST[c]];
        }
        forces[k] += children;
        w[TW_SMOOTH + k] = -joint_power(S[k], forces[k]);
        float3 F = planar_momentum(comp[k], S[k]);
        UNROLL_FULL for (int j = 0; j <= k; ++j) {
            float val = D_RELATED[k * NV + j] ? joint_power(S[j], F) : 0.0f;
            w[TW_M + k * NV + j] = k == j ? val + D_ARMATURE[k] : val;
        }
    }
}
#endif
