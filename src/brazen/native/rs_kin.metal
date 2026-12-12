// Kinematics of the float32 step (golden: brazen/kinematics.py): link poses (one joint per
// link: free, ball, hinge or slide), joint axes and anchors, motion subspaces about the env-local origin, and the frames the collision pass
// forms geom poses from (rc_scene.metal: frame 0 the world, frame k + 1 link k; 12 floats per
// frame and env, frame-major).

template <typename Matrix>
inline void hinge_rotation(float3 axis, float dq, Matrix K) {
    float s = sin(dq), c1 = 1.0f - cos(dq), x = axis.x, y = axis.y, z = axis.z;
    K[0] = 1 - c1 * (y * y + z * z); K[1] = -s * z + c1 * x * y; K[2] = s * y + c1 * x * z;
    K[3] = s * z + c1 * x * y; K[4] = 1 - c1 * (x * x + z * z); K[5] = -s * x + c1 * y * z;
    K[6] = -s * y + c1 * x * z; K[7] = s * x + c1 * y * z; K[8] = 1 - c1 * (x * x + y * y);
}

inline void compute_poses(RS_DYN float *poses, const device float *st, device float *sc, device float *frames, uint n_env, uint e, uint lane) {
    RS_DYN float *R = poses + SC_R, *P = poses + SC_P;
    device float *AX = sc + SC_AXIS, *AN = sc + SC_ANCHOR;
    const device float *q = st + ST_Q;
#if RS_LOCAL
    // Local hinge rotations are independent of tree depth. Compute them
    // together in the unused tail of the 26-float-per-link allocation.
    threadgroup float *rotations = P + 3 * NL;
    if (lane < NL && L_JTYPE[lane] == J_HINGE)
        hinge_rotation(lc3(L_JAXIS + 3 * lane), q[L_QADR[lane]] - L_QPOS0[lane], rotations + 9 * lane);
    SYNC();
#endif
    for (int lv = 0; lv < LV_N; ++lv) {   // down the tree, one depth at a time; its links over lanes
    for (int x = LV_START[lv] + int(lane); x < LV_START[lv + 1]; x += LANES) {
        int k = LV_LINK[x];
        int a = L_QADR[k], t = L_JTYPE[k];
        float Rk[9];
        float3 pk;
        if (t == J_FREE) {
            quat_mat(q[a + 3], q[a + 4], q[a + 5], q[a + 6], Rk);
            pk = float3(q[a], q[a + 1], q[a + 2]);
            st3(AN + 3 * k, pk); st3(AX + 3 * k, lc3(L_JAXIS + 3 * k));
        } else if (L_MOCAP[k] >= 0) {
            int mi = L_MOCAP[k];
            const device float *mq = st + ST_MQUAT + 4 * mi;
            quat_mat(mq[0], mq[1], mq[2], mq[3], Rk);
            pk = ld3(st + ST_MPOS + 3 * mi);
        } else {
            int j = L_PARENT[k];
            float Rp[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
            float3 pp = float3(0.0f);
            if (j >= 0) { for (int i = 0; i < 9; ++i) Rp[i] = R[9 * j + i]; pp = ld3(P + 3 * j); }
#if IDENTITY_LINK_ROTATIONS
            thread const float *R0 = Rp;
#else
            float R0[9];
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c)
                    R0[3 * r + c] = Rp[3 * r] * L_ROT[9 * k + c] + Rp[3 * r + 1] * L_ROT[9 * k + 3 + c] + Rp[3 * r + 2] * L_ROT[9 * k + 6 + c];
#endif
            float3 p0 = pp + m3v(Rp, lc3(L_POS + 3 * k));
            float3 jaxis = lc3(L_JAXIS + 3 * k), jpos = lc3(L_JPOS + 3 * k);
            float3 anchor = p0 + m3v(R0, jpos), axis = m3v(R0, jaxis);
            st3(AN + 3 * k, anchor); st3(AX + 3 * k, axis);
            float dq = a >= 0 ? q[a] - L_QPOS0[k] : 0.0f;
            if (t == J_HINGE) {
                // R0 * Rodrigues(jaxis, dq)
#if RS_LOCAL
                const threadgroup float *K = rotations + 9 * k;
#else
                float K[9];
                hinge_rotation(jaxis, dq, K);
#endif
                for (int r = 0; r < 3; ++r)
                    for (int cc = 0; cc < 3; ++cc)
                        Rk[3 * r + cc] = R0[3 * r] * K[cc] + R0[3 * r + 1] * K[3 + cc] + R0[3 * r + 2] * K[6 + cc];
                pk = anchor - m3v(Rk, jpos);
#if HAS_BALL
            } else if (t == J_BALL) {   // R0 R(q), about the anchor
                float Q[9];
                quat_mat(q[a], q[a + 1], q[a + 2], q[a + 3], Q);
                for (int r = 0; r < 3; ++r)
                    for (int cc = 0; cc < 3; ++cc)
                        Rk[3 * r + cc] = R0[3 * r] * Q[cc] + R0[3 * r + 1] * Q[3 + cc] + R0[3 * r + 2] * Q[6 + cc];
                pk = anchor - m3v(Rk, jpos);
#endif
            } else {
                for (int i = 0; i < 9; ++i) Rk[i] = R0[i];
                pk = t == J_SLIDE ? p0 + axis * dq : p0;
            }
        }
        for (int i = 0; i < 9; ++i) R[9 * k + i] = Rk[i];
        st3(P + 3 * k, pk);
    }
    SYNC();
    }
    float3 origin = FOCUS_LINK >= 0 ? ld3(P + 3 * FOCUS_LINK) : float3(0.0f);
    SYNC();
    if (lane == 0) st3(sc + SC_ORIGIN, origin);
    for (int k = lane; k < NL; k += LANES) { st3(P + 3 * k, ld3(P + 3 * k) - origin); st3(AN + 3 * k, ld3(AN + 3 * k) - origin); }
#if RS_LOCAL
    // Publish the completed poses once, after shifting to the local origin.
    SYNC();
    for (int i = lane; i < 12 * NL; i += LANES) sc[SC_R + i] = poses[SC_R + i];
#endif
    device float *S = sc + SC_S;
    for (int i = lane; i < 6 * NV; i += LANES) S[i] = 0.0f;
    SYNC();
    for (int k = lane; k < NL; k += LANES) {
        int d = L_DADR[k], t = L_JTYPE[k];
        if (d < 0) continue;
        float3 pk = ld3(P + 3 * k), ax = ld3(AX + 3 * k), an = ld3(AN + 3 * k);
        if (t == J_FREE) {
            for (int i = 0; i < 3; ++i) {
                S[6 * (d + i) + 3 + i] = 1.0f;
                float3 w = float3(R[9 * k + i], R[9 * k + 3 + i], R[9 * k + 6 + i]), v = cross(pk, w);
                device float *s = S + 6 * (d + 3 + i);
                s[0] = w.x; s[1] = w.y; s[2] = w.z; s[3] = v.x; s[4] = v.y; s[5] = v.z;
            }
        } else if (t == J_HINGE) {
            float3 v = cross(an, ax);
            device float *s = S + 6 * d;
            s[0] = ax.x; s[1] = ax.y; s[2] = ax.z; s[3] = v.x; s[4] = v.y; s[5] = v.z;
#if HAS_BALL
        } else if (t == J_BALL) {   // rotations about the link's axes through the anchor
            for (int i = 0; i < 3; ++i) {
                float3 w = float3(R[9 * k + i], R[9 * k + 3 + i], R[9 * k + 6 + i]), v = cross(an, w);
                device float *s = S + 6 * (d + i);
                s[0] = w.x; s[1] = w.y; s[2] = w.z; s[3] = v.x; s[4] = v.y; s[5] = v.z;
            }
#endif
        } else if (t == J_SLIDE) {
            device float *s = S + 6 * d;
            s[3] = ax.x; s[4] = ax.y; s[5] = ax.z;
        }
    }
    for (int f = lane; f <= NL; f += LANES) {
        device float *x = frames + 12 * ((size_t)f * n_env + e);
        if (f == 0) {   // the world: geoms on it sit at their model pose minus the env origin
            x[0] = -origin.x; x[1] = -origin.y; x[2] = -origin.z;
            for (int i = 0; i < 9; ++i) x[3 + i] = (i % 4 == 0) ? 1.0f : 0.0f;
        } else {
            float3 pk = ld3(P + 3 * (f - 1));
            x[0] = pk.x; x[1] = pk.y; x[2] = pk.z;
            for (int i = 0; i < 9; ++i) x[3 + i] = R[9 * (f - 1) + i];
        }
    }
    SYNC();
}

#if !RS_LOCAL
inline void rs_kinematics(const device float *st, device float *sc, device float *frames, uint n_env, uint e, uint lane) {
    compute_poses(sc, st, sc, frames, n_env, e, lane);
}
#endif

// Geom poses (12 floats per geom: pos, rot row-major) from the frames of one env, as the
// collision pass forms them: for the CPU build's collision (rs_cpu.cpp).
inline void rs_geom_poses(const device float *frames, device float *xpose) {
    for (int g = 0; g < NG; ++g) {
        const device float *x = frames + 12 * (G_LINK[g] + 1);
        constant float *l = G_POS + 3 * g, *L = G_ROT + 9 * g;
        device float *o = xpose + 12 * g;
        for (int r = 0; r < 3; ++r) {
            o[r] = x[r] + (x[3 + 3 * r] * l[0] + x[4 + 3 * r] * l[1] + x[5 + 3 * r] * l[2]);
            for (int c = 0; c < 3; ++c)
                o[3 + 3 * r + c] = x[3 + 3 * r] * L[c] + x[4 + 3 * r] * L[3 + c] + x[5 + 3 * r] * L[6 + c];
        }
    }
}
