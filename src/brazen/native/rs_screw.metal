// Screw-chain engagement (ScrewParams, screw_params.py), run after every step on the
// state: an engaged part releases once theta passes release_theta; a free part engages at or
// below its engagement height with its axis on the mate's, theta moved by whole symmetry steps
// to the branch nearest its height. Engagement switches the chain's SW_NE equalities (the
// screw, then the axis locks: ST_EQACT), the axial hinge's thread friction (ST_FRIC) and, for
// a slot end, its joint limit (ST_LIM).
#if NSCREW > 0
#define SW_NF 7   // a0, lead, step, engage_below, on_axis, release_theta, friction

inline void screw_set(device float *st, int s, bool on) {
    for (int k = 0; k < SW_NE; ++k) st[ST_EQACT + SW_EQ[SW_NE * s + k]] = on ? 1.0f : 0.0f;
    st[ST_FRIC + SW_DOF[s]] = on ? SW_F[SW_NF * s + 6] : 0.0f;
    if (SW_STOP[s] >= 0) st[ST_LIM + SW_STOP[s]] = on ? 1.0f : 0.0f;
}

inline void screw_update(device float *st, uint lane) {
    if (lane == 0) {
        device float *q = st + ST_Q;
        for (int s = 0; s < NSCREW; ++s) {
            constant int *a = SW_QADR + 6 * s;
            constant float *f = SW_F + SW_NF * s;
            float x = q[a[0]], y = q[a[1]], z = q[a[2]], theta = q[a[5]];
            if (st[ST_EQACT + SW_EQ[SW_NE * s]] != 0.0f) {
                if (theta > f[5]) screw_set(st, s, false);
                continue;
            }
            if (z > f[3] || sqrt(x * x + y * y) > f[4]) continue;
            float want = (z - f[0]) / f[1];
            q[a[5]] = theta + f[2] * rint((want - theta) / f[2]);   // numpy round: half to even
            screw_set(st, s, true);
        }
    }
    SYNC();
}
#else
inline void screw_update(device float *st, uint lane) {}
#endif
