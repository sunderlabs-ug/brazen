inline bool advance(thread float *s) {
    float sc[SC_COUNT], w[TW_SIZE], frames[12 * (NL + 1)];
    rs_kinematics(s, sc, frames, 1, 0, 0);
#ifdef RS_PLANAR_AXIS
    planar_dynamics(sc, s, w);
#else
    link_inertias(sc + SC_INER, sc + SC_COMP, sc, s, 0);
    mass_matrix(sc + SC_COMP, sc, s, w + TW_M, 0);
    bias_force(sc + SC_INER, sc + SC_F, sc, s + ST_QD, w, 0);
#endif
    passive_actuation(sc, s, w, 0);
    if (!chol_factor(w + TW_M, w + TW_SCALAR, 0)) return false;
    chol_solve(w + TW_M, w + TW_SMOOTH, 0);
    for (int i = 0; i < NV; ++i) {
        s[ST_QD + i] += DT * w[TW_SMOOTH + i];
        s[ST_Q + i] += DT * s[ST_QD + i];
    }
    return true;
}
#undef device
} // namespace serial
#pragma pop_macro("SC_INER")
#pragma pop_macro("SYNC")
#pragma pop_macro("LANES")

struct TinyStepParams { uint n_env; uint steps; };

// A limit may become active later in the batch. Check the per-env flags.
inline bool has_rows(const device float *s) {
    for (int i = 0; i < NV; ++i) if (s[ST_FRIC + i] != 0.0f) return true;
    for (int k = 0; k < NL; ++k) if (s[ST_LIM + k] != 0.0f) return true;
    return false;
}

kernel void rs_serial_kernel(device float *st [[buffer(27)]], device int *status [[buffer(29)]],
                             constant TinyStepParams &p [[buffer(30)]], uint e [[thread_position_in_grid]]) {
    if (e >= p.n_env || status[e] != RS_OK) return;
    device float *ste = st + (size_t)e * ST_STRIDE;
    if (has_rows(ste)) return;
    float s[ST_STRIDE];
    for (int i = 0; i < ST_STRIDE; ++i) s[i] = ste[i];
    for (uint step = 1; step < p.steps; ++step) {
        if (!serial::advance(s)) { status[e] = RS_MASS; break; }
    }
    // A NaN or infinite force ends up in the velocities and stays there.
    for (int i = 0; i < NV; ++i) if (!isfinite(s[ST_QD + i])) { status[e] = RS_NONFINITE; return; }
    for (int i = 0; i < NQ + NV; ++i) ste[i] = s[i];
}

// Every environment takes its last step here to populate the usual scratch
// views, frames, solver stats and warmstart. Constrained ones take all steps.
kernel void rs_tiny_step_kernel(
    device float *frames [[buffer(17)]], const device float *contacts [[buffer(20)]],
    device float *st [[buffer(27)]], device float *sc [[buffer(28)]],
    device int *status [[buffer(29)]], constant TinyStepParams &p [[buffer(30)]],
    uint e [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    if (status[e] != RS_OK) return;
    device float *ste = st + (size_t)e * ST_STRIDE;
    device float *sce = sc + (size_t)e * SC_STRIDE;
    for (uint step = has_rows(ste) ? 0 : p.steps - 1; step < p.steps; ++step) {
        rs_kinematics(ste, sce, frames, p.n_env, e, lane);
        SYNC();
        int s = rs_step(ste, sce, sce + SC_J, sce + SC_W, contacts, 0, lane);
        if (s != RS_OK) {
            if (lane == 0) status[e] = s;
            return;
        }
        SYNC();
    }
}
