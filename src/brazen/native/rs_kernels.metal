// Metal kernels of the float32 rigid step, sharing the collision pass's buffers (rc_scene.metal):
//   rs_kin_kernel     : kinematics, motion subspaces, the frames the collision pass reads (before it)
//   rs_prepare_kernel : smooth dynamics and, unless fused, constraint rows
//   rs_newton_kernel and rs_finish_kernel : Newton, noslip, integration
//   rs_solve_kernel : fused row construction, Newton and explicit integration
// One SIMD group per env and threadgroup. Only short-lived intermediates use threadgroup
// memory. The work area between kernels lives in device scratch (SC_W). Status per
// env (buffer 29): 0 ok, else RS_* (rs_step.metal) or RS_CONTACTS_OVERFLOW; a failed env is
// skipped by every step kernel until the host clears its status.
#define RS_CONTACTS_OVERFLOW 5
#define RS_ARGS device float *frames [[buffer(17)]], device atomic_uint *counts [[buffer(18)]], \
    device float *contacts [[buffer(20)]], device float *st [[buffer(27)]], device float *sc [[buffer(28)]], \
    device int *status [[buffer(29)]], constant SceneParams &p [[buffer(30)]], uint t [[thread_position_in_grid]], \
    uint lane [[thread_index_in_simdgroup]]
#define RS_ENV \
    uint e = t / LANES; \
    if (e >= p.n_env) return; \
    device float *ste = st + (size_t)e * ST_STRIDE, *sce = sc + (size_t)e * SC_STRIDE, *J = sce + SC_J, \
                 *work = sce + SC_W;

kernel void rs_kin_kernel(RS_ARGS, device float4 *centres [[buffer(26)]],
                          const device int *gi [[buffer(13)]], const device float *gf [[buffer(14)]]) {
    uint e = t / LANES;
    if (e >= p.n_env) return;
    device float *sce = sc + (size_t)e * SC_STRIDE;
#if RS_LOCAL
    threadgroup float poses[12 * NL];
#else
    device float *poses = sce;
#endif
    compute_poses(poses, st + (size_t)e * ST_STRIDE, sce, frames, p.n_env, e, lane);
#if RC_CACHE_CENTRES
    // The direct grid leaves the broadphase hit buffer free for sphere bounds.
    for (int g = lane; g < NG; g += LANES)
        centres[(size_t)g * p.n_env + e] = float4(geom_pos(gi, gf, frames, p.n_env, e, g), gf[GF * g + 3]);
#endif
}

// The collision pass appends an env's contacts in the order its threads finish, which changes
// from run to run. Sorted by pair (stable: one pair's contacts keep their order) the step sums
// the same rows in the same order every time. Lanes take contacts in turn; tmp holds RC_CW * n floats.
inline void sort_contacts(device float *contacts, device float *tmp, int n, uint lane) {
    uint unsorted = 0u;
    for (int i = lane; i + 1 < n; i += LANES)
        unsorted |= uint(as_type<uint>(contacts[RC_CW * i + 13]) > as_type<uint>(contacts[RC_CW * (i + 1) + 13]));
    if (lor(unsorted) == 0u) return;
    for (int i = lane; i < n; i += LANES) {
        uint k = as_type<uint>(contacts[RC_CW * i + 13]);
        int rank = 0;
        for (int j = 0; j < n; ++j) {
            uint kj = as_type<uint>(contacts[RC_CW * j + 13]);
            rank += int(kj < k || (kj == k && j < i));
        }
        for (int f = 0; f < RC_CW; ++f) tmp[RC_CW * rank + f] = contacts[RC_CW * i + f];
    }
    SYNC();
    for (int i = lane; i < RC_CW * n; i += LANES) contacts[i] = tmp[i];
    SYNC();
}
static_assert(HC_STRIDE >= RC_CW, "sort_contacts borrows SC_HC, which the step fills after the rows are built");

kernel void rs_prepare_kernel(RS_ARGS) {
    RS_ENV
    if (status[e] != RS_OK) return;   // a failed env stays stopped until the host sets it again
    uint n = atomic_load_explicit(counts + e, memory_order_relaxed);
    if (n > p.max_con) { if (lane == 0) status[e] = RS_CONTACTS_OVERFLOW; return; }
    device float *con = contacts + (size_t)RC_CW * e * p.max_con;
    sort_contacts(con, sce + SC_HC, int(n), lane);
#if RS_LOCAL
    constexpr int packed = NV * (NV + 1) / 2;
    threadgroup float scratch[26 * NL > packed ? 26 * NL : packed];
    int s = smooth_solve(ste, sce, work, scratch, lane) ? RS_OK : RS_MASS;
#if !RS_FUSED_SOLVE
    if (s == RS_OK && !build_rows(sce, J, ste, con, int(n), lane)) s = RS_ROWS_OVERFLOW;
#endif
#else
    int s = rs_prepare(ste, sce, J, work, con, int(n), lane);
#endif
    if (lane == 0) status[e] = s;
}

#if RS_FUSED_SOLVE
// Allocate one SIMD group's worth of Jacobian rows. Larger systems use the
// full device allocation. The decision is per environment, after counting
// active contacts and joint rows, with the same capacity checks in both cases.
kernel void rs_solve_kernel(RS_ARGS) {
    RS_ENV
    if (status[e] != RS_OK) return;
    uint n = atomic_load_explicit(counts + e, memory_order_relaxed);
    device float *con = contacts + (size_t)RC_CW * e * p.max_con;
    if (!joint_rows(sce, J, ste, lane)) { if (lane == 0) status[e] = RS_ROWS_OVERFLOW; return; }
    int joints = int(sce[SC_COUNT]);
    int count = layout_contacts(sce, ste, con, int(n), joints, lane);
    if (count < 0) { if (lane == 0) status[e] = RS_ROWS_OVERFLOW; return; }

    threadgroup float rows[LANES * NV];
    int s;
    if (sce[SC_COUNT] <= LANES) {
        for (int i = lane; i < joints * NV; i += LANES) rows[i] = J[i];
        contact_jacobians(sce, rows, ste, con, count, lane);
        s = rs_newton(ste, sce, rows, work, lane);
    } else {
        contact_jacobians(sce, J, ste, con, count, lane);
        s = rs_newton(ste, sce, J, work, lane);
    }
    SYNC();
    if (s == RS_OK) s = rs_finish(ste, sce, J, work, lane);
    if (lane == 0) status[e] = s;
}
#else
kernel void rs_newton_kernel(RS_ARGS) {
    RS_ENV
    if (status[e] != RS_OK) return;
    int s = rs_newton(ste, sce, J, work, lane);
    if (lane == 0) status[e] = s;
}

kernel void rs_finish_kernel(RS_ARGS) {
    RS_ENV
    if (status[e] != RS_OK) return;
    int s = rs_finish(ste, sce, J, work, lane);
    if (lane == 0) status[e] = s;
}

#endif

#if NU > 0
// Scatter MLX controls straight into Brazen's strided state before the first
// physics dispatch. Each thread owns one actuator in one environment.
kernel void rs_mlx_controls(const device float *ctrl [[buffer(0)]], device float *st [[buffer(27)]],
                            constant ulong2 &layout [[buffer(30)]], uint t [[thread_position_in_grid]]) {
    size_t dst = (size_t)(t / NU) * ST_STRIDE + ST_CTRL + t % NU;
    if (dst < layout.y) st[dst] = ctrl[layout.x + t];
}
#endif
