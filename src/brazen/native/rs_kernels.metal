// Metal kernels of the float32 rigid step, sharing the collision pass's buffers (rc_scene.metal):
//   rs_kin_kernel     : kinematics, motion subspaces, the frames the collision pass reads (before it)
//   rs_prepare_kernel : dynamics and rows from the env's contacts   (rs_step.metal rs_prepare)
//   rs_newton_kernel  : Newton                                       (rs_newton)
//   rs_finish_kernel  : noslip, implicitfast                         (rs_finish)
// One SIMD group per env and threadgroup. Its small matrices and vectors (the work area) live in
// device scratch at SC_W, like the constraint rows: these kernels are latency-bound, and a
// threadgroup copy of the work area capped how many SIMD groups fit a GPU core (step time grew
// in proportion to its size; bench/PERFORMANCE.md). Status per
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

kernel void rs_kin_kernel(RS_ARGS) {
    uint e = t / LANES;
    if (e >= p.n_env) return;
    rs_kinematics(st + (size_t)e * ST_STRIDE, sc + (size_t)e * SC_STRIDE, frames, p.n_env, e, lane);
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
static_assert(36 >= RC_CW, "sort_contacts borrows SC_HC, which the step fills after the rows are built");

kernel void rs_prepare_kernel(RS_ARGS) {
    RS_ENV
    if (status[e] != RS_OK) return;   // a failed env stays stopped until the host sets it again
    uint n = atomic_load_explicit(counts + e, memory_order_relaxed);
    if (n > p.max_con) { if (lane == 0) status[e] = RS_CONTACTS_OVERFLOW; return; }
    device float *con = contacts + (size_t)RC_CW * e * p.max_con;
    sort_contacts(con, sce + SC_HC, int(n), lane);
    int s = rs_prepare(ste, sce, J, work, con, int(n), lane);
    if (lane == 0) status[e] = s;
}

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

#if RS_TINY_NO_CONTACT
struct TinyStepParams { uint n_env; uint steps; };

kernel void rs_tiny_step_kernel(
    device float *frames [[buffer(17)]], const device float *contacts [[buffer(20)]],
    device float *st [[buffer(27)]], device float *sc [[buffer(28)]],
    device int *status [[buffer(29)]], constant TinyStepParams &p [[buffer(30)]],
    uint e [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    if (status[e] != RS_OK) return;
    device float *ste = st + (size_t)e * ST_STRIDE;
    device float *sce = sc + (size_t)e * SC_STRIDE;
    for (uint step = 0; step < p.steps; ++step) {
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
#endif
