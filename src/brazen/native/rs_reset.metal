// Each SIMD group restores one selected row from [mask, state...] packed by MLX.
// Rigid state includes warmstart, actuation, screw flags and per-env parameters.
// Recompute poses without advancing time. Dynamics and contacts are initially empty.
kernel void rs_mlx_reset(const device float *input [[buffer(0)]],
                         device float *frames [[buffer(17)]], device uint *counts [[buffer(18)]],
                         device float *contacts [[buffer(20)]], device float *st [[buffer(27)]],
                         device float *sc [[buffer(28)]], device int *status [[buffer(29)]],
                         constant ulong2 &layout [[buffer(30)]],
                         uint e [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    size_t n = layout.y / ST_STRIDE;
    const device float *src = input + layout.x + (size_t)e * (ST_STRIDE + 1);
    if (e >= n || src[0] == 0.0f) return;
    device float *s = st + (size_t)e * ST_STRIDE;
    device float *scratch = sc + (size_t)e * SC_STRIDE;
    _Pragma("nounroll")
    for (int i = lane; i < ST_STRIDE; i += LANES) s[i] = i < ST_STATS ? src[i + 1] : 0.0f;
    _Pragma("nounroll")
    for (int i = lane; i < SC_STRIDE; i += LANES) scratch[i] = 0.0f;
    _Pragma("nounroll")
    for (int i = lane; i < MAXCON * RC_CW; i += LANES) contacts[(size_t)e * MAXCON * RC_CW + i] = 0.0f;
    if (!lane) { counts[e] = 0; status[e] = RS_OK; }
    SYNC();
#if RS_LOCAL
    threadgroup float poses[26 * NL];
#else
    device float *poses = scratch;
#endif
    compute_poses(poses, s, scratch, frames, uint(n), e, lane);
}
