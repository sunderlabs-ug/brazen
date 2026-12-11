// Accumulate each subtree in link order. Inertia adds the parent first, forces
// add it last. Keep this distinction to preserve the float32 summation order.
template <int WIDTH, bool INERTIA>
inline void gather_children(const device float *src, device float *dst, uint lane) {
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
