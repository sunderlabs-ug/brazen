// Float32 step of a rigid-body tree with contacts (golden: brazen/step.py): shared layout and
// helpers. Model tables and sizes come from the generated rs_model.h (brazen/gpu_model.py).
// One SIMD group (LANES lanes) per env: data-parallel loops stride over lanes, serial parts run
// on lane 0, and lanes meet at SYNC(). The CPU build runs the same code with one lane.
//   state (device):   q (NQ), qd (NV), ctrl (NU), mocap pos (3 NMOCAP), mocap quat (4 NMOCAP),
//                     actuator gain (NU) and bias (3 NU) (tasks change impedance at run time),
//                     applied wrench per link (6 NL: force, torque, world axes, at the link origin:
//                     MuJoCo's xfrc_applied moved there by the host), the solver's warmstart
//                     acceleration (NV, MuJoCo's qacc_warmstart: the last step's qacc), equality
//                     activity (NEQ, MuJoCo's d.eq_active), dof friction loss (NV) and joint-limit
//                     flags per link (NL) per env (screws switch all three), the heightfield tile (5),
//                     per pair sliding friction (NP), a base payload (1), stats (4)
//   scratch (device): link poses and motion, constraint rows (J row-major) and row work
//   work (device, SC_W): M and solver vectors, plus the factor for staged steps.
// DYN_NL and DYN_NV are zero when the fused kernels can omit device temporaries.
// Spatial vectors are (angular; linear) about the env-local origin: the origin of FOCUS_LINK
// at the start of the step (the world origin when FOCUS_LINK < 0), so positions stay small.
// Past 32 dofs (WIDE) a dof no longer has a SIMD lane of its own: dof masks span 2 or 4 words, rows'
// entries are read from memory instead of shuffled from their lane, and Newton builds H in the
// work area (rs_newton.hessian_grad) instead of a column per lane in registers.
#define WIDE (NV > 32)
static_assert(NV <= 128, "dof masks are at most 128 bits");
#if NV > 64
struct dmask { ulong lo, hi; };
inline dmask link_mask(int k) { return {L_DOFMASK[2 * k], L_DOFMASK[2 * k + 1]}; }
inline dmask DBIT(int i) {
    ulong b = ulong(1) << (i & 63);
    return {i < 64 ? b : 0ul, i < 64 ? 0ul : b};
}
inline uint has_dof(dmask m, int i) { return uint((i < 64 ? m.lo : m.hi) >> (i & 63)) & 1u; }
inline dmask merge_mask(dmask a, dmask b) { return {a.lo | b.lo, a.hi | b.hi}; }
inline bool any_dof(dmask m) { return (m.lo | m.hi) != 0; }
inline int first_dof(dmask m) { return m.lo ? int(ctz(m.lo)) : 64 + int(ctz(m.hi)); }
inline dmask drop_first(dmask m) {
    if (m.lo) m.lo &= m.lo - 1;
    else m.hi &= m.hi - 1;
    return m;
}
#else
#if WIDE
typedef ulong dmask;
#else
typedef uint dmask;
#endif
inline dmask link_mask(int k) { return L_DOFMASK[k]; }
inline dmask DBIT(int i) { return dmask(1) << i; }
inline uint has_dof(dmask m, int i) { return uint(m >> i) & 1u; }
inline dmask merge_mask(dmask a, dmask b) { return a | b; }
inline bool any_dof(dmask m) { return m != 0; }
inline int first_dof(dmask m) { return int(ctz(m)); }
inline dmask drop_first(dmask m) { return m & (m - 1); }
#endif
#ifdef __METAL_VERSION__
#define LANES 32
#ifndef SYNC_FLAGS
#define SYNC_FLAGS mem_flags::mem_threadgroup | mem_flags::mem_device
#endif
#define SYNC() simdgroup_barrier(SYNC_FLAGS)
inline float lsum(float x) { return simd_sum(x); }
inline float lmax(float x) { return simd_max(x); }
inline float lfirst(float x) { return simd_broadcast_first(x); }
inline uint lballot(bool p) { return uint(simd_vote::vote_t(simd_ballot(p))); }
inline uint lor(uint x) { return simd_or(x); }
#if WIDE
inline ulong or64(ulong x) { return (ulong(simd_or(uint(x >> 32))) << 32) | ulong(simd_or(uint(x))); }
#if NV > 64
inline dmask dor(dmask x) { return {or64(x.lo), or64(x.hi)}; }
#else
inline dmask dor(dmask x) { return or64(x); }
#endif
inline float lrow(float mine, const device float *row, int i) { return row[i]; }
inline dmask row_dofs(const device float *row, uint lane) {
    dmask m = {};
    for (int i = 0; i < NV; ++i) if (row[i] != 0.0f) m = merge_mask(m, DBIT(i));
    return m;
}
#else
inline dmask dor(dmask x) { return simd_or(x); }
// entry i of a row whose entry `mine` this lane holds (lane i holds entry i)
inline float lrow(float mine, const device float *row, int i) { return simd_shuffle(mine, ushort(i)); }
// bit i set where the row's dof i is nonzero (lane i reads entry i)
inline dmask row_dofs(const device float *row, uint lane) {
    return uint(simd_vote::vote_t(simd_ballot(int(lane) < NV && row[min(int(lane), NV - 1)] != 0.0f)));
}
#endif
#else
#define LANES 1
#define SYNC()
inline float lsum(float x) { return x; }
inline float lmax(float x) { return x; }
inline float lfirst(float x) { return x; }
inline float lrow(float mine, const device float *row, int i) { return row[i]; }
inline uint lballot(bool p) { return p ? 1u : 0u; }
inline uint lor(uint x) { return x; }
inline dmask dor(dmask x) { return x; }
inline dmask row_dofs(const device float *row, uint lane) {
    dmask m = {};
    for (int i = 0; i < NV; ++i) if (row[i] != 0.0f) m = merge_mask(m, DBIT(i));
    return m;
}
#endif
#define TG device   // the work area lives in device scratch (rs_kernels.metal)
#if WIDE
#define UNROLL8 _Pragma("nounroll")
#else
#define UNROLL8 _Pragma("unroll 8")
#endif
// where a Hessian column is built: registers, or (WIDE on the GPU) a row of TW_L, H being symmetric
#if WIDE && defined(__METAL_VERSION__)
#define HCOL device
#else
#define HCOL thread
#endif
#if WIDE   // the Metal compiler took minutes over NV-long loops unrolled past 32 dofs (even unasked)
#define UNROLL_FULL _Pragma("nounroll")
#else
#define UNROLL_FULL _Pragma("unroll")
#endif

// Explicit Euler can recycle link-local scratch in each dispatch.
#if RS_FUSED_SOLVE && defined(__METAL_VERSION__)
#define RS_LOCAL 1
#define RS_DYN threadgroup
inline float3 ld3(const threadgroup float *a) { return float3(a[0], a[1], a[2]); }
inline void st3(threadgroup float *a, float3 v) { a[0] = v.x; a[1] = v.y; a[2] = v.z; }
#else
#define RS_LOCAL 0
#define RS_DYN device
#endif

#define ST_Q 0
#define ST_QD (ST_Q + NQ)
#define ST_CTRL (ST_QD + NV)
#define ST_MPOS (ST_CTRL + NU)
#define ST_MQUAT (ST_MPOS + 3 * NMOCAP)
#define ST_GAIN (ST_MQUAT + 4 * NMOCAP)
#define ST_BIAS (ST_GAIN + NU)
#define ST_XFRC (ST_BIAS + 3 * NU)
#define ST_WARM (ST_XFRC + 6 * NL)
#define ST_EQACT (ST_WARM + NV)
#define ST_FRIC (ST_EQACT + NEQ)
#define ST_LIM (ST_FRIC + NV)
#define ST_HF (ST_LIM + NL)            // heightfield tile: c0, r0, MuJoCo heightfield frame origin (3)
#define ST_PFRIC (ST_HF + 5)           // per pair sliding friction (PAIR_FRICTION models)
#define ST_PAYLOAD (ST_PFRIC + (PAIR_FRICTION ? NP : 0))   // mass added at PAYLOAD_LINK's body centre of mass
#define ST_LMASS (ST_PAYLOAD + 1)      // LINK_DR models: per-env link mass (NL), centre of mass (3 NL), dof armature (NV)
#define ST_LCOM (ST_LMASS + (LINK_DR ? NL : 0))
#define ST_ARM (ST_LCOM + (LINK_DR ? 3 * NL : 0))
// Newton iterations, rows, contacts, noslip sweeps of the last step; then the Newton solves since
// the state was set that ended without passing the gradient test
#define ST_STATS (ST_ARM + (LINK_DR ? NV : 0))
#define ST_STRIDE (ST_STATS + 5)

#define SC_R 0
#define SC_P (SC_R + 9 * NL)
#define SC_AXIS (SC_P + 3 * NL)
#define SC_ANCHOR (SC_AXIS + 3 * NL)
#define SC_S (SC_ANCHOR + 3 * NL)
#define SC_ORIGIN (SC_S + 6 * NV)
#define SC_V (SC_ORIGIN + 4)                // link spatial velocities (6 NL)
#define SC_ACC (SC_V + 6 * NL)              // link velocity-product accelerations, gravity-free (6 NL)
// J (MAXROWS x NV, row-major). Noslip reads J directly after Newton.
#define SC_J (SC_ACC + 6 * NL)              // J_COPIES NV MAXROWS
#define SC_AREF (SC_J + J_COPIES * MAXROWS * NV)
#define SC_D (SC_AREF + MAXROWS)
#define SC_FL (SC_D + MAXROWS)
#define SC_KIND (SC_FL + MAXROWS)
#define SC_FORCE (SC_KIND + MAXROWS)
#define SC_JA (SC_FORCE + MAXROWS)          // J a - aref
#define SC_JD (SC_JA + MAXROWS)             // J d
#define SC_FN (SC_JD + MAXROWS)             // Newton's forces (noslip changes SC_FORCE)
#define SC_CON (SC_FN + (NOSLIP_IT ? MAXROWS : 0))            // per contact: first row, dim, mu, friction 5
#define SC_ZONE (SC_CON + 8 * MAXCON)       // per contact: cone zone at the current iterate
#define SC_HC (SC_ZONE + MAXCON)            // per contact: cone Hessian block (6 x 6) in the surface zone
#define SC_XA (SC_HC + HC_STRIDE * MAXCON)         // per row: Hessian weight / noslip work
#define SC_INER (SC_XA + MAXROWS)           // per link: m, h 3, I 9 about the origin
#define SC_COMP (SC_INER + 13 * DYN_NL)         // composite (subtree) inertias
#define SC_F (SC_COMP + 13 * DYN_NL)            // per link: RNEA force 6, gravity compensation force 6
#define SC_MOM (SC_F + 12 * DYN_NL)             // actuator moment arms (NU x NV)
#define SC_DF (SC_MOM + MOM_ROWS * NV)            // d actuator force / d velocity (NU)
#define SC_QDER (SC_DF + NU)              // qDeriv (NV x NV)
#define SC_COUNT (SC_QDER + DYN_NV * NV)               // rows, cones (0 when pyramidal), contacts, friction rows
#define SC_W (SC_COUNT + 4)                // the work area between the GPU step kernels (TW_SIZE)
#define SC_STRIDE (SC_W + TW_SIZE)

#define TW_M 0
#define TW_L (TW_M + NV * NV)               // Cholesky factors (built and factored in place), noslip's M^-1
#define TW_SMOOTH (TW_L + DYN_NV * NV)
#define TW_BIAS (TW_SMOOTH + NV)
#define TW_A0 (TW_BIAS + NV)
#define TW_QACC (TW_A0 + NV)
#define TW_GRAD (TW_QACC + NV)               // gradient; after the solve: J' f (qfrc_constraint)
#define TW_DIR (TW_GRAD + NV)
#define TW_TMP (TW_DIR + NV)
#define TW_U (TW_TMP + NV)
#define TW_COL (TW_U + NV)                   // 6 NV: columns M^-1 J_r' of a noslip block
#define TW_SCALAR (TW_COL + 6 * DYN_NV)          // 32 shared scalars
#define TW_SIZE (TW_SCALAR + 32)

#define R_EQUALITY 0
#define R_FRICTION 1
#define R_LIMIT 2
#define R_CONTACT 3
#define J_FREE 0
#define J_BALL 1
#define J_SLIDE 2
#define J_HINGE 3

// row-major 3x3 helpers on flat arrays
inline float3 m3v(thread const float *m, float3 v) {
    return float3(m[0] * v.x + m[1] * v.y + m[2] * v.z, m[3] * v.x + m[4] * v.y + m[5] * v.z, m[6] * v.x + m[7] * v.y + m[8] * v.z);
}
inline float3 ld3(const device float *a) { return float3(a[0], a[1], a[2]); }
inline float3 lc3(constant float *a) { return float3(a[0], a[1], a[2]); }
inline void st3(device float *a, float3 v) { a[0] = v.x; a[1] = v.y; a[2] = v.z; }

// R (row-major 9) of a unit quaternion (w, x, y, z), normalized first.
inline void quat_mat(float w, float x, float y, float z, thread float *R) {
    float n = 1.0f / sqrt(w * w + x * x + y * y + z * z);
    w *= n; x *= n; y *= n; z *= n;
    R[0] = 1 - 2 * (y * y + z * z); R[1] = 2 * (x * y - z * w); R[2] = 2 * (x * z + y * w);
    R[3] = 2 * (x * y + z * w); R[4] = 1 - 2 * (x * x + z * z); R[5] = 2 * (y * z - x * w);
    R[6] = 2 * (x * z - y * w); R[7] = 2 * (y * z + x * w); R[8] = 1 - 2 * (x * x + y * y);
}

// quaternions (w, x, y, z) as float4 (x = w)
inline float4 qmul(float4 a, float4 b) {
    return float4(a.x * b.x - a.y * b.y - a.z * b.z - a.w * b.w, a.x * b.y + a.y * b.x + a.z * b.w - a.w * b.z,
                  a.x * b.z - a.y * b.w + a.z * b.x + a.w * b.y, a.x * b.w + a.y * b.z - a.z * b.y + a.w * b.x);
}
inline float4 axis_quat(float3 axis, float angle) {
    if (angle == 0.0f) return float4(1.0f, 0.0f, 0.0f, 0.0f);
    float s = sin(angle * 0.5f);
    return float4(cos(angle * 0.5f), axis.x * s, axis.y * s, axis.z * s);
}
// mju_quat2Vel (dt = 1): rotation axis (unit; x when the vector part vanishes) and angle in (-pi, pi]
inline float4 quat_axis_angle(float4 q) {
    float3 v = float3(q.y, q.z, q.w);
    float s = length(v), a = 2.0f * atan2(s, q.x);
    if (a > M_PI_F) a -= 2.0f * M_PI_F;
    float3 u = s >= 1e-15f ? v / s : float3(1.0f, 0.0f, 0.0f);
    return float4(u.x, u.y, u.z, a);
}
