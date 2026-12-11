// Flop-counting CPU build of the float32 step (same source as the Metal library): the kernels'
// float becomes a counting scalar (rc_count.h), for the op-count side of the roofline.
#include "rc_count.h"
#define thread
#define threadgroup
#define device
#define constant const
typedef uint32_t uint;
struct float3 {
    float x, y, z;
    float3() : x(0.0f), y(0.0f), z(0.0f) {}
    explicit float3(float s) : x(s), y(s), z(s) {}
    float3(float a, float b, float c) : x(a), y(b), z(c) {}
};
static inline float3 operator+(float3 a, float3 b) { return float3(a.x + b.x, a.y + b.y, a.z + b.z); }
static inline float3 operator-(float3 a, float3 b) { return float3(a.x - b.x, a.y - b.y, a.z - b.z); }
static inline float3 operator-(float3 a) { return float3(-a.x, -a.y, -a.z); }
static inline float3 operator*(float3 a, float s) { return float3(a.x * s, a.y * s, a.z * s); }
static inline float3 operator*(float s, float3 a) { return float3(a.x * s, a.y * s, a.z * s); }
static inline float3 operator*(float3 a, float3 b) { return float3(a.x * b.x, a.y * b.y, a.z * b.z); }
static inline float3 operator/(float3 a, float s) { return float3(a.x / s, a.y / s, a.z / s); }
static inline float dot(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static inline float3 cross(float3 a, float3 b) { return float3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x); }
static inline float length(float3 a) { return sqrt(dot(a, a)); }
static inline float3 normalize(float3 a) { return a / sqrt(dot(a, a)); }
static inline int min(int a, int b) { return a < b ? a : b; }
static inline int max(int a, int b) { return a > b ? a : b; }
static inline float3 &operator+=(float3 &a, float3 b) { a = a + b; return a; }
static inline float3 &operator-=(float3 &a, float3 b) { a = a - b; return a; }
static inline float3 operator+(float3 a, float s) { return float3(a.x + s, a.y + s, a.z + s); }
struct float4 {
    float x, y, z, w;
    float4() : x(0.0f), y(0.0f), z(0.0f), w(0.0f) {}
    float4(float a, float b, float c, float d) : x(a), y(b), z(c), w(d) {}
};
template <typename T, typename S> static inline T as_type(S s) { T t; static_assert(sizeof(T) == sizeof(S), "size"); __builtin_memcpy(&t, &s, sizeof(T)); return t; }
static inline uint ctz(uint x) { return x ? (uint)__builtin_ctz(x) : 32u; }
static inline uint popcount(uint x) { return (uint)__builtin_popcount(x); }
typedef uint64_t ulong;
static inline ulong ctz(ulong x) { return x ? (ulong)__builtin_ctzll(x) : 64u; }
static inline ulong popcount(ulong x) { return (ulong)__builtin_popcountll(x); }
#include <cstddef>
using std::size_t;
#include "rc_vec.metal"
#include "rs_model.h"
#include "rs_common.metal"
#include "rs_chol.metal"
#include "rs_kin.metal"
#include "rs_tree.metal"
#include "rs_dyn.metal"
#include "rs_rows.metal"
#include "rs_contacts.metal"
#include "rs_newton.metal"
#include "rs_solve.metal"
#include "rs_qcqp.metal"
#include "rs_noslip.metal"
#include "rs_integrate.metal"
#include "rs_screw.metal"
#include "rs_step.metal"
#undef float
extern "C" {
// One kinematics + step on float32 inputs; returns the flop count, writes the status and the
// flops per GPU kernel (kinematics, prepare, Newton, finish) into parts.
long long rs_count(const float *st_in, const float *contacts_in, int ncon, int st_n, int *status, long long *parts) {
    static Real st[1 << 12], sc[1 << 20], ct[1 << 16], xpose[1 << 16], w[1 << 14];
    for (int i = 0; i < st_n; ++i) st[i] = st_in[i];
    for (int i = 0; i < 14 * ncon; ++i) ct[i] = contacts_in[i];
    RC_FLOPS = 0;
    rs_kinematics(st, sc, xpose, 1, 0, 0);
    parts[0] = RC_FLOPS;
    int s = rs_prepare(st, sc, sc + SC_J, w, ct, ncon, 0);
    parts[1] = RC_FLOPS - parts[0];
    if (s == RS_OK) s = rs_newton(st, sc, sc + SC_J, w, 0);
    parts[2] = RC_FLOPS - parts[0] - parts[1];
    if (s == RS_OK) s = rs_finish(st, sc, sc + SC_J, w, 0);
    parts[3] = RC_FLOPS - parts[0] - parts[1] - parts[2];
    *status = s;
    return RC_FLOPS;
}
}
