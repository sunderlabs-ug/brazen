// Flop-counting CPU build of the narrowphase (same source as the Metal library): the kernels'
// float becomes a counting scalar (rc_count.h), for the op-count side of the roofline.
#include "rc_count.h"
#define thread
#define device
#define constant const
typedef uint32_t uint;
typedef unsigned char uchar;
struct float3 {
    float x, y, z;
    float3() : x(0.0f), y(0.0f), z(0.0f) {}
    explicit float3(float s) : x(s), y(s), z(s) {}
    float3(float a, float b, float c) : x(a), y(b), z(c) {}
};
typedef float3 packed_float3;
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
#include "rc_vec.metal"
#include "rc_support.metal"
#include "rc_gjk.metal"
#include "rc_gjk_loop.metal"
#include "rc_epa.metal"
#include "rc_epa_loop.metal"
#include "rc_features.metal"
#include "rc_clip.metal"
#include "rc_touch.metal"
#include "rc_ccd.metal"
#include "rc_boxbox.metal"
#include "rc_boxbox_edge.metal"
#include "rc_prim.metal"
#include "rc_capbox.metal"
#include "rc_planemesh.metal"
#include "rc_narrow.metal"
#undef float
extern "C" {
// Same inputs as rc_narrowphase; returns the flop count of the call and writes the contact count.
long long rc_count(const Real *vert, const int *vertadr, const int *vertnum, const int *graphadr, const int *graph,
                   const int *polyadr, const Real *polynormal, const int *polyvertadr, const int *polyvertnum,
                   const int *polyvert, const int *polymapadr, const int *polymapnum, const int *polymap,
                   const int *gi, const Real *gf, float margin, float gap, float tol, int iterations, int *n) {
    Meshes M = {vert, vertadr, vertnum, graphadr, graph, polyadr, polynormal, polyvertadr, polyvertnum, polyvert,
                polymapadr, polymapnum, polymap};
    Geom g[2];
    for (int k = 0; k < 2; ++k) {
        const Real *f = gf + 16 * k;
        g[k].type = gi[2 * k]; g[k].mesh = gi[2 * k + 1];
        g[k].pos = float3(f[0], f[1], f[2]);
        g[k].rot.r0 = float3(f[3], f[4], f[5]); g[k].rot.r1 = float3(f[6], f[7], f[8]); g[k].rot.r2 = float3(f[9], f[10], f[11]);
        g[k].size = float3(f[12], f[13], f[14]); g[k].rbound = f[15]; ccd_reset(g[k], 0.0f);
    }
    RC_FLOPS = 0;
    PairContacts C = narrowphase(M, g[0], g[1], margin, gap, tol, iterations);
    *n = C.n;
    return RC_FLOPS;
}
}
