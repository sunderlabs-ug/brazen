// Vector helpers of the rigid contact kernels. Plain C++ subset: the same text compiles as
// Metal and, with rc_cpu.h, as C++ for the CPU build (float3 there is a clang ext vector).
// Rotations are row-major 3x3 (struct Rot); world vector v = R * local.
#define RC_FMAX 1e30f
#define RC_MINVAL 1e-15f

struct Rot { float3 r0, r1, r2; };

inline float3 rmul(Rot R, float3 v) { return float3(dot(R.r0, v), dot(R.r1, v), dot(R.r2, v)); }
inline float3 rtmul(Rot R, float3 v) { return R.r0 * v.x + R.r1 * v.y + R.r2 * v.z; }
inline float3 rcol(Rot R, int k) { return k == 0 ? float3(R.r0.x, R.r1.x, R.r2.x) : (k == 1 ? float3(R.r0.y, R.r1.y, R.r2.y) : float3(R.r0.z, R.r1.z, R.r2.z)); }
inline float sgn1(float x) { return x < 0.0f ? -1.0f : 1.0f; }      // MuJoCo's support convention: +1 at 0
inline float sq(float3 v) { return dot(v, v); }
inline float comp(float3 v, int i) { return i == 0 ? v.x : (i == 1 ? v.y : v.z); }

// mju_makeFrame: normal, then the tangent hint t (if |t|^2 >= 0.25) or (0,1,0) or (0,0,1)
// orthogonalized, then their cross product.
inline Rot make_frame_t(float3 n, float3 t) {
    float3 a = n / sqrt(dot(n, n));
    float3 b = dot(t, t) >= 0.25f ? t : ((a.y > -0.5f && a.y < 0.5f) ? float3(0.0f, 1.0f, 0.0f) : float3(0.0f, 0.0f, 1.0f));
    b = b - a * dot(a, b);
    b = b / sqrt(dot(b, b));
    Rot F; F.r0 = a; F.r1 = b; F.r2 = cross(a, b);
    return F;
}
inline Rot make_frame(float3 n) { return make_frame_t(n, float3(0.0f)); }

// Contacts of one geom pair: depth, position and normal; the frame is built at write-out
// (mju_makeFrame) from the normal and the pair's tangent hint (plane-capsule: the capsule axis).
#define NP_MAX 8
struct PairContacts { int n; float dist[NP_MAX]; float3 pos[NP_MAX]; float3 normal[NP_MAX]; float3 tangent; };

inline void np_add(thread PairContacts &C, float d, float3 p, float3 normal, float limit) {
    if (C.n < NP_MAX && d < limit) { C.dist[C.n] = d; C.pos[C.n] = p; C.normal[C.n] = normal; C.n += 1; }
}
