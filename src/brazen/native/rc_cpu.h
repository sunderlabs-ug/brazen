// CPU build prelude for the rigid contact kernels: Metal address spaces defined away, and a
// float3 with the operators and builtins the kernels use from Metal.
#include <cmath>
#include <cstdint>
#include <cstddef>
using std::size_t;
#define thread
#define threadgroup
#define device
#define constant const
#define M_PI_F 3.14159265358979323846f
typedef uint32_t uint;
typedef unsigned char uchar;
struct float3 {
    float x, y, z;
    float3() : x(0.0f), y(0.0f), z(0.0f) {}
    explicit float3(float s) : x(s), y(s), z(s) {}
    float3(float a, float b, float c) : x(a), y(b), z(c) {}
};
typedef float3 packed_float3;
struct float4 {
    float x, y, z, w;
    float4() : x(0.0f), y(0.0f), z(0.0f), w(0.0f) {}
    float4(float a, float b, float c, float d) : x(a), y(b), z(c), w(d) {}
};
template <typename T, typename S> static inline T as_type(S s) { T t; static_assert(sizeof(T) == sizeof(S), "size"); __builtin_memcpy(&t, &s, sizeof(T)); return t; }
static inline float3 operator+(float3 a, float3 b) { return float3(a.x + b.x, a.y + b.y, a.z + b.z); }
static inline float3 operator-(float3 a, float3 b) { return float3(a.x - b.x, a.y - b.y, a.z - b.z); }
static inline float3 operator-(float3 a) { return float3(-a.x, -a.y, -a.z); }
static inline float3 operator*(float3 a, float s) { return float3(a.x * s, a.y * s, a.z * s); }
static inline float3 operator*(float s, float3 a) { return float3(a.x * s, a.y * s, a.z * s); }
static inline float3 operator*(float3 a, float3 b) { return float3(a.x * b.x, a.y * b.y, a.z * b.z); }
static inline float3 operator/(float3 a, float s) { return float3(a.x / s, a.y / s, a.z / s); }
static inline float3 operator+(float3 a, float s) { return float3(a.x + s, a.y + s, a.z + s); }
static inline float3 &operator+=(float3 &a, float3 b) { a = a + b; return a; }
static inline float3 &operator-=(float3 &a, float3 b) { a = a - b; return a; }
static inline float dot(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static inline float3 cross(float3 a, float3 b) { return float3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x); }
static inline float length(float3 a) { return std::sqrt(dot(a, a)); }
static inline float3 normalize(float3 a) { return a / std::sqrt(dot(a, a)); }
static inline float min(float a, float b) { return a < b ? a : b; }
static inline float max(float a, float b) { return a > b ? a : b; }
static inline int min(int a, int b) { return a < b ? a : b; }
static inline int max(int a, int b) { return a > b ? a : b; }
static inline float clamp(float v, float lo, float hi) { return min(max(v, lo), hi); }
static inline uint ctz(uint x) { return x ? (uint)__builtin_ctz(x) : 32u; }
static inline uint popcount(uint x) { return (uint)__builtin_popcount(x); }
typedef uint64_t ulong;
static inline ulong ctz(ulong x) { return x ? (ulong)__builtin_ctzll(x) : 64u; }
static inline ulong popcount(ulong x) { return (ulong)__builtin_popcountll(x); }
