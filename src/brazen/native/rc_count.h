// Flop-counting scalar for the CPU build: every +, -, *, /, sqrt, fma on the kernel's floats
// is counted (fma as 2), comparisons are not.
#include <cmath>
#include <cstdint>
static long long RC_FLOPS = 0;
struct Real {
    float v;
    Real() : v(0.0f) {}
    Real(float x) : v(x) {}
    Real(double x) : v((float)x) {}
    Real(int x) : v((float)x) {}
    Real(unsigned x) : v((float)x) {}
    Real(long x) : v((float)x) {}
    explicit operator int() const { return (int)v; }
};
#define RBIN(op) \
  static inline Real operator op(Real a, Real b) { ++RC_FLOPS; return Real(a.v op b.v); } \
  static inline Real operator op(Real a, float b) { ++RC_FLOPS; return Real(a.v op b); } \
  static inline Real operator op(float a, Real b) { ++RC_FLOPS; return Real(a op b.v); } \
  static inline Real operator op(Real a, int b) { ++RC_FLOPS; return Real(a.v op b); } \
  static inline Real operator op(int a, Real b) { ++RC_FLOPS; return Real(a op b.v); }
RBIN(+) RBIN(-) RBIN(*) RBIN(/)
#define RCMP(op) \
  static inline bool operator op(Real a, Real b) { return a.v op b.v; } \
  static inline bool operator op(Real a, float b) { return a.v op b; } \
  static inline bool operator op(float a, Real b) { return a op b.v; } \
  static inline bool operator op(Real a, int b) { return a.v op b; } \
  static inline bool operator op(int a, Real b) { return a op b.v; }
RCMP(<) RCMP(>) RCMP(<=) RCMP(>=) RCMP(==) RCMP(!=)
static inline Real operator-(Real a) { return Real(-a.v); }
static inline Real &operator+=(Real &a, Real b) { a = a + b; return a; }
static inline Real &operator-=(Real &a, Real b) { a = a - b; return a; }
static inline Real &operator*=(Real &a, Real b) { a = a * b; return a; }
static inline Real &operator/=(Real &a, Real b) { a = a / b; return a; }
static inline Real sqrt(Real a) { ++RC_FLOPS; return Real(std::sqrt(a.v)); }
static inline Real abs(Real a) { return Real(std::fabs(a.v)); }
static inline Real fabs(Real a) { return Real(std::fabs(a.v)); }
static inline Real pow(Real a, Real b) { ++RC_FLOPS; return Real(std::pow(a.v, b.v)); }
static inline Real atan2(Real y, Real x) { ++RC_FLOPS; return Real(std::atan2(y.v, x.v)); }
static inline Real sin(Real a) { ++RC_FLOPS; return Real(std::sin(a.v)); }
static inline Real cos(Real a) { ++RC_FLOPS; return Real(std::cos(a.v)); }
static inline Real fma(Real a, Real b, Real c) { RC_FLOPS += 2; return Real(std::fma(a.v, b.v, c.v)); }
static inline Real min(Real a, Real b) { return a.v < b.v ? a : b; }
static inline float max(float a, float b) { return a > b ? a : b; }
static inline Real max(Real a, Real b) { return a.v > b.v ? a : b; }
static inline Real clamp(Real x, Real lo, Real hi) { return min(max(x, lo), hi); }
#define M_PI_F 3.14159265358979323846f
#define float Real
