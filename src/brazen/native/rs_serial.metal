// Specialize the same kinematics, dynamics and factorization for one independent
// environment per lane. No inter-lane communication or global scratch traffic.
namespace serial {
#pragma push_macro("LANES")
#pragma push_macro("SYNC")
#pragma push_macro("SC_INER")
// No constraint storage in thread-local scratch. Inertia follows kinematics.
#undef SC_INER
#define SC_INER SC_J
#undef LANES
#define LANES 1
#undef SYNC
#define SYNC()
#define device thread
inline float3 ld3(const thread float *a) { return float3(a[0], a[1], a[2]); }
inline void st3(thread float *a, float3 v) { a[0] = v.x; a[1] = v.y; a[2] = v.z; }
