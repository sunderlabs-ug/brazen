// CPU build of the rigid contact kernel functions (same source text as the Metal library),
// for checking the float32 narrowphase against the float64 golden without a GPU.
#include "rc_cpu.h"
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

static Geom load_geom(const int *ti, const float *f) {
    Geom g;
    g.type = ti[0]; g.mesh = ti[1];
    g.pos = float3(f[0], f[1], f[2]);
    g.rot.r0 = float3(f[3], f[4], f[5]); g.rot.r1 = float3(f[6], f[7], f[8]); g.rot.r2 = float3(f[9], f[10], f[11]);
    g.size = float3(f[12], f[13], f[14]); g.rbound = f[15];
    ccd_reset(g, 0.0f);
    return g;
}

extern "C" {
// geoms: ints (type, mesh) x2, floats (pos 3, rot 9, size 3, rbound) x2; out per contact (NP_MAX):
// dist, pos 3, frame 9 (row-major); returns n.
int rc_narrowphase(const float *vert, const int *vertadr, const int *vertnum, const int *graphadr, const int *graph,
                   const int *polyadr, const float *polynormal, const int *polyvertadr, const int *polyvertnum,
                   const int *polyvert, const int *polymapadr, const int *polymapnum, const int *polymap,
                   const int *gi, const float *gf, float margin, float gap, float tol, int iterations,
                   float *dist, float *pos, float *frame) {
    Meshes M = {vert, vertadr, vertnum, graphadr, graph, polyadr, polynormal, polyvertadr, polyvertnum, polyvert,
                polymapadr, polymapnum, polymap};
    Geom g1 = load_geom(gi, gf), g2 = load_geom(gi + 2, gf + 16);
    PairContacts C = narrowphase(M, g1, g2, margin, gap, tol, iterations);
    for (int i = 0; i < C.n; ++i) {
        dist[i] = C.dist[i];
        pos[3 * i] = C.pos[i].x; pos[3 * i + 1] = C.pos[i].y; pos[3 * i + 2] = C.pos[i].z;
        Rot F = make_frame_t(C.normal[i], C.tangent);
        float3 rows[3] = {F.r0, F.r1, F.r2};
        for (int k = 0; k < 3; ++k) {
            frame[9 * i + 3 * k] = rows[k].x; frame[9 * i + 3 * k + 1] = rows[k].y; frame[9 * i + 3 * k + 2] = rows[k].z;
        }
    }
    return C.n;
}

// A batch of pairs: per pair gi (type, mesh) x2, gf (pos 3, rot 9, size 3, rbound) x2, margin, gap and
// pair id; contacts (dist < margin + gap) as 14-float rows (dist, pos 3, frame 9, pair id bits) into
// out (capacity rows). Returns the row count, -2 on an EPA overflow, -3 when out is full.
int rc_narrow_batch(const float *vert, const int *vertadr, const int *vertnum, const int *graphadr, const int *graph,
                    const int *polyadr, const float *polynormal, const int *polyvertadr, const int *polyvertnum,
                    const int *polyvert, const int *polymapadr, const int *polymapnum, const int *polymap,
                    int n, const int *gi, const float *gf, const float *mg, const int *ids, float tol, int iterations,
                    float *out, int capacity) {
    Meshes M = {vert, vertadr, vertnum, graphadr, graph, polyadr, polynormal, polyvertadr, polyvertnum, polyvert,
                polymapadr, polymapnum, polymap};
    int rows = 0;
    for (int k = 0; k < n; ++k) {
        Geom g1 = load_geom(gi + 4 * k, gf + 32 * k), g2 = load_geom(gi + 4 * k + 2, gf + 32 * k + 16);
        PairContacts C = narrowphase(M, g1, g2, mg[2 * k], mg[2 * k + 1], tol, iterations);
        if (C.n == EPA_OVERFLOW) return -2;
        for (int i = 0; i < C.n; ++i) {
            if (rows == capacity) return -3;
            float *r = out + 14 * rows++;
            r[0] = C.dist[i]; r[1] = C.pos[i].x; r[2] = C.pos[i].y; r[3] = C.pos[i].z;
            Rot F = make_frame_t(C.normal[i], C.tangent);
            float3 fr[3] = {F.r0, F.r1, F.r2};
            for (int a = 0; a < 3; ++a) { r[4 + 3 * a] = fr[a].x; r[5 + 3 * a] = fr[a].y; r[6 + 3 * a] = fr[a].z; }
            __builtin_memcpy(r + 13, ids + k, 4);
        }
    }
    return rows;
}
}
