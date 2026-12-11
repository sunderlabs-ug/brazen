// CPU build of the float32 step kernels (one lane) for checking them against the float64
// golden; the model header (rs_model.h, brazen/gpu_model.py) is generated per model.
#include "rc_cpu.h"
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

extern "C" {
int rs_sizes(int *out) { out[0] = ST_STRIDE; out[1] = SC_STRIDE; out[2] = TW_SIZE; return 0; }
int rs_offsets(int *o) {
    int v[] = {SC_R, SC_P, SC_S, SC_ORIGIN, SC_J, SC_AREF, SC_D, SC_KIND, SC_FORCE, SC_COUNT,
               SC_QDER, TW_M, TW_SMOOTH, TW_BIAS, TW_A0, TW_QACC, TW_GRAD};
    for (int i = 0; i < (int)(sizeof(v) / sizeof(int)); ++i) o[i] = v[i];
    return 0;
}
// geom poses (NG x 12) after kinematics, for the CPU collision
void rs_kin(const float *st, float *sc, float *xpose) {
    float frames[12 * (NL + 1)];
    rs_kinematics(st, sc, frames, 1, 0, 0);
    rs_geom_poses(frames, xpose);
}
// the screw engagement alone (rs_screw.metal), for checking it against a host-side reference
void rs_screws(float *st) { screw_update(st, 0); }
// w: the threadgroup work area (TW_SIZE floats), kept by the caller for inspection
int rs_one_step(float *st, float *sc, float *w, const float *contacts, int ncon) { return rs_step(st, sc, sc + SC_J, w, contacts, ncon, 0); }
}
