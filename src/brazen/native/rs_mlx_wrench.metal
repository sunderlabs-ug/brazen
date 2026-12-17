// MLX kernel body. Match layout_contacts: inactive slots have no SC_CON or
// force rows. Positive-distance swept box contacts are the only exception.
uint e = thread_position_in_grid.x;
if (status[e] != 0 || counts[e] > uint(slots_shape[1])) {
    for (uint i = 0; i < 6; ++i) result[6 * e + i] = as_type<float>(0x7fc00000u);
    return;
}
float3 force(0), torque(0);
uint active = 0;
float3 about = float3(site[3*e], site[3*e+1], site[3*e+2]);
for (uint j = 0; j < counts[e]; ++j) {
    auto ct = slots + e * slots_strides[0] + j * 14;
    int k = as_type<int>(ct[13]);
    if (!(ct[0] < margin[k] || (k == SWEEP && ct[0] > 0))) continue;
    auto cd = rows + e * rows_strides[0] + active++ * 8;
    if (weight[k] == 0) continue;
    auto f = forces + e * forces_strides[0] + uint(cd[0]);
    int dim = int(cd[1]);
    float w[6] = {};
    if (PYRAMID && dim > 1) {
        for (int r = 1; r < dim; ++r) {
            float a = f[2*r-2], b = f[2*r-1];
            w[0] += a + b;
            w[r] = (a - b) * cd[2+r];
        }
    } else {
        for (int r = 0; r < dim; ++r) w[r] = f[r];
    }
    float3 F(0), T(0);
    for (int r = 0; r < 3; ++r) {
        float3 axis = float3(ct[4+3*r], ct[5+3*r], ct[6+3*r]);
        F += axis * w[r];
        T += axis * w[3+r];
    }
    float3 p = float3(ct[1], ct[2], ct[3]);
    force += weight[k] * F;
    torque += weight[k] * (T + metal::cross(p - about, F));
}
for (uint i = 0; i < 3; ++i) {
    result[6 * e + i] = force[i];
    result[6 * e + i + 3] = torque[i];
}
