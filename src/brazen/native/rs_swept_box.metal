// One fixed/free box pair, with a common orientation and negligible rotation within the step.
// Slab intersection gives the first overlap under translation. The normal row consumes the
// positive initial gap, while contact points are mapped from impact back to the moving box.
kernel void rs_swept_box_kernel(SCENE_ARGS, const device float *st [[buffer(27)]],
                              const device int *status [[buffer(29)]]) {
    uint e = t;
    if (e >= p.n_env || status[e] != RS_OK) return;
    const device float *vel = st + (size_t)e * ST_STRIDE + ST_QD + RS_SWEEP_DOF;
    if (sq(ld3(vel + 3) * DT) > 1e-12f) return;

    Geom fixed = scene_geom(geom_i, geom_f, frames, p.n_env, e, RS_SWEEP_FIXED);
    Geom moving = scene_geom(geom_i, geom_f, frames, p.n_env, e, RS_SWEEP_MOVING);
    if (sq(fixed.rot.r0 - moving.rot.r0) + sq(fixed.rot.r1 - moving.rot.r1)
        + sq(fixed.rot.r2 - moving.rot.r2) > 1e-10f) return;
    float3 start = rtmul(fixed.rot, moving.pos - fixed.pos);
    float3 travel = rtmul(fixed.rot, ld3(vel) * DT);
    float3 extent = fixed.size + moving.size;
    float enter = 0.0f, leave = 1.0f;
    int face = -1;
    for (int axis = 0; axis < 3; ++axis) {
        if (fabs(travel[axis]) < RC_MINVAL) {
            if (fabs(start[axis]) >= extent[axis]) return;
            continue;
        }
        float a = (-extent[axis] - start[axis]) / travel[axis];
        float b = (extent[axis] - start[axis]) / travel[axis];
        if (min(a, b) > enter) { enter = min(a, b); face = axis; }
        leave = min(leave, max(a, b));
    }
    if (face < 0 || enter >= leave) return;

    float3 hit = start + travel * enter;
    float3 lo = max(-fixed.size, hit - moving.size), hi = min(fixed.size, hit + moving.size);
    int a = (face + 1) % 3, b = (face + 2) % 3;
    if (lo[a] >= hi[a] || lo[b] >= hi[b]) return;
    float sign = sgn1(start[face]);
    float3 normal = float(RS_SWEEP_ORDER) * sign * rcol(fixed.rot, face);
    float gap = fabs(start[face]) - extent[face];
    if (gap <= 0.0f) return;
    PairContacts contacts_out;
    contacts_out.n = 0;
    contacts_out.tangent = float3(0.0f);
    for (int corner = 0; corner < 4; ++corner) {
        float3 point;
        point[face] = sign * fixed.size[face];
        point[a] = (corner & 1) ? hi[a] : lo[a];
        point[b] = (corner & 2) ? hi[b] : lo[b];
        float3 pos = fixed.pos + rmul(fixed.rot, point - travel * enter);
        np_add(contacts_out, gap, pos, normal, RC_FMAX);
    }
    write_contacts(contacts_out, counts, contacts, p.max_con, e, RS_SWEEP_PAIR);
}
