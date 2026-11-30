# Ported from MuJoCo 3.10.0, src/engine/engine_forward.c (midpoint_eligible, midpoint_aligned,
# midpointNewton, mj_midpoint, midpoint) and engine_util_solve.c (mju_solve3). Copyright 2021
# DeepMind Technologies Limited. Licensed under the Apache License, Version 2.0
# (http://www.apache.org/licenses/LICENSE-2.0). Modified: translated to Python as the float64
# golden for the GPU step; arithmetic order kept.
"""Implicit-midpoint velocities of unconstrained free bodies under implicitfast.

MuJoCo 3.10's implicitfast replaces, for every free body that is a standalone 6-dof tree
without children and in no constraint, the rotational (and, when the centre of mass is off
the joint origin, also the translational) velocity update by the implicit midpoint rule of the
Euler rigid-body equation, solved by Newton's method in the principal frame. Positions then
advance with the midpoint velocity. This is what keeps a fast-spinning part (gyroscopic
torque) from gaining energy, and why mj_step differs from forward + Euler there."""
import math

import numpy as np


def _rot(v, q):
    """mji_rotVecQuat."""
    if q[0] == 1 and q[1] == 0 and q[2] == 0 and q[3] == 0:
        return list(v)
    t = [q[0] * v[0] + q[2] * v[2] - q[3] * v[1], q[0] * v[1] + q[3] * v[0] - q[1] * v[2],
         q[0] * v[2] + q[1] * v[1] - q[2] * v[0]]
    return [v[0] + 2 * (q[2] * t[2] - q[3] * t[1]), v[1] + 2 * (q[3] * t[0] - q[1] * t[2]),
            v[2] + 2 * (q[1] * t[1] - q[2] * t[0])]


def _neg(q):
    return [q[0], -q[1], -q[2], -q[3]]


def _mulq(a, b):
    return [a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3], a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
            a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1], a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0]]


def _cross(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def _norm(v):
    return math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])


def _solve3(A, b):
    M = [[A[0], A[1], A[2], b[0]], [A[3], A[4], A[5], b[1]], [A[6], A[7], A[8], b[2]]]
    for i in range(3):
        pivot = M[i][i]
        for j in range(i, 4):
            M[i][j] /= pivot
        for k in range(3):
            if k != i:
                f = M[k][i]
                for j in range(i, 4):
                    M[k][j] -= f * M[i][j]
    return [M[0][3], M[1][3], M[2][3]]


def _newton(inertia, w, tau, h):
    i2h = 2.0 / h
    dI = [inertia[2] - inertia[1], inertia[0] - inertia[2], inertia[1] - inertia[0]]
    i2hI = [i2h * inertia[0], i2h * inertia[1], i2h * inertia[2]]
    wm = list(w)
    resid = lambda x: [i2hI[k] * (x[k] - w[k]) + c - tau[k]  # noqa: E731
                       for k, c in enumerate(_cross(x, [inertia[0] * x[0], inertia[1] * x[1], inertia[2] * x[2]]))]
    for _ in range(100):
        Iw = [inertia[0] * wm[0], inertia[1] * wm[1], inertia[2] * wm[2]]
        f = resid(wm)
        fnorm = _norm(f)
        if fnorm < 1e-13 * (1 + i2h * _norm(Iw)):
            break
        J = [i2hI[0], wm[2] * dI[0], wm[1] * dI[0], wm[2] * dI[1], i2hI[1], wm[0] * dI[1], wm[1] * dI[2], wm[0] * dI[2], i2hI[2]]
        delta = _solve3(J, [-f[0], -f[1], -f[2]])
        step = 1.0
        for _ in range(20):
            wt = [wm[k] + step * delta[k] for k in range(3)]
            if _norm(resid(wt)) < fnorm:
                wm = wt
                break
            step *= 0.5
    return wm


def mj_midpoint(mass, inertia, ipos, iquat, xquat, qvel_old, qfrc, gravity, h):
    """Next velocity (6: linear world, angular body) and midpoint angular velocity (body)."""
    iqn = _neg(iquat)
    w, tau = _rot(qvel_old[3:], iqn), _rot(qfrc[3:], iqn)
    aligned = ipos[0] == 0 and ipos[1] == 0 and ipos[2] == 0
    if aligned:
        tau_com = tau
    else:
        rot_x2i = _mulq(iqn, _neg(xquat))
        force, r_com = _rot(qfrc[:3], rot_x2i), _rot(ipos, iqn)
        rxf = _cross(r_com, force)
        tau_com = [tau[k] - rxf[k] for k in range(3)]
    wm = _newton(inertia, w, tau_com, h)
    w_new = [2.0 * wm[k] - w[k] for k in range(3)]
    out = [0.0, 0.0, 0.0] + _rot(w_new, iquat)
    w_mid_body = _rot(wm, iquat)
    if aligned:
        return out
    v = _rot(qvel_old[:3], rot_x2i)
    wxr = _cross(w, r_com)
    vcom = [v[k] + wxr[k] for k in range(3)]
    i2h = 2.0 / h
    b = [force[k] / mass + i2h * vcom[k] for k in range(3)]
    if gravity is not None:
        g = _rot(gravity, rot_x2i)
        b = [b[k] + g[k] for k in range(3)]
    wn2 = wm[0] * wm[0] + wm[1] * wm[1] + wm[2] * wm[2]
    denom = i2h * i2h + wn2
    wdb = wm[0] * b[0] + wm[1] * b[1] + wm[2] * b[2]
    wxb = _cross(wm, b)
    vcom_mid = [(i2h * b[k] + (wdb / i2h) * wm[k] - wxb[k]) / denom for k in range(3)]
    wxr_mid = _cross(wm, r_com)
    v_new = [2.0 * (vcom_mid[k] - wxr_mid[k]) - v[k] for k in range(3)]
    wnorm = _norm(w_mid_body)
    axis = [x / wnorm for x in w_mid_body] if wnorm >= 1e-15 else [1.0, 0.0, 0.0]
    angle = h * wnorm
    qrot = [1.0, 0.0, 0.0, 0.0] if angle == 0 else [math.cos(angle * 0.5)] + [a * math.sin(angle * 0.5) for a in axis]
    xq_new = _mulq(xquat, qrot)
    out[:3] = _rot(_rot(v_new, iquat), xq_new)
    return out


def apply(tm, q, qd, qacc, qfrc_total, constrained, dt):
    """(qvel_new, qvel for position integration) after midpoint updates of eligible free links.
    qfrc_total: qfrc_smooth + qfrc_constraint + qfrc_bias; constrained: (L,) bool."""
    fb = tm.free_bodies
    qv_new, qv_mid = qd + dt * qacc, qd + dt * qacc
    for k in np.flatnonzero(fb.eligible & ~constrained):
        a, d = tm.links.qposadr[k], tm.links.dofadr[k]
        xq = q[a + 3:a + 7] / np.linalg.norm(q[a + 3:a + 7])
        new = mj_midpoint(fb.mass[k], list(fb.inertia[k]), list(fb.ipos[k]), list(fb.iquat[k]), list(xq),
                          list(qd[d:d + 6]), list(qfrc_total[d:d + 6]), list(tm.gravity) if fb.gravity else None, dt)
        start = 3 if not np.any(fb.ipos[k]) else 0
        for i in range(start, 6):
            qv_mid[d + i] = 0.5 * (new[i] + qd[d + i])
            qv_new[d + i] = new[i]
    return qv_new, qv_mid
