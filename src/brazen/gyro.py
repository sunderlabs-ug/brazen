# Ported from MuJoCo 4.0.1, src/engine/engine_derivative.c (mj_isFreeBody, mjd_freeMhat,
# mjd_freeBias_vel, freeBias_vel_blocks), engine_forward.c (mj_implicitSkip, implicitfast) and
# engine_util_solve.c (mju_factorLU6, mju_solveLU6). Copyright 2021 DeepMind Technologies
# Limited. Licensed under the Apache License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0).
# Modified: translated to Python as the float64 golden for the GPU step; arithmetic order kept.
"""Gyroscopic derivatives of standalone free bodies under implicitfast (MuJoCo >= 3.11).

implicitfast leaves the velocity derivative of the bias force out of its symmetric solve. For
every standalone free body (a free joint whose tree has no other dofs) MuJoCo re-solves the
decoupled 6x6 block with that derivative put back: A = M - h qDeriv + h B, A qacc = qfrc, with
B = d qfrc_bias / d qvel of the rigid body. This replaced 3.10's implicit-midpoint rule."""
import numpy as np


def bias_vel(mass, R, Iw, s, w_local):
    """mjd_freeBias_vel: 6x6 d qfrc_bias / d qvel (linear columns zero). R: body rotation, Iw:
    world inertia about the centre of mass, s: centre of mass minus body origin (world)."""
    w = R @ w_local
    ws, Iww = np.cross(w, s), Iw @ w
    wds = w @ s
    K = np.array([[s[0] * w[0] - wds, s[0] * w[1] - ws[2], s[0] * w[2] + ws[1]],
                  [s[1] * w[0] + ws[2], s[1] * w[1] - wds, s[1] * w[2] - ws[0]],
                  [s[2] * w[0] - ws[1], s[2] * w[1] + ws[0], s[2] * w[2] - wds]])
    lin = K @ R
    C = np.zeros((3, 3))
    for c in range(3):
        sxk = [s[1] * K[2, c] - s[2] * K[1, c], s[2] * K[0, c] - s[0] * K[2, c], s[0] * K[1, c] - s[1] * K[0, c]]
        wxi = [w[1] * Iw[2, c] - w[2] * Iw[1, c], w[2] * Iw[0, c] - w[0] * Iw[2, c], w[0] * Iw[1, c] - w[1] * Iw[0, c]]
        C[0, c] = -mass * sxk[0] + wxi[0] + (Iww[2] if c == 1 else (-Iww[1] if c == 2 else 0.0))
        C[1, c] = -mass * sxk[1] + wxi[1] + (-Iww[2] if c == 0 else (Iww[0] if c == 2 else 0.0))
        C[2, c] = -mass * sxk[2] + wxi[2] + (Iww[1] if c == 0 else (-Iww[0] if c == 1 else 0.0))
    rot = R.T @ C @ R
    B = np.zeros((6, 6))
    B[:3, 3:] = -mass * lin
    B[3:, 3:] = rot
    return B


def solve_lu6(A, b):
    """mju_factorLU6 + mju_solveLU6 (partial pivoting); None when singular."""
    A, piv = np.array(A, float), list(range(6))
    for k in range(6):
        maxrow = k + int(np.argmax(np.abs(A[k:, k])))
        if abs(A[maxrow, k]) < 1e-15:
            return None
        if maxrow != k:
            piv[k] = maxrow
            A[[k, maxrow]] = A[[maxrow, k]]
        A[k + 1:, k] /= A[k, k]
        A[k + 1:, k + 1:] -= np.outer(A[k + 1:, k], A[k, k + 1:])
    x = np.array(b, float)
    for i in range(6):
        if piv[i] != i:
            x[i], x[piv[i]] = x[piv[i]], x[i]
        x[i] -= A[i, :i] @ x[:i]
    for i in range(5, -1, -1):
        x[i] = (x[i] - A[i, i + 1:] @ x[i + 1:]) / A[i, i]
    return x


def apply(tm, R, qd, qacc, M, qderiv, qfrc, dt):
    """qacc with every standalone free link's block re-solved with its gyroscopic derivative."""
    lk = tm.links
    out = qacc.copy()
    for k in np.flatnonzero(tm.free_bodies.eligible):
        d = lk.dofadr[k]
        blk = slice(d, d + 6)
        Rk = R[k]
        Iw = Rk @ lk.inertia[k] @ Rk.T
        s = Rk @ lk.com[k]
        A = M[blk, blk] - dt * qderiv[blk, blk] + dt * bias_vel(lk.mass[k], Rk, Iw, s, qd[d + 3:d + 6])
        x = solve_lu6(A, qfrc[blk])
        if x is not None:
            out[blk] = x
    return out
