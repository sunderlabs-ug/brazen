"""One MuJoCo implicitfast (or Euler) step of a TreeModel in float64 (golden for the GPU step).

smooth forces -> unconstrained acceleration a0 -> constraint rows (contacts given by the
caller) -> Newton solve with M -> implicitfast: (M - dt qDeriv) qacc = qfrc_smooth +
qfrc_constraint, qDeriv = -diag(damping) + moment^T diag(d force / d velocity) moment kept on
M's sparsity pattern (m_pattern) -> semi-implicit Euler, quaternions integrated. MuJoCo's Euler
integrator is the same with qDeriv = -diag(damping) ((M + dt D) qacc = qfrc, mj_EulerSkip).
Standalone free bodies get their 6x6 block re-solved with the gyroscopic derivative (gyro.py),
as MuJoCo 4's implicitfast does. With noslip_iterations > 0 the friction forces get MuJoCo's
noslip post-pass (noslip.py) before the step.
"""
import numpy as np

from . import dynamics as dyn
from . import kinematics as kin
from .constraints import build_rows
from .jacobian import connect_jdot
from .gyro import apply as gyro
from .newton import solve
from .noslip import noslip


def m_pattern(tm):
    """Structural non-zeros of M (dofs on one root path). MuJoCo stores qDeriv in M's sparsity
    pattern, so the tendon actuator's coupling of the two sibling finger dofs is dropped
    (checked: keeping it misses mj_step by 3e-3 in finger velocity, dropping it matches to 5e-14)."""
    mask = np.eye(tm.nv, dtype=bool)
    for i in range(tm.nv):
        j = tm.dofs.parent[i]
        while j >= 0:
            mask[i, j] = mask[j, i] = True
            j = tm.dofs.parent[j]
    return mask


def forward(tm, q, qd, ctrl, mocap_pos, mocap_quat, contacts, impratio, eq_active=None, frictionloss=None,
            limited=None):
    """Dict with M, qfrc_smooth, qacc_smooth, constraint qacc and forces, rows, qDeriv."""
    R, p, axis, anchor = kin.link_poses(tm, q, mocap_pos, mocap_quat)
    S = kin.subspaces(tm, R, p, axis, anchor)
    M = dyn.mass_matrix(tm, R, p, S)
    qfrc_act, _, moment, dforce = dyn.actuation(tm, q, qd, ctrl)
    passive = dyn.gravcomp(tm, R, p, S) + dyn.spring_damper(tm, q, qd)
    bias = dyn.bias(tm, R, p, S, qd)
    smooth = qfrc_act + passive - bias
    a0 = np.linalg.solve(M, smooth)
    rows = build_rows(tm, q, qd, R, p, S, contacts, impratio, connect_jdot(tm, R, p, S, qd), eq_active, frictionloss,
                      limited)
    J, aref, D, kind, fl = rows.arrays(tm.nv)
    qacc, force, qfrc_c, iters = solve(M, a0, J, aref, D, kind, fl, rows.contacts)
    if tm.noslip_iterations > 0 and len(D):
        force, _ = noslip(M, a0, J, aref, D, kind, fl, rows.contacts, force, tm.noslip_iterations, tm.noslip_tolerance,
                          tm.dofs.parent, tm.islands, rows.pyramids)
        qfrc_c = J.T @ force
        qacc = np.linalg.solve(M, qfrc_c) + a0
    qderiv = -np.diag(tm.dofs.damping) * tm.eulerdamp if tm.euler else \
        (-np.diag(tm.dofs.damping) + moment.T @ (dforce[:, None] * moment)) * m_pattern(tm)
    return dict(M=M, qfrc_smooth=smooth, qacc_smooth=a0, qacc=qacc, efc_force=force, qfrc_constraint=qfrc_c,
                qderiv=qderiv, iterations=iters, R=R, p=p, qfrc_bias=bias)


def step(tm, q, qd, ctrl, mocap_pos, mocap_quat, contacts, impratio, eq_active=None, frictionloss=None, limited=None):
    """(q, qd, forward dict) after one implicitfast step (eq_active, frictionloss, limited: see build_rows)."""
    f = forward(tm, q, qd, ctrl, mocap_pos, mocap_quat, contacts, impratio, eq_active, frictionloss, limited)
    dt = tm.timestep
    qfrc = f['qfrc_smooth'] + f['qfrc_constraint']
    qacc = np.linalg.solve(f['M'] - dt * f['qderiv'], qfrc)
    if not tm.euler:
        qacc = gyro(tm, f['R'], qd, qacc, f['M'], f['qderiv'], qfrc, dt)
    qd1 = qd + dt * qacc
    return kin.integrate_pos(tm, q, qd1, dt), qd1, f
