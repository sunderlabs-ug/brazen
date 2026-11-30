"""Float64 smooth dynamics of a TreeModel: CRBA, RNEA, gravity compensation, passive and
actuator forces, as MuJoCo computes them (golden for the float32 kernels).

Spatial algebra about the world origin: a link's inertia is
(m, h = m c, Ibar = I_c + m(|c|^2 E - c c^T)); for a motion (w, v) its momentum is
(Ibar w + h x v, m v - h x w). Composite inertias are plain subtree sums. The bias force
uses MuJoCo's dof-velocity terms (mj_comVel): cdof_dot = v x S with the link velocity
accumulated up to that dof, except that a free joint's rotations all see the velocity
after its translations and a ball joint's three rotations all see the velocity before them.
"""
import numpy as np

from . import force_limits
from .model import BALL, FREE, TRN_JOINT, WORLD
from .spatial import sub_quat


def inertias(tm, R, p):
    """Per link: mass, h = m c (world), Ibar about the world origin."""
    lk = tm.links
    m = lk.mass.copy()
    c = p + np.einsum('kij,kj->ki', R, lk.com)
    Ic = np.einsum('kij,kjl,kml->kim', R, lk.inertia, R)
    cc = np.einsum('ki,ki->k', c, c)
    Ibar = Ic + m[:, None, None] * (cc[:, None, None] * np.eye(3) - np.einsum('ki,kj->kij', c, c))
    return m, m[:, None] * c, Ibar


def momentum(m, h, Ibar, s):
    w, v = s[:3], s[3:]
    return np.r_[Ibar @ w + np.cross(h, v), m * v - np.cross(h, w)]


def cross_motion(a, b):
    return np.r_[np.cross(a[:3], b[:3]), np.cross(a[:3], b[3:]) + np.cross(a[3:], b[:3])]


def cross_force(a, f):
    return np.r_[np.cross(a[:3], f[:3]) + np.cross(a[3:], f[3:]), np.cross(a[:3], f[3:])]


def _subtree_sum(tm, x):
    out = np.array(x, np.float64)
    for k in reversed(range(len(tm.links.parent))):
        j = tm.links.parent[k]
        if j != WORLD:
            out[j] += out[k]
    return out


def mass_matrix(tm, R, p, S):
    """Joint-space inertia M (nv, nv) with armature (mj_crb + mj_fullM)."""
    m, h, Ibar = inertias(tm, R, p)
    m, h, Ibar = _subtree_sum(tm, m), _subtree_sum(tm, h), _subtree_sum(tm, Ibar)
    M = np.diag(tm.dofs.armature.astype(np.float64))
    for i in range(tm.nv):
        k = tm.dofs.link[i]
        F = momentum(m[k], h[k], Ibar[k], S[i])
        j = i
        while j >= 0:
            M[i, j] += S[j] @ F
            if j != i:
                M[j, i] = M[i, j]
            j = tm.dofs.parent[j]
    return M


def link_velocities(tm, S, qd):
    """Spatial velocity of every link (L, 6) and cdof_dot (nv, 6) as mj_comVel computes them."""
    lk = tm.links
    V, cdot = np.zeros((len(lk.parent), 6)), np.zeros((tm.nv, 6))
    for k in range(len(lk.parent)):
        v = np.zeros(6) if lk.parent[k] == WORLD else V[lk.parent[k]].copy()
        d = lk.dofadr[k]
        if lk.jnt_type[k] == FREE:
            v += S[d:d + 3].T @ qd[d:d + 3]
            for i in range(d + 3, d + 6):
                cdot[i] = cross_motion(v, S[i])
            v += S[d + 3:d + 6].T @ qd[d + 3:d + 6]
        elif lk.jnt_type[k] == BALL:
            for i in range(d, d + 3):
                cdot[i] = cross_motion(v, S[i])
            v += S[d:d + 3].T @ qd[d:d + 3]
        else:
            for i in range(d, d + lk.dofnum[k]):
                cdot[i] = cross_motion(v, S[i])
                v += S[i] * qd[i]
        V[k] = v
    return V, cdot


def bias(tm, R, p, S, qd):
    """qfrc_bias: Coriolis, centrifugal and full gravity (RNEA with qacc = 0)."""
    lk = tm.links
    m, h, Ibar = inertias(tm, R, p)
    V, cdot = link_velocities(tm, S, qd)
    A, f = np.zeros((len(lk.parent), 6)), np.zeros((len(lk.parent), 6))
    for k in range(len(lk.parent)):
        A[k] = np.r_[0, 0, 0, -tm.gravity] if lk.parent[k] == WORLD else A[lk.parent[k]]
        d = lk.dofadr[k]
        for i in range(d, d + lk.dofnum[k]):
            A[k] = A[k] + cdot[i] * qd[i]
        f[k] = momentum(m[k], h[k], Ibar[k], A[k]) + cross_force(V[k], momentum(m[k], h[k], Ibar[k], V[k]))
    f = _subtree_sum(tm, f)
    return np.array([S[i] @ f[tm.dofs.link[i]] for i in range(tm.nv)])


def gravcomp(tm, R, p, S):
    """qfrc_gravcomp: the body-level gravity compensation MuJoCo adds to qfrc_passive."""
    lk = tm.links
    g = tm.gravity
    moment = p * lk.gravcomp_mass[:, None] + np.einsum('kij,kj->ki', R, lk.gravcomp_moment)
    f = np.c_[np.cross(moment, -g), -lk.gravcomp_mass[:, None] * g]
    f = _subtree_sum(tm, f)
    return np.array([S[i] @ f[tm.dofs.link[i]] for i in range(tm.nv)])


def spring_damper(tm, q, qd):
    """Joint springs (hinge, slide, ball) and dof damping: the rest of qfrc_passive."""
    lk, jt = tm.links, tm.joints
    out = -tm.dofs.damping * qd
    for k in range(len(lk.parent)):
        if lk.jnt_type[k] == BALL:
            a, d = lk.qposadr[k], lk.dofadr[k]
            quat = q[a:a + 4] / np.linalg.norm(q[a:a + 4])
            out[d:d + 3] -= jt.stiffness[k] * sub_quat(quat, jt.springquat[k])
        elif lk.jnt_type[k] != FREE and lk.qposadr[k] >= 0:
            out[lk.dofadr[k]] -= jt.stiffness[k] * (q[lk.qposadr[k]] - jt.springref[k])
    return out


def transmission(tm, q, qd):
    """Actuator lengths, velocities and moment arms (U, nv) of joint and fixed-tendon actuators."""
    act, tn, lk = tm.actuators, tm.tendons, tm.links
    U = len(act.gain)
    moment = np.zeros((U, tm.nv))
    length = np.zeros(U)
    for u in range(U):
        if act.trntype[u] == TRN_JOINT:
            k = act.target[u]
            moment[u, lk.dofadr[k]] = act.gear[u]
            length[u] = act.gear[u] * q[lk.qposadr[k]]
        else:
            t = act.target[u]
            w = slice(tn.adr[t], tn.adr[t] + tn.num[t])
            moment[u, tn.dof[w]] += act.gear[u] * tn.coef[w]
            length[u] = act.gear[u] * tn.coef[w] @ q[tn.qposadr[w]]
    return length, moment @ qd, moment


def actuation(tm, q, qd, ctrl):
    """(qfrc_actuator, actuator_force, moment, d force / d velocity per actuator) of mj_fwdActuation."""
    act, lk, jt = tm.actuators, tm.links, tm.joints
    length, velocity, moment = transmission(tm, q, qd)
    c = np.where(act.ctrllimited, np.clip(ctrl, act.ctrlrange[:, 0], act.ctrlrange[:, 1]), ctrl)
    force = act.gain * c + act.bias[:, 0] + act.bias[:, 1] * length + act.bias[:, 2] * velocity
    lo, hi = act.forcerange[:, 0], act.forcerange[:, 1]
    force = np.where(act.forcelimited, np.clip(force, lo, hi), force)
    clamped = act.forcelimited & ((force <= lo) | (force >= hi))
    dforce = np.where(clamped, 0.0, act.bias[:, 2])
    if tm.force_limits is not None:
        force, dforce = force_limits.apply(tm.force_limits, tm, q, force, dforce)
    qfrc = moment.T @ force
    for k in np.flatnonzero(jt.actfrclimited):
        d = lk.dofadr[k]
        lo, hi = jt.actfrcrange[k]
        qfrc[d] = np.clip(qfrc[d], lo, hi)
        if qfrc[d] <= lo or qfrc[d] >= hi:   # MuJoCo 4: a saturated joint drops its actuators' derivative
            dforce = np.where((act.trntype == 0) & (act.target == k), 0.0, dforce)
    return qfrc, force, moment, dforce
