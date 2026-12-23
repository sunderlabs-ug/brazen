"""Constraint rows of one MuJoCo step in float64 (golden for the GPU solver): equalities, dof
friction loss, joint limits and elliptic-cone contacts, in MuJoCo's row order.

Row parameters follow MuJoCo 4.0.1 (engine_core_constraint.c, unchanged since 3.10, as ported to MuJoCo Warp's
constraint.py, Apache-2.0): stiffness and damping from solref (timeconst >= 2 dt), impedance
from solimp at the row's violation, R = invweight (1 - imp) / imp, D = 1 / R, reference
acceleration aref = -k imp pos - b J qdot.
- CONNECT: 3 rows, impedance at |pos|, invweight from both bodies' translational invweight0.
- JOINT: 1 row, invweight from the joints' dof invweight0.
- friction loss: 1 row per dof, pos 0.
- limits: hinge/slide below range + margin (one row per side), ball joints: rotation angle
  above max(range) - margin (one row along the rotation axis), then fixed tendons' lengths
  (one row per side, invweight from tendon_invweight0).
- contacts (elliptic): condim rows along the contact frame (relative velocity of geom 2
  minus geom 1, translational then rotational); impedance at the penetration; friction rows
  use invweight / impratio scaled by (mu_0 / mu_i)^2 for i > 1, and no position term.
"""
from dataclasses import dataclass, field

import numpy as np

from .jacobian import equality_rows, point_jacobian
from .model import BALL, EQ_CONNECT, FREE, WORLD
from .spatial import quat_to_vel

MINVAL, MINIMP, MAXIMP = 1e-15, 0.0001, 0.9999
EQUALITY, FRICTION, LIMIT, CONTACT = 0, 1, 2, 3


@dataclass
class Rows:
    J: list = field(default_factory=list)
    aref: list = field(default_factory=list)
    D: list = field(default_factory=list)
    kind: list = field(default_factory=list)
    frictionloss: list = field(default_factory=list)
    pos: list = field(default_factory=list)
    contacts: list = field(default_factory=list)   # (first row, condim, mu, friction (5,))
    pyramids: list = field(default_factory=list)   # (first row, condim) of contacts with pyramid edges

    def add(self, J, aref, D, kind, frictionloss=0.0, pos=0.0):
        self.J.append(J)
        self.aref.append(aref)
        self.D.append(D)
        self.kind.append(kind)
        self.frictionloss.append(frictionloss)
        self.pos.append(pos)

    def arrays(self, nv):
        J = np.array(self.J).reshape(-1, nv)
        return J, np.array(self.aref), np.array(self.D), np.array(self.kind, int), np.array(self.frictionloss)


def row_params(solref, solimp, pos_imp, invweight, dt):
    """(k, b, imp, D) of one row (constraint._efc_row)."""
    timeconst = max(solref[0], 2.0 * dt)
    dmin, dmax = np.clip(solimp[0], MINIMP, MAXIMP), np.clip(solimp[1], MINIMP, MAXIMP)
    width, mid, power = max(MINVAL, solimp[2]), np.clip(solimp[3], MINIMP, MAXIMP), max(1.0, solimp[4])
    k = 1.0 / (dmax * dmax * timeconst * timeconst * solref[1] * solref[1]) if solref[0] > 0 else -solref[0] / (dmax * dmax)
    b = 2.0 / (dmax * timeconst) if solref[1] > 0 else -solref[1] / dmax
    x = abs(pos_imp) / width
    if x > 1.0:
        imp = dmax
    else:
        y = x ** power / mid ** (power - 1) if x < mid else 1 - (1 - x) ** power / (1 - mid) ** (power - 1)
        imp = float(np.clip(dmin + y * (dmax - dmin), dmin, dmax))
    return k, b, imp, 1.0 / max(invweight * (1.0 - imp) / imp, MINVAL)


def _row(rows, J, qd, pos_aref, pos_imp, invweight, solref, solimp, dt, kind, frictionloss=0.0, extra=0.0):
    k, b, imp, D = row_params(solref, solimp, pos_imp, invweight, dt)
    rows.add(J, -k * imp * pos_aref - b * (J @ qd) - extra, D, kind, frictionloss, pos_aref)


def build_rows(tm, q, qd, R, p, S, contacts, impratio, connect_jdot=None, eq_active=None, frictionloss=None,
               limited=None):
    """Rows for state (q, qd) at link poses R, p with motion subspaces S. contacts: list of dicts
    (geom (g1, g2), pos, frame (3, 3), dist, includemargin, dim, friction (5,), solref, solreffriction,
    solimp), already filtered to dist < includemargin by the caller as MuJoCo does.
    connect_jdot: per CONNECT equality, dJ/dt qdot (3,) to subtract from aref (MuJoCo 4.0.1).
    eq_active (E,) and frictionloss (NV,): MuJoCo's d.eq_active and the model's current
    dof_frictionloss, and limited (L,) the per-link joint-limit flags (screws switch all three per
    env), default the exported model's."""
    rows, dt, eq = Rows(), tm.timestep, tm.equalities
    eq_active = eq.active if eq_active is None else np.asarray(eq_active, bool)
    frictionloss = tm.dofs.frictionloss if frictionloss is None else np.asarray(frictionloss, float)
    for e, (res, J) in enumerate(equality_rows(tm, q, R, p, S)):
        if not eq_active[e]:
            continue
        if eq.type[e] == EQ_CONNECT:
            iw = tm.body_invweight0[eq.body1[e], 0] + tm.body_invweight0[eq.body2[e], 0]
            jd = np.zeros(3) if connect_jdot is None else connect_jdot[e]
            for i in range(3):
                _row(rows, J[i], qd, res[i], np.linalg.norm(res), iw, eq.solref[e], eq.solimp[e], dt, EQUALITY,
                     extra=jd[i])
        else:
            k1, k2 = eq.obj1[e], eq.obj2[e]
            iw = tm.dofs.invweight0[tm.links.dofadr[k1]] + (tm.dofs.invweight0[tm.links.dofadr[k2]] if k2 >= 0 else 0.0)
            _row(rows, J[0], qd, res[0], res[0], iw, eq.solref[e], eq.solimp[e], dt, EQUALITY)
    for i in np.flatnonzero(frictionloss > 0):
        J = np.zeros(tm.nv)
        J[i] = 1.0
        _row(rows, J, qd, 0.0, 0.0, tm.dofs.invweight0[i], tm.dofs.friction_solref[i], tm.dofs.friction_solimp[i],
             dt, FRICTION, frictionloss=frictionloss[i])
    _limit_rows(tm, rows, q, qd, dt, limited)
    for c in contacts:
        _contact_rows(tm, rows, c, qd, S, impratio, dt)
    return rows


def _limit_rows(tm, rows, q, qd, dt, limited=None):
    """mj_instantiateLimit: joint limits in joint order, then tendon limits."""
    lk, jt, tn = tm.links, tm.joints, tm.tendons
    limited = jt.limited if limited is None else np.asarray(limited, bool)
    for k in np.flatnonzero(limited & (lk.jnt_type != FREE)):
        a, d = lk.qposadr[k], lk.dofadr[k]
        J = np.zeros(tm.nv)
        if lk.jnt_type[k] == BALL:
            axis = quat_to_vel(q[a:a + 4] / np.linalg.norm(q[a:a + 4]))
            angle = np.linalg.norm(axis)
            pos = max(jt.range[k]) - angle - jt.margin[k]
            if pos < 0:
                J[d:d + 3] = -axis / angle if angle >= 1e-15 else [-1.0, 0.0, 0.0]
                _row(rows, J, qd, pos, pos, tm.dofs.invweight0[d], jt.solref[k], jt.solimp[k], dt, LIMIT)
            continue
        for side, dist in ((1.0, q[a] - jt.range[k, 0]), (-1.0, jt.range[k, 1] - q[a])):
            pos = dist - jt.margin[k]
            if pos < 0:
                J[:] = 0.0
                J[d] = side
                _row(rows, J.copy(), qd, pos, pos, tm.dofs.invweight0[d], jt.solref[k], jt.solimp[k], dt, LIMIT)
    for t in np.flatnonzero(tn.limited):
        w = slice(tn.adr[t], tn.adr[t] + tn.num[t])
        moment = np.zeros(tm.nv)
        np.add.at(moment, tn.dof[w], tn.coef[w])
        length = tn.coef[w] @ q[tn.qposadr[w]]
        for side, dist in ((1.0, length - tn.range[t, 0]), (-1.0, tn.range[t, 1] - length)):
            pos = dist - tn.margin[t]
            if pos < 0:
                _row(rows, side * moment, qd, pos, pos, tn.invweight0[t], tn.solref[t], tn.solimp[t], dt, LIMIT)


def _contact_rows(tm, rows, c, qd, S, impratio, dt):
    if tm.pyramidal and c['dim'] > 1:
        _pyramid_rows(tm, rows, c, qd, S, impratio, dt)
        return
    g1, g2 = c['geom']
    l1, l2 = tm.geoms.link[g1], tm.geoms.link[g2]
    jp1, jr1 = point_jacobian(tm, S, l1, c['pos']) if l1 != WORLD else (np.zeros((3, tm.nv)),) * 2
    jp2, jr2 = point_jacobian(tm, S, l2, c['pos']) if l2 != WORLD else (np.zeros((3, tm.nv)),) * 2
    jp, jr = jp2 - jp1, jr2 - jr1
    F = c['frame']
    pos = c['dist'] - c['includemargin']
    iw0 = tm.body_invweight0[tm.geom_body[g1], 0] + tm.body_invweight0[tm.geom_body[g2], 0]
    fr = c['friction']
    rows.contacts.append((len(rows.D), c['dim'], fr[0] / np.sqrt(impratio), fr))
    for dim in range(c['dim']):
        J = F[dim] @ jp if dim < 3 else F[dim - 3] @ jr
        if dim == 0:
            _row(rows, J, qd, pos, pos, iw0, c['solref'], c['solimp'], dt, CONTACT)
            continue
        ref = c['solreffriction'] if (c['solreffriction'][0] or c['solreffriction'][1]) else c['solref']
        iw = iw0 / impratio * ((fr[0] / fr[dim - 1]) ** 2 if dim > 1 else 1.0)
        _row(rows, J, qd, 0.0, pos, iw, ref, c['solimp'], dt, CONTACT)


def _pyramid_rows(tm, rows, c, qd, S, impratio, dt):
    """Pyramidal cone (mj_instantiateContact, mj_diagApprox, mj_makeImpedance): per friction
    direction j a pair of edges J_n +- mu_j J_tj, all at the penetration; one shared R =
    2 mu^2 R_0 / impratio... with R_0 = (1 - imp) / imp (tran + mu_0^2 tran) and mu = mu_0 /
    sqrt(impratio). The rows are inequalities (quadratic cost where J a < aref), like limits."""
    g1, g2 = c['geom']
    l1, l2 = tm.geoms.link[g1], tm.geoms.link[g2]
    jp1, jr1 = point_jacobian(tm, S, l1, c['pos']) if l1 != WORLD else (np.zeros((3, tm.nv)),) * 2
    jp2, jr2 = point_jacobian(tm, S, l2, c['pos']) if l2 != WORLD else (np.zeros((3, tm.nv)),) * 2
    jp, jr = jp2 - jp1, jr2 - jr1
    F, fr, dim = c['frame'], c['friction'], c['dim']
    J = [F[k] @ jp if k < 3 else F[k - 3] @ jr for k in range(dim)]
    pos = c['dist'] - c['includemargin']
    tran = tm.body_invweight0[tm.geom_body[g1], 0] + tm.body_invweight0[tm.geom_body[g2], 0]
    k, b, imp, _ = row_params(c['solref'], c['solimp'], pos, tran, dt)
    r0 = max(MINVAL, (1 - imp) * (tran + fr[0] * fr[0] * tran) / imp)
    mu = fr[0] * np.sqrt((r0 / max(MINVAL, impratio)) / r0)
    D = 1.0 / (2 * mu * mu * r0)
    rows.pyramids.append((len(rows.D), dim))
    for j in range(1, dim):
        for sign in (1.0, -1.0):
            Jr = J[0] + sign * fr[j - 1] * J[j]
            rows.add(Jr, -k * imp * pos - b * (Jr @ qd), D, CONTACT, 0.0, pos)
