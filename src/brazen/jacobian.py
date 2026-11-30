"""Float64 point Jacobians and equality-constraint residuals of a TreeModel.

A point fixed to a link moves with v = sum_i (S_i,lin + S_i,ang x point) qd_i over the dofs
on the link's path to the world (MuJoCo's dof_parentid chain), with S about the world
origin (kinematics.subspaces). Equality residuals and Jacobians are MuJoCo's efc rows:
CONNECT pos1 - pos2 (3 rows), JOINT q1 - q1_0 - poly(q2 - q2_0) (1 row).
"""
import numpy as np

from .model import EQ_CONNECT, WORLD


def last_dof(tm, link):
    """Deepest dof that moves `link` (-1 when it is welded to the world or a mocap)."""
    while link != WORLD:
        if tm.links.dofnum[link]:
            return tm.links.dofadr[link] + tm.links.dofnum[link] - 1
        link = tm.links.parent[link]
    return -1


def point_jacobian(tm, S, link, point):
    """Translational (3, nv) and rotational (3, nv) Jacobian of a world point fixed to `link`."""
    jp, jr = np.zeros((3, tm.nv)), np.zeros((3, tm.nv))
    i = last_dof(tm, link)
    while i >= 0:
        jr[:, i] = S[i, :3]
        jp[:, i] = S[i, 3:] + np.cross(S[i, :3], point)
        i = tm.dofs.parent[i]
    return jp, jr


def _world_point(R, p, link, local):
    return local if link == WORLD else p[link] + R[link] @ local


def equality_rows(tm, q, R, p, S):
    """[(residual (k,), J (k, nv))] per equality, in MuJoCo's row order."""
    eq, lk = tm.equalities, tm.links
    out = []
    for e in range(len(eq.type)):
        if eq.type[e] == EQ_CONNECT:
            a, b = eq.obj1[e], eq.obj2[e]
            pa, pb = _world_point(R, p, a, eq.anchor1[e]), _world_point(R, p, b, eq.anchor2[e])
            ja, _ = point_jacobian(tm, S, a, pa)
            jb, _ = point_jacobian(tm, S, b, pb)
            out.append((pa - pb, ja - jb))
            continue
        J = np.zeros((1, tm.nv))
        k1, k2 = eq.obj1[e], eq.obj2[e]
        J[0, lk.dofadr[k1]] = 1.0
        rhs, deriv = eq.poly[e, 0], 0.0
        if k2 >= 0:
            dif = q[lk.qposadr[k2]] - tm.joints.qpos0[k2]
            c = eq.poly[e]
            rhs = c[0] + dif * (c[1] + dif * (c[2] + dif * (c[3] + dif * c[4])))
            deriv = c[1] + dif * (2 * c[2] + dif * (3 * c[3] + dif * 4 * c[4]))
            J[0, lk.dofadr[k2]] -= deriv
        out.append((np.array([q[lk.qposadr[k1]] - tm.joints.qpos0[k1] - rhs]), J))
    return out


def link_bias_motion(tm, S, qd):
    """Per link: spatial velocity V and velocity-product acceleration A (qacc = 0, no gravity)."""
    from .dynamics import link_velocities
    V, cdot = link_velocities(tm, S, qd)
    A = np.zeros_like(V)
    for k in range(len(tm.links.parent)):
        A[k] = A[tm.links.parent[k]] if tm.links.parent[k] != WORLD else 0.0
        d = tm.links.dofadr[k]
        for i in range(d, d + tm.links.dofnum[k]):
            A[k] = A[k] + cdot[i] * qd[i]
    return V, A


def point_jdot_qd(V, A, link, point):
    """d/dt(J) qdot of a world point fixed to `link`: its acceleration when qacc = 0."""
    if link == WORLD:
        return np.zeros(3)
    w, v = V[link, :3], V[link, 3:] + np.cross(V[link, :3], point)
    return A[link, 3:] + np.cross(A[link, :3], point) + np.cross(w, v)


def connect_jdot(tm, R, p, S, qd):
    """Per equality: for CONNECT, dJ/dt qdot of (point 1 - point 2) (MuJoCo 3.10 subtracts it from aref)."""
    V, A = link_bias_motion(tm, S, qd)
    eq = tm.equalities
    out = []
    for e in range(len(eq.type)):
        if eq.type[e] != EQ_CONNECT:
            out.append(None)
            continue
        pa, pb = _world_point(R, p, eq.obj1[e], eq.anchor1[e]), _world_point(R, p, eq.obj2[e], eq.anchor2[e])
        out.append(point_jdot_qd(V, A, eq.obj1[e], pa) - point_jdot_qd(V, A, eq.obj2[e], pb))
    return out
