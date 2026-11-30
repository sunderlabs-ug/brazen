"""Float64 kinematics of a TreeModel (golden for the float32 kernels).

Link poses follow mj_kinematics: a free joint sets the pose from qpos, a mocap link from
the mocap input, every other link composes its parent's pose with its fixed offset and
then applies its hinge or ball joint (rotation about the anchor) or slide (translation along
the axis); a body's later joints are links at the identity offset, so MuJoCo's loop over a
body's joints is the walk down that chain.
Motion subspaces are expressed about the world origin: S = (angular; linear velocity of
the point at the origin), so composite inertias are plain sums (see dynamics.py).
Free-joint dofs follow MuJoCo: world-frame translations, then rotations about the body
axes through the body origin; ball-joint dofs are rotations about the body axes through the
anchor.
"""
import numpy as np

from .spatial import axis_angle, quat_to_mat
from .model import BALL, FREE, HINGE, SLIDE, WORLD


def link_poses(tm, q, mocap_pos=None, mocap_quat=None):
    """World rotation (L, 3, 3) and origin (L, 3) of every link, joint axes and anchors (L, 3)."""
    lk = tm.links
    n = len(lk.parent)
    R, p = np.zeros((n, 3, 3)), np.zeros((n, 3))
    axis, anchor = np.zeros((n, 3)), np.zeros((n, 3))
    for k in range(n):
        a, kind = lk.qposadr[k], lk.jnt_type[k]
        if kind == FREE:
            p[k], R[k] = q[a:a + 3], quat_to_mat(q[a + 3:a + 7])
            anchor[k], axis[k] = p[k], lk.jnt_axis[k]
            continue
        if lk.mocap[k] >= 0:
            p[k], R[k] = mocap_pos[lk.mocap[k]], quat_to_mat(mocap_quat[lk.mocap[k]])
            continue
        j = lk.parent[k]
        Rp, pp = (np.eye(3), np.zeros(3)) if j == WORLD else (R[j], p[j])
        R0, p0 = Rp @ lk.rot[k], pp + Rp @ lk.pos[k]
        anchor[k], axis[k] = p0 + R0 @ lk.jnt_pos[k], R0 @ lk.jnt_axis[k]
        dq = q[a] - tm.joints.qpos0[k]
        if kind in (HINGE, BALL):
            R[k] = R0 @ (axis_angle(lk.jnt_axis[k], dq) if kind == HINGE else quat_to_mat(q[a:a + 4]))
            p[k] = anchor[k] - R[k] @ lk.jnt_pos[k]
        elif kind == SLIDE:
            R[k], p[k] = R0, p0 + axis[k] * dq
        else:
            raise ValueError(f'{tm.name}: link {lk.name[k]} has no joint and no mocap')
    return R, p, axis, anchor


def frame_poses(frames, R, p):
    """World rotation and position of geoms, sites or bodies (Frames) given the link poses."""
    rot, pos = np.empty_like(frames.rot), np.empty_like(frames.pos)
    for i, k in enumerate(frames.link):
        if k == WORLD:
            rot[i], pos[i] = frames.rot[i], frames.pos[i]
        else:
            rot[i], pos[i] = R[k] @ frames.rot[i], p[k] + R[k] @ frames.pos[i]
    return rot, pos


def subspaces(tm, R, p, axis, anchor):
    """Motion subspace S (nv, 6) of every dof about the world origin."""
    lk = tm.links
    S = np.zeros((tm.nv, 6))
    for k in range(len(lk.parent)):
        d, kind = lk.dofadr[k], lk.jnt_type[k]
        if kind == FREE:
            for i in range(3):
                S[d + i, 3 + i] = 1.0
                w = R[k][:, i]
                S[d + 3 + i] = np.r_[w, np.cross(p[k], w)]
        elif kind == BALL:   # MuJoCo takes the body's final axes; its compiler rejects rotations after a ball joint
            for i in range(3):
                w = R[k][:, i]
                S[d + i] = np.r_[w, np.cross(anchor[k], w)]
        elif kind == HINGE:
            S[d] = np.r_[axis[k], np.cross(anchor[k], axis[k])]
        elif kind == SLIDE:
            S[d, 3:] = axis[k]
    return S


def quat_integrate(quat, omega_local, dt):
    """mju_quatIntegrate: normalize, then rotate by the body-frame angular velocity over dt."""
    quat = np.asarray(quat, np.float64) / np.linalg.norm(quat)
    norm = np.linalg.norm(omega_local)
    if norm < 1e-15:
        return quat
    half = 0.5 * dt * norm
    r = np.r_[np.cos(half), np.sin(half) * np.asarray(omega_local) / norm]
    w1, x1, y1, z1 = quat
    w2, x2, y2, z2 = r
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def integrate_pos(tm, q, qd, dt):
    """mj_integratePos: hinge/slide q += dt qd; free: position += dt v, quaternion integrated;
    ball: quaternion integrated."""
    out = np.array(q, np.float64)
    lk = tm.links
    for k in range(len(lk.parent)):
        a, d = lk.qposadr[k], lk.dofadr[k]
        if lk.jnt_type[k] == FREE:
            out[a:a + 3] += dt * qd[d:d + 3]
            out[a + 3:a + 7] = quat_integrate(out[a + 3:a + 7], qd[d + 3:d + 6], dt)
        elif lk.jnt_type[k] == BALL:
            out[a:a + 4] = quat_integrate(out[a:a + 4], qd[d:d + 3], dt)
        elif a >= 0:
            out[a] += dt * qd[d]
    return out
