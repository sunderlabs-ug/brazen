"""Small rotation helpers in MuJoCo's conventions (quaternions w, x, y, z)."""
import numpy as np


def quat_to_mat(q):
    w, x, y, z = np.asarray(q, np.float64) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def axis_angle(axis, angle):
    """Rotation matrix of `angle` about the unit `axis` (Rodrigues)."""
    k = np.asarray(axis, np.float64)
    K = skew(k)
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


def skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]], np.float64)


def shift_inertia(inertia, mass, offset):
    """Inertia about a point displaced by `offset` from the centre of mass (parallel axis)."""
    d = np.asarray(offset, np.float64)
    return inertia + mass * (d @ d * np.eye(3) - np.outer(d, d))


def quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def quat_to_vel(q):
    """mju_quat2Vel with dt = 1: the rotation vector (axis times angle, folded into (-pi, pi]) of q."""
    axis = np.asarray(q[1:4], np.float64)
    s = np.linalg.norm(axis)
    axis = axis / s if s >= 1e-15 else np.array([1.0, 0.0, 0.0])   # mju_normalize3 below mjMINVAL
    angle = 2 * np.arctan2(s, q[0])
    return axis * (angle - 2 * np.pi if angle > np.pi else angle)


def sub_quat(qa, qb):
    """mju_subQuat: the rotation vector res with qb * quat(res) = qa."""
    return quat_to_vel(quat_mul(np.asarray(qb, np.float64) * [1, -1, -1, -1], qa))
