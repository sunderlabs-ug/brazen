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
