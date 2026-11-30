"""Midphase tables for the scene pass: candidate pairs grouped by weld-body pair.

Each group holds the geoms of its two sides (each side rigid: one weld group, mocap bodies apart) and a bounding
sphere per side, stored relative to an anchor geom of that side so that its centre follows
the per-env geom poses. The GPU tests side spheres, then each geom against the other side's
sphere, and only then the pairs between surviving geoms (MuJoCo's body-level broadphase and
midphase play this role in mj_collision; the tests only prune pairs whose narrowphase could
not report a contact). Planes make their side's sphere unbounded.
"""
from dataclasses import dataclass

import mujoco as mj
import numpy as np

from .geoms import PLANE

MAXG = 128      # geoms per group side (kernel-local arrays)
UNBOUNDED = 1e30


@dataclass(frozen=True)
class Groups:
    gi: np.ndarray        # (N, 7) anchor A, anchor B, offset A, count A, offset B, count B, matrix offset
    gf: np.ndarray        # (N, 9) centre A (anchor frame) 3, radius A, centre B 3, radius B, max margin + gap
    geoms: np.ndarray     # side geom lists
    matrix: np.ndarray    # per group, count A x count B pair indices (-1: not a candidate)


def _side(m, d, cg, geoms):
    anchor = int(geoms[0])
    if any(cg.type[g] == PLANE for g in geoms):
        return anchor, np.zeros(3), UNBOUNDED
    R, x = d.geom_xmat[anchor].reshape(3, 3), d.geom_xpos[anchor]
    local = np.array([R.T @ (d.geom_xpos[g] - x) for g in geoms])
    lo = (local - cg.rbound[geoms][:, None]).min(0)
    hi = (local + cg.rbound[geoms][:, None]).max(0)
    centre = 0.5 * (lo + hi)
    return anchor, centre, float((np.linalg.norm(local - centre, axis=1) + cg.rbound[geoms]).max())


def rigid_root(m):
    """Per body, the root of its rigid group: a body with joints, a mocap body (MuJoCo's
    body_weldid puts mocap bodies with the world, but their pose differs per env) or the world."""
    root = np.zeros(m.nbody, int)
    for b in range(1, m.nbody):
        root[b] = b if (m.body_jntnum[b] > 0 or m.body_mocapid[b] >= 0) else root[m.body_parentid[b]]
    return root


def build_groups(m, cg, pairs, kind, reach):
    """pairs (P, 2) in call order, kind (P,), reach (P,) = margin + gap; only kind >= 0 pairs are grouped."""
    d = mj.MjData(m)
    mj.mj_kinematics(m, d)
    weld = rigid_root(m)[m.geom_bodyid]
    by_key = {}
    for k in np.flatnonzero(kind >= 0):
        a, b = pairs[k]
        by_key.setdefault((int(weld[a]), int(weld[b])), []).append(k)
    gi, gf, geoms, matrix = [], [], [], []
    for ks in by_key.values():
        A = sorted({int(pairs[k][0]) for k in ks})
        B = sorted({int(pairs[k][1]) for k in ks})
        if len(A) > MAXG or len(B) > MAXG:
            raise ValueError(f'collision group with {len(A)} x {len(B)} geoms exceeds {MAXG} per side')
        aa, ca, ra = _side(m, d, cg, A)
        ab, cb, rb = _side(m, d, cg, B)
        mat = np.full((len(A), len(B)), -1, np.int32)
        for k in ks:
            mat[A.index(int(pairs[k][0])), B.index(int(pairs[k][1]))] = k
        gi.append([aa, ab, len(geoms), len(A), len(geoms) + len(A), len(B), len(matrix)])
        gf.append([*ca, ra, *cb, rb, float(max(reach[k] for k in ks))])
        geoms += A + B
        matrix += mat.ravel().tolist()
    return Groups(gi=np.array(gi, np.int32).reshape(-1, 7), gf=np.array(gf, np.float32).reshape(-1, 9),
                  geoms=np.array(geoms or [0], np.int32), matrix=np.array(matrix or [-1], np.int32))
