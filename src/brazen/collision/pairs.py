"""Candidate geom pairs and contact parameters, as mj_collision decides them.

The candidate list is static per model: every geom pair whose contype/conaffinity bits
match, that is not inside one weld group, not between two weld groups without dofs (MuJoCo 4:
world and mocap bodies), not a parent-child weld pair (filterparent), and not excluded. At run time a bounding-sphere test (rbound + margin) prunes it; it only
removes pairs whose narrowphase could not report a contact. Parameters follow MuJoCo
4.0.1 (mj_contactParam, as in MuJoCo Warp's collision_core.contact_params): priority picks
one geom's condim and friction, equal priority mixes solref/solimp by solmix and takes
the larger condim and friction; margin and gap add up.
"""
from dataclasses import dataclass

import mujoco as mj
import numpy as np

from .geoms import PLANE

MINVAL, MINMU = 1e-15, 1e-5


@dataclass(frozen=True)
class PairParams:
    geom: np.ndarray          # (P, 2) geom ids, MuJoCo's order (geom1 < geom2)
    margin: np.ndarray        # (P,) contact included in the solver when dist < margin
    gap: np.ndarray           # (P,) contact reported when dist < margin + gap
    condim: np.ndarray
    friction: np.ndarray      # (P, 5) tangent1, tangent2, spin, roll1, roll2
    solref: np.ndarray        # (P, 2)
    solimp: np.ndarray        # (P, 5)


def candidate_pairs(m):
    """(P, 2) geom pairs mj_collision considers (default flags: filterparent on, no explicit pairs)."""
    if m.opt.disableflags & mj.mjtDisableBit.mjDSBL_CONTACT:
        return np.empty((0, 2), dtype=np.intp)
    g1, g2 = np.triu_indices(m.ngeom, k=1)
    b1, b2 = m.geom_bodyid[g1], m.geom_bodyid[g2]
    w1, w2 = m.body_weldid[b1], m.body_weldid[b2]
    wp1, wp2 = m.body_weldid[m.body_parentid[w1]], m.body_weldid[m.body_parentid[w2]]
    bits = ((m.geom_contype[g1] & m.geom_conaffinity[g2]) | (m.geom_contype[g2] & m.geom_conaffinity[g1])) != 0
    same = w1 == w2
    dofless = (m.body_dofnum[w1] == 0) & (m.body_dofnum[w2] == 0)   # MuJoCo 4: no force can act
    parent = (w1 != 0) & (w2 != 0) & ((w1 == wp2) | (w2 == wp1))
    excluded = np.isin((b1 << 16) + b2, m.exclude_signature) | np.isin((b2 << 16) + b1, m.exclude_signature)
    keep = bits & ~same & ~dofless & ~parent & ~excluded
    return np.stack([g1[keep], g2[keep]], axis=1)


def pair_params(cg, pairs):
    g1, g2 = pairs[:, 0], pairs[:, 1]
    p1, p2 = cg.priority[g1], cg.priority[g2]
    s1, s2 = cg.solmix[g1], cg.solmix[g2]
    with np.errstate(invalid='ignore', divide='ignore'):
        mix = np.where(s1 + s2 > 0, s1 / (s1 + s2), 0.0)
    mix = np.where((s1 < MINVAL) & (s2 < MINVAL), 0.5, mix)
    mix = np.where((s1 < MINVAL) & (s2 >= MINVAL), 0.0, mix)
    mix = np.where((s1 >= MINVAL) & (s2 < MINVAL), 1.0, mix)
    mix = np.where(p1 > p2, 1.0, np.where(p2 > p1, 0.0, mix))
    condim = np.where(p1 > p2, cg.condim[g1], np.where(p2 > p1, cg.condim[g2], np.maximum(cg.condim[g1], cg.condim[g2])))
    fr = np.where((p1 > p2)[:, None], cg.friction[g1],
                  np.where((p2 > p1)[:, None], cg.friction[g2], np.maximum(cg.friction[g1], cg.friction[g2])))
    friction = np.maximum(MINMU, fr[:, [0, 0, 1, 2, 2]])
    r1, r2 = cg.solref[g1], cg.solref[g2]
    both = (r1[:, 0] > 0) & (r2[:, 0] > 0)
    solref = np.where(both[:, None], mix[:, None] * r1 + (1 - mix[:, None]) * r2, np.minimum(r1, r2))
    solimp = mix[:, None] * cg.solimp[g1] + (1 - mix[:, None]) * cg.solimp[g2]
    return PairParams(geom=pairs.copy(), margin=cg.margin[g1] + cg.margin[g2], gap=cg.gap[g1] + cg.gap[g2],
                      condim=condim, friction=friction, solref=solref, solimp=solimp)


def sphere_overlap(cg, pp, pos):
    """Pairs whose bounding spheres (inflated by margin + gap) overlap; planes always pass."""
    g1, g2 = pp.geom[:, 0], pp.geom[:, 1]
    plane = (cg.type[g1] == PLANE) | (cg.type[g2] == PLANE)
    dist = np.linalg.norm(pos[g1] - pos[g2], axis=1)
    return plane | (dist <= cg.rbound[g1] + cg.rbound[g2] + pp.margin + pp.gap)


def make_frame(normal):
    """mju_makeFrame: normal, then (0,1,0) or (0,0,1) orthogonalized, then their cross product."""
    a = normal / np.linalg.norm(normal)
    b = np.array([0.0, 1.0, 0.0]) if -0.5 < a[1] < 0.5 else np.array([0.0, 0.0, 1.0])
    b = b - a * (a @ b)
    b = b / np.linalg.norm(b)
    return np.array([a, b, np.cross(a, b)])
