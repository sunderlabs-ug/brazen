"""Data model of an exported rigid-body tree scene (what the contact solver needs from MuJoCo).

A MuJoCo body tree becomes a tree of *links*, each carrying at most one joint: a body with n
joints becomes a chain of n links (MuJoCo's mj_kinematics applies a body's joints in order,
each about its anchor in the frame the previous ones left), the first one at the body's offset
from its parent, the others at the identity; the body itself, and every body welded to it, is
merged into the last one. A mocap body is a link without a joint; the world is no link. Link,
joint, dof and qpos order follow MuJoCo, so a state vector (qpos, qvel) is MuJoCo's own.
Geometry, sites, equality constraints, tendons and actuators keep their MuJoCo order and
refer to links and dofs by index. All frames below are relative to the owning link's frame.
"""
from dataclasses import dataclass

import numpy as np

FREE, BALL, SLIDE, HINGE = 0, 1, 2, 3   # mjtJoint
NONE = -1                               # link without a joint (world or mocap)
WORLD = -1                              # parent / link index of the world
TRN_JOINT, TRN_TENDON = 0, 3            # mjtTrn
EQ_CONNECT, EQ_JOINT = 0, 2              # mjtEq


@dataclass(frozen=True)
class Links:
    name: tuple
    parent: np.ndarray        # (L,) parent link, WORLD for top-level links
    mocap: np.ndarray         # (L,) mocap index or -1 (pose is an input, parent is the world)
    pos: np.ndarray           # (L, 3) link frame in the parent link frame at the joint reference
    rot: np.ndarray           # (L, 3, 3)
    jnt_type: np.ndarray      # (L,) FREE / BALL / SLIDE / HINGE / NONE
    jnt_axis: np.ndarray      # (L, 3) joint axis, link frame
    jnt_pos: np.ndarray       # (L, 3) joint anchor, link frame
    qposadr: np.ndarray       # (L,) first qpos of the link's joint, -1 without a joint
    dofadr: np.ndarray        # (L,) first dof, -1 without a joint
    dofnum: np.ndarray        # (L,)
    mass: np.ndarray          # (L,) merged mass
    com: np.ndarray           # (L, 3) merged centre of mass
    inertia: np.ndarray       # (L, 3, 3) about the merged centre of mass
    gravcomp_mass: np.ndarray    # (L,) sum of gravcomp m over the merged bodies
    gravcomp_moment: np.ndarray  # (L, 3) sum of gravcomp m c


@dataclass(frozen=True)
class Dofs:
    link: np.ndarray          # (nv,)
    parent: np.ndarray        # (nv,) MuJoCo dof_parentid
    armature: np.ndarray
    damping: np.ndarray
    frictionloss: np.ndarray
    invweight0: np.ndarray
    friction_solref: np.ndarray   # (nv, 2)
    friction_solimp: np.ndarray   # (nv, 5)


@dataclass(frozen=True)
class Joints:
    """Per-link joint parameters (rows for links without a joint are unused)."""
    qpos0: np.ndarray         # (L,) reference position of hinge / slide joints
    springref: np.ndarray     # (L,) spring reference of hinge / slide joints
    springquat: np.ndarray    # (L, 4) spring reference of ball joints (MuJoCo's qpos_spring)
    stiffness: np.ndarray     # (L,)
    limited: np.ndarray       # (L,) bool
    range: np.ndarray         # (L, 2): ball joints limit their rotation angle to max(range)
    margin: np.ndarray        # (L,)
    solref: np.ndarray        # (L, 2)
    solimp: np.ndarray        # (L, 5)
    actfrclimited: np.ndarray
    actfrcrange: np.ndarray   # (L, 2)


@dataclass(frozen=True)
class Frames:
    """Geoms or sites: owning link and pose in the link frame."""
    link: np.ndarray          # (n,) link index, WORLD for static world geometry
    pos: np.ndarray           # (n, 3)
    rot: np.ndarray           # (n, 3, 3)


@dataclass(frozen=True)
class Tendons:
    """Fixed tendons: length = sum coef q[qposadr], moment = coef at the dofs; optional length
    limits (one row per violated side, as joint limits)."""
    adr: np.ndarray           # (T,) first wrap
    num: np.ndarray           # (T,)
    qposadr: np.ndarray       # (W,)
    dof: np.ndarray           # (W,)
    coef: np.ndarray          # (W,)
    limited: np.ndarray       # (T,) bool
    range: np.ndarray         # (T, 2)
    margin: np.ndarray        # (T,)
    solref: np.ndarray        # (T, 2) tendon_solref_lim
    solimp: np.ndarray        # (T, 5) tendon_solimp_lim
    invweight0: np.ndarray    # (T,)


@dataclass(frozen=True)
class Actuators:
    """Position-servo style actuators: force = gain ctrl + b0 + b1 length + b2 velocity."""
    trntype: np.ndarray       # (U,) 0 joint, 3 tendon (mjtTrn)
    target: np.ndarray        # (U,) link (joint transmission) or tendon index
    gear: np.ndarray          # (U,)
    gain: np.ndarray          # (U,)
    bias: np.ndarray          # (U, 3)
    ctrllimited: np.ndarray
    ctrlrange: np.ndarray     # (U, 2)
    forcelimited: np.ndarray
    forcerange: np.ndarray    # (U, 2)


@dataclass(frozen=True)
class Equalities:
    """CONNECT (point on link1 = point on link2) and JOINT (polynomial coupling) constraints."""
    type: np.ndarray          # (E,) mjtEq: 0 connect, 2 joint
    obj1: np.ndarray          # (E,) link (connect) or link of the joint (joint)
    obj2: np.ndarray          # (E,) WORLD allowed for connect; -1 for a single-joint equality
    body1: np.ndarray         # (E,) MuJoCo body (connect) or joint (joint) ids, for invweight0
    body2: np.ndarray
    anchor1: np.ndarray       # (E, 3) connect: point in link1 frame
    anchor2: np.ndarray       # (E, 3) connect: point in link2 frame
    poly: np.ndarray          # (E, 5) joint: q1 - q1_0 = sum_k poly_k (q2 - q2_0)^k
    solref: np.ndarray        # (E, 2)
    solimp: np.ndarray        # (E, 5)
    active: np.ndarray        # (E,) eq_active0; the state can switch an equality per env (screws)


@dataclass(frozen=True)
class FreeBodies:
    """Per link: standalone free bodies whose 6x6 block implicitfast re-solves with the
    gyroscopic derivative (gyro.py)."""
    eligible: np.ndarray      # (L,) bool: one free joint, its tree has no other dofs, implicitfast


@dataclass(frozen=True)
class TreeModel:
    name: str
    nq: int
    nv: int
    nmocap: int
    links: Links
    dofs: Dofs
    joints: Joints
    body_link: np.ndarray     # (nbody,) link of every MuJoCo body (WORLD for static bodies)
    jnt_link: np.ndarray      # (njnt,) link of every MuJoCo joint
    body_invweight0: np.ndarray  # (nbody, 2) MuJoCo's translational / rotational invweight0 (row scaling)
    geom_body: np.ndarray     # (ngeom,) MuJoCo body of every geom
    bodies: Frames            # every MuJoCo body's frame in its link (validation, sensors)
    geoms: Frames
    sites: Frames
    tendons: Tendons
    actuators: Actuators
    equalities: Equalities
    free_bodies: FreeBodies
    noslip_iterations: int
    noslip_tolerance: float
    islands: bool             # constraint islands enabled (noslip runs per island)
    gravity: np.ndarray
    timestep: float
    pyramidal: bool = False   # friction cones: pyramidal (2 (condim - 1) rows) instead of elliptic
    euler: bool = False       # Euler integrator (implicit in dof damping only) instead of implicitfast
    eulerdamp: bool = True    # Euler only: damping implicit (MuJoCo default); False: mjDSBL_EULERDAMP, fully explicit
    iterations: int = 100     # MuJoCo opt.iterations: Newton iteration cap
    ls_iterations: int = 50   # MuJoCo opt.ls_iterations: line-search cap
    force_limits: object = None  # force_limits.ForceLimits: vendor-spec limits beyond forcerange
