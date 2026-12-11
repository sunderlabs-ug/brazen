"""Export a compiled MuJoCo model into a TreeModel (model.py) for the rigid contact solver.

Links are joint frames: every joint starts a link (a body with several joints becomes a chain
of links, one per joint, the first at the body's offset from its parent and the others at the
identity, as mj_kinematics composes them), and a mocap body is a link of its own. Each body is
merged into the last link of its own joints, and every body without a joint into its parent's
link (masses, centres of mass, inertia tensors and gravity-compensated mass combined in the
link frame; geoms, sites and equality anchors re-expressed there). Bodies welded to the world
are static (WORLD). Supported: free, ball, hinge and slide joints (several per body), mocap
bodies, joint springs and damping, gravity compensation on bodies, fixed tendons with length
limits, CONNECT and JOINT equalities, actuators with fixed gain and affine bias on hinge or
slide joints or fixed tendons, elliptic or pyramidal friction cones, the Newton solver, the
implicitfast or Euler integrator. Anything else raises instead of being approximated.
"""
import mujoco as mj
import numpy as np

from .spatial import quat_to_mat, shift_inertia
from .export_parts import actuators, equalities, frames, local_frames, tendons
from .model import BALL, FREE, NONE, WORLD, Dofs, FreeBodies, Joints, Links, TreeModel


def _require(ok, name, what):
    if not ok:
        raise ValueError(f'{name}: unsupported model feature: {what}')


def check(m, name, require=_require):
    """require(ok, name, what): _require raises on the first unsupported feature; pass a
    collector to list them all."""
    o = m.opt
    require(int(o.integrator) in (int(mj.mjtIntegrator.mjINT_IMPLICITFAST), int(mj.mjtIntegrator.mjINT_EULER)), name,
            'integrator other than implicitfast or Euler')
    require(o.solver == mj.mjtSolver.mjSOL_NEWTON, name, 'solver other than Newton')
    flags = o.disableflags & ~int(mj.mjtDisableBit.mjDSBL_CONTACT)
    eulerdamp_off = o.integrator == mj.mjtIntegrator.mjINT_EULER and flags == mj.mjtDisableBit.mjDSBL_EULERDAMP
    require((flags == 0 or eulerdamp_off) and o.enableflags == 0, name, 'non-default physics flags')
    require(o.density == 0 and o.viscosity == 0 and not o.wind.any(), name, 'fluid forces')
    require(m.nflex == 0 and m.nplugin == 0, name, 'flex or plugins')
    require(not m.jnt_actgravcomp.any(), name, 'gravity compensation through actuators')
    require(not m.jnt_stiffnesspoly.any() and not m.dof_dampingpoly.any(), name, 'nonlinear springs or dampers')
    free = (m.jnt_type == mj.mjtJoint.mjJNT_FREE)
    require(not m.jnt_stiffness[free].any(), name, 'free joint stiffness')
    ball = m.jnt_type == mj.mjtJoint.mjJNT_BALL
    require(not m.jnt_actfrclimited[ball].any(), name, 'actuator force range on a ball joint')


def _link_joints(m):
    """Per link its MuJoCo body and joint (-1 for a mocap link); the link of every body (its last
    joint's link, WORLD for bodies welded to the world)."""
    link_body, link_jnt, body_link = [], [], np.full(m.nbody, WORLD)
    for b in range(1, m.nbody):
        n = m.body_jntnum[b]
        if n or m.body_mocapid[b] >= 0:
            joints = range(m.body_jntadr[b], m.body_jntadr[b] + n) if n else [-1]
            link_body += [b] * len(joints)
            link_jnt += list(joints)
            body_link[b] = len(link_body) - 1
        else:
            body_link[b] = body_link[m.body_parentid[b]]
    return np.array(link_body, int), np.array(link_jnt, int), body_link


def _body_frames(m, body_link):
    """Every body's frame in its link frame: identity for bodies with joints or mocap, the world
    pose for static bodies (their chain starts at the world body)."""
    R, p = np.tile(np.eye(3), (m.nbody, 1, 1)), np.zeros((m.nbody, 3))
    for b in range(1, m.nbody):
        parent = m.body_parentid[b]
        if m.body_jntnum[b] > 0 or m.body_mocapid[b] >= 0:
            continue
        R[b] = R[parent] @ quat_to_mat(m.body_quat[b])
        p[b] = p[parent] + R[parent] @ m.body_pos[b]
    return R, p


def _inertias(m, body_link, n, R, p):
    mass, com, inertia = np.zeros(n), np.zeros((n, 3)), np.zeros((n, 3, 3))
    gmass, gmoment = np.zeros(n), np.zeros((n, 3))
    parts = [[] for _ in range(n)]
    for b in range(1, m.nbody):
        if body_link[b] >= 0 and m.body_mass[b] > 0:
            r = R[b] @ quat_to_mat(m.body_iquat[b])
            c = p[b] + R[b] @ m.body_ipos[b]
            parts[body_link[b]].append((m.body_mass[b], c, r @ np.diag(m.body_inertia[b]) @ r.T, m.body_gravcomp[b]))
    for k, items in enumerate(parts):
        if not items:
            continue
        mass[k] = sum(it[0] for it in items)
        com[k] = sum(it[0] * it[1] for it in items) / mass[k]
        inertia[k] = sum(shift_inertia(it[2], it[0], it[1] - com[k]) for it in items)
        gmass[k] = sum(it[3] * it[0] for it in items)
        gmoment[k] = sum(it[3] * it[0] * it[1] for it in items)
    return mass, com, inertia, gmass, gmoment


def _links(m, link_body, link_jnt, body_link, R, p):
    n = len(link_body)
    parent, mocap = np.full(n, WORLD), np.full(n, -1)
    pos, rot = np.zeros((n, 3)), np.tile(np.eye(3), (n, 1, 1))
    jtype, jaxis, jpos = np.full(n, NONE), np.zeros((n, 3)), np.zeros((n, 3))
    qposadr, dofadr, dofnum = np.full(n, -1), np.full(n, -1), np.zeros(n, int)
    names = []
    for k, (b, j) in enumerate(zip(link_body, link_jnt)):
        names.append(m.body(b).name if body_link[b] == k else f'{m.body(b).name}:{m.joint(j).name or j}')
        mocap[k] = m.body_mocapid[b]
        if k and link_body[k - 1] == b:   # a later joint of the same body: at the identity in the previous link
            parent[k] = k - 1
        else:
            pb = m.body_parentid[b]
            parent[k] = body_link[pb]
            rot[k] = R[pb] @ quat_to_mat(m.body_quat[b])  # static parents: R, p are world poses
            pos[k] = p[pb] + R[pb] @ m.body_pos[b]
        if j >= 0:
            jtype[k], jaxis[k], jpos[k] = m.jnt_type[j], m.jnt_axis[j], m.jnt_pos[j]
            qposadr[k], dofadr[k] = m.jnt_qposadr[j], m.jnt_dofadr[j]
            dofnum[k] = {FREE: 6, BALL: 3}.get(int(m.jnt_type[j]), 1)
    mass, com, inertia, gmass, gmoment = _inertias(m, body_link, n, R, p)
    return Links(name=tuple(names), parent=parent, mocap=mocap, pos=pos, rot=rot,
                 jnt_type=jtype, jnt_axis=jaxis, jnt_pos=jpos, qposadr=qposadr, dofadr=dofadr, dofnum=dofnum,
                 mass=mass, com=com, inertia=inertia, gravcomp_mass=gmass, gravcomp_moment=gmoment)


def _joints(m, link_jnt):
    n = len(link_jnt)
    out = dict(qpos0=np.zeros(n), springref=np.zeros(n), springquat=np.tile([1.0, 0, 0, 0], (n, 1)),
               stiffness=np.zeros(n), limited=np.zeros(n, bool), range=np.zeros((n, 2)), margin=np.zeros(n),
               solref=np.zeros((n, 2)), solimp=np.zeros((n, 5)), actfrclimited=np.zeros(n, bool),
               actfrcrange=np.zeros((n, 2)))
    for k, j in enumerate(link_jnt):
        if j < 0:
            continue
        a = m.jnt_qposadr[j]
        if m.jnt_type[j] == BALL:
            out['springquat'][k] = m.qpos_spring[a:a + 4]
        elif m.jnt_type[j] != FREE:
            out['qpos0'][k], out['springref'][k] = m.qpos0[a], m.qpos_spring[a]
        out['stiffness'][k], out['limited'][k] = m.jnt_stiffness[j], m.jnt_limited[j]
        out['range'][k], out['margin'][k] = m.jnt_range[j], m.jnt_margin[j]
        out['solref'][k], out['solimp'][k] = m.jnt_solref[j], m.jnt_solimp[j]
        out['actfrclimited'][k], out['actfrcrange'][k] = m.jnt_actfrclimited[j], m.jnt_actfrcrange[j]
    return Joints(**out)


def _free_bodies(m, link_body, link_jnt):
    """mj_isFreeBody under implicitfast (MuJoCo 4: in any environment, constraints included)."""
    eligible = np.zeros(len(link_jnt), bool)
    if int(m.opt.integrator) == int(mj.mjtIntegrator.mjINT_IMPLICITFAST):
        for k, (b, j) in enumerate(zip(link_body, link_jnt)):
            if j >= 0 and m.body_jntnum[b] == 1 and m.jnt_type[j] == FREE:
                eligible[k] = m.tree_dofnum[m.dof_treeid[m.jnt_dofadr[j]]] == 6
    return FreeBodies(eligible=eligible)


def export(m, name='model'):
    """TreeModel of a compiled MjModel (read only)."""
    check(m, name)
    link_body, link_jnt, body_link = _link_joints(m)
    jnt_link = np.zeros(m.njnt, int)
    jnt_link[link_jnt[link_jnt >= 0]] = np.flatnonzero(link_jnt >= 0)
    R, p = _body_frames(m, body_link)
    links = _links(m, link_body, link_jnt, body_link, R, p)
    dofs = Dofs(link=jnt_link[m.dof_jntid], parent=m.dof_parentid.copy(), armature=m.dof_armature.copy(),
                damping=m.dof_damping.copy(), frictionloss=m.dof_frictionloss.copy(),
                invweight0=m.dof_invweight0.copy(), friction_solref=m.dof_solref.copy(),
                friction_solimp=m.dof_solimp.copy())
    return TreeModel(
        name=name, nq=m.nq, nv=m.nv, nmocap=m.nmocap, links=links, dofs=dofs, joints=_joints(m, link_jnt),
        body_link=body_link, jnt_link=jnt_link, body_invweight0=m.body_invweight0.copy(), geom_body=m.geom_bodyid.copy(),
        bodies=frames(body_link, R, p, np.arange(m.nbody), np.zeros((m.nbody, 3)), np.tile([1.0, 0, 0, 0], (m.nbody, 1))),
        geoms=frames(body_link, R, p, m.geom_bodyid,
                     *local_frames(m, m.geom_bodyid, m.geom_pos, m.geom_quat, m.geom_sameframe)),
        sites=frames(body_link, R, p, m.site_bodyid,
                     *local_frames(m, m.site_bodyid, m.site_pos, m.site_quat, m.site_sameframe)),
        tendons=tendons(m, name, _require), actuators=actuators(m, jnt_link, name, _require),
        equalities=equalities(m, body_link, jnt_link, R, p, name, _require),
        free_bodies=_free_bodies(m, link_body, link_jnt), noslip_iterations=int(m.opt.noslip_iterations),
        noslip_tolerance=float(m.opt.noslip_tolerance),
        islands=not m.opt.disableflags & mj.mjtDisableBit.mjDSBL_ISLAND, gravity=m.opt.gravity.copy(),
        timestep=float(m.opt.timestep), pyramidal=m.opt.cone == mj.mjtCone.mjCONE_PYRAMIDAL,
        euler=m.opt.integrator == mj.mjtIntegrator.mjINT_EULER,
        eulerdamp=not m.opt.disableflags & mj.mjtDisableBit.mjDSBL_EULERDAMP, iterations=int(m.opt.iterations),
        ls_iterations=int(m.opt.ls_iterations))
