"""Export a compiled MuJoCo model into a TreeModel (model.py) for the rigid contact solver.

Links are MuJoCo weld groups: a body with a joint or a mocap body starts a link, every
body without a joint is merged into its parent's link (masses, centres of mass, inertia
tensors and gravity-compensated mass combined in the link frame; geoms, sites and
equality anchors re-expressed there). Bodies welded to the world are static (WORLD).
Supported: free, hinge and slide joints (one per body), mocap bodies, joint springs and
damping, gravity compensation on bodies, fixed tendons, CONNECT and JOINT equalities,
actuators with fixed gain and affine bias on joints or fixed tendons, elliptic or pyramidal
friction cones, the Newton solver, the implicitfast or Euler integrator. Anything else raises instead of being
approximated.
"""
import mujoco as mj
import numpy as np

from .spatial import quat_to_mat, shift_inertia
from .export_parts import actuators, equalities, frames, local_frames, tendons
from .model import FREE, NONE, WORLD, Dofs, FreeBodies, Joints, Links, TreeModel


def _require(ok, name, what):
    if not ok:
        raise ValueError(f'{name}: unsupported model feature: {what}')


def check(m, name, require=_require):
    """require(ok, name, what): _require raises on the first unsupported feature; pass a
    collector to list them all."""
    o = m.opt
    require(o.integrator in (mj.mjtIntegrator.mjINT_IMPLICITFAST, mj.mjtIntegrator.mjINT_EULER), name,
            'integrator other than implicitfast or Euler')
    require(o.solver == mj.mjtSolver.mjSOL_NEWTON, name, 'solver other than Newton')
    eulerdamp_off = o.integrator == mj.mjtIntegrator.mjINT_EULER and o.disableflags == mj.mjtDisableBit.mjDSBL_EULERDAMP
    require((o.disableflags == 0 or eulerdamp_off) and o.enableflags == 0, name, 'non-default physics flags')
    require(o.density == 0 and o.viscosity == 0 and not o.wind.any(), name, 'fluid forces')
    require(m.nflex == 0 and m.nplugin == 0, name, 'flex or plugins')
    require(not (m.jnt_type == mj.mjtJoint.mjJNT_BALL).any(), name, 'ball joints')
    require((m.body_jntnum <= 1).all(), name, 'body with several joints')
    require(not m.jnt_actgravcomp.any(), name, 'gravity compensation through actuators')
    require(not m.jnt_stiffnesspoly.any() and not m.dof_dampingpoly.any(), name, 'nonlinear springs or dampers')
    free = (m.jnt_type == mj.mjtJoint.mjJNT_FREE)
    require(not m.jnt_stiffness[free].any(), name, 'free joint stiffness')


def _link_roots(m):
    """Link index of every body (WORLD for bodies welded to the world) and the root body of each link."""
    body_link, roots = np.full(m.nbody, WORLD), []
    for b in range(1, m.nbody):
        if m.body_jntnum[b] > 0 or m.body_mocapid[b] >= 0:
            body_link[b] = len(roots)
            roots.append(b)
        else:
            body_link[b] = body_link[m.body_parentid[b]]
    return body_link, np.array(roots, int)


def _body_frames(m, body_link):
    """Every body's frame in its link frame: identity for link roots, the world pose for static
    bodies (their chain starts at the world body)."""
    R, p = np.tile(np.eye(3), (m.nbody, 1, 1)), np.zeros((m.nbody, 3))
    for b in range(1, m.nbody):
        parent = m.body_parentid[b]
        if m.body_jntnum[b] > 0 or m.body_mocapid[b] >= 0:
            continue
        R[b] = R[parent] @ quat_to_mat(m.body_quat[b])
        p[b] = p[parent] + R[parent] @ m.body_pos[b]
    return R, p


def _inertias(m, body_link, roots, R, p):
    n = len(roots)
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


def _links(m, body_link, roots, R, p):
    n = len(roots)
    parent, mocap = np.full(n, WORLD), np.full(n, -1)
    pos, rot = np.zeros((n, 3)), np.tile(np.eye(3), (n, 1, 1))
    jtype, jaxis, jpos = np.full(n, NONE), np.zeros((n, 3)), np.zeros((n, 3))
    qposadr, dofadr, dofnum = np.full(n, -1), np.full(n, -1), np.zeros(n, int)
    for k, b in enumerate(roots):
        pb = m.body_parentid[b]
        parent[k], mocap[k] = body_link[pb], m.body_mocapid[b]
        rot[k] = R[pb] @ quat_to_mat(m.body_quat[b])  # static parents: R, p are world poses
        pos[k] = p[pb] + R[pb] @ m.body_pos[b]
        if m.body_jntnum[b]:
            j = m.body_jntadr[b]
            jtype[k], jaxis[k], jpos[k] = m.jnt_type[j], m.jnt_axis[j], m.jnt_pos[j]
            qposadr[k], dofadr[k], dofnum[k] = m.jnt_qposadr[j], m.jnt_dofadr[j], m.body_dofnum[b]
    mass, com, inertia, gmass, gmoment = _inertias(m, body_link, roots, R, p)
    return Links(name=tuple(m.body(b).name for b in roots), parent=parent, mocap=mocap, pos=pos, rot=rot,
                 jnt_type=jtype, jnt_axis=jaxis, jnt_pos=jpos, qposadr=qposadr, dofadr=dofadr, dofnum=dofnum,
                 mass=mass, com=com, inertia=inertia, gravcomp_mass=gmass, gravcomp_moment=gmoment)


def _joints(m, roots):
    n = len(roots)
    out = dict(qpos0=np.zeros(n), springref=np.zeros(n), stiffness=np.zeros(n), limited=np.zeros(n, bool),
               range=np.zeros((n, 2)), margin=np.zeros(n), solref=np.zeros((n, 2)), solimp=np.zeros((n, 5)),
               actfrclimited=np.zeros(n, bool), actfrcrange=np.zeros((n, 2)))
    for k, b in enumerate(roots):
        if not m.body_jntnum[b]:
            continue
        j, a = m.body_jntadr[b], m.jnt_qposadr[m.body_jntadr[b]]
        out['qpos0'][k], out['springref'][k] = m.qpos0[a], m.qpos_spring[a]
        out['stiffness'][k], out['limited'][k] = m.jnt_stiffness[j], m.jnt_limited[j]
        out['range'][k], out['margin'][k] = m.jnt_range[j], m.jnt_margin[j]
        out['solref'][k], out['solimp'][k] = m.jnt_solref[j], m.jnt_solimp[j]
        out['actfrclimited'][k], out['actfrcrange'][k] = m.jnt_actfrclimited[j], m.jnt_actfrcrange[j]
    return Joints(**out)


def _free_bodies(m, roots):
    n = len(roots)
    enabled = (m.opt.integrator == mj.mjtIntegrator.mjINT_IMPLICITFAST and m.opt.density == 0 and m.opt.viscosity == 0
               and not m.opt.enableflags & mj.mjtEnableBit.mjENBL_INVDISCRETE)
    eligible = np.zeros(n, bool)
    for k, b in enumerate(roots):
        j = m.body_jntadr[b]
        if enabled and m.body_jntnum[b] == 1 and m.jnt_type[j] == FREE:
            tree = m.dof_treeid[m.jnt_dofadr[j]]
            eligible[k] = m.tree_dofnum[tree] == 6 and m.body_subtreemass[b] == m.body_mass[b]
    roots = np.asarray(roots)
    return FreeBodies(eligible=eligible, mass=m.body_mass[roots].copy(), inertia=m.body_inertia[roots].copy(),
                      ipos=m.body_ipos[roots].copy(), iquat=m.body_iquat[roots].copy(),
                      gravity=not m.opt.disableflags & mj.mjtDisableBit.mjDSBL_GRAVITY)


def export(m, name='model'):
    """TreeModel of a compiled MjModel (read only)."""
    check(m, name)
    body_link, roots = _link_roots(m)
    R, p = _body_frames(m, body_link)
    links = _links(m, body_link, roots, R, p)
    dofs = Dofs(link=body_link[m.dof_bodyid], parent=m.dof_parentid.copy(), armature=m.dof_armature.copy(),
                damping=m.dof_damping.copy(), frictionloss=m.dof_frictionloss.copy(),
                invweight0=m.dof_invweight0.copy(), friction_solref=m.dof_solref.copy(),
                friction_solimp=m.dof_solimp.copy())
    return TreeModel(
        name=name, nq=m.nq, nv=m.nv, nmocap=m.nmocap, links=links, dofs=dofs, joints=_joints(m, roots),
        body_link=body_link, body_invweight0=m.body_invweight0.copy(), geom_body=m.geom_bodyid.copy(),
        bodies=frames(body_link, R, p, np.arange(m.nbody), np.zeros((m.nbody, 3)), np.tile([1.0, 0, 0, 0], (m.nbody, 1))),
        geoms=frames(body_link, R, p, m.geom_bodyid,
                     *local_frames(m, m.geom_bodyid, m.geom_pos, m.geom_quat, m.geom_sameframe)),
        sites=frames(body_link, R, p, m.site_bodyid,
                     *local_frames(m, m.site_bodyid, m.site_pos, m.site_quat, m.site_sameframe)),
        tendons=tendons(m, name, _require), actuators=actuators(m, body_link, name, _require),
        equalities=equalities(m, body_link, R, p, name, _require),
        free_bodies=_free_bodies(m, roots), noslip_iterations=int(m.opt.noslip_iterations),
        noslip_tolerance=float(m.opt.noslip_tolerance), meaninertia=float(m.stat.meaninertia),
        islands=not m.opt.disableflags & mj.mjtDisableBit.mjDSBL_ISLAND, gravity=m.opt.gravity.copy(),
        timestep=float(m.opt.timestep), pyramidal=m.opt.cone == mj.mjtCone.mjCONE_PYRAMIDAL,
        euler=m.opt.integrator == mj.mjtIntegrator.mjINT_EULER,
        eulerdamp=not m.opt.disableflags & mj.mjtDisableBit.mjDSBL_EULERDAMP, iterations=int(m.opt.iterations),
        ls_iterations=int(m.opt.ls_iterations))
