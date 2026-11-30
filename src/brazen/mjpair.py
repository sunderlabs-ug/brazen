"""MuJoCo C as the reference for one geom pair: a two-body model, poses in, mj_collision contacts out.

Geom specs are dicts: type ('box', 'cylinder', 'plane', 'mesh', 'sphere', 'capsule'), size,
and for meshes `vert` (n, 3). Geom 0 sits on a static world body, geom 1 on a free body,
so both poses are set directly. Used by the narrowphase tests and the probes.
"""
import mujoco as mj
import numpy as np

TYPES = dict(plane=mj.mjtGeom.mjGEOM_PLANE, sphere=mj.mjtGeom.mjGEOM_SPHERE, capsule=mj.mjtGeom.mjGEOM_CAPSULE,
             cylinder=mj.mjtGeom.mjGEOM_CYLINDER, box=mj.mjtGeom.mjGEOM_BOX, mesh=mj.mjtGeom.mjGEOM_MESH)


def _add(spec, body, name, g, margin):
    kw = dict(name=name, type=TYPES[g['type']], margin=margin, gap=g.get('gap', 0.0))
    if g['type'] == 'mesh':
        mesh = spec.add_mesh(name=f'{name}_mesh', uservert=np.asarray(g['vert'], float).ravel().tolist())
        kw['meshname'] = mesh.name
    else:
        kw['size'] = list(g['size']) + [0.0] * (3 - len(g['size']))
    return body.add_geom(**kw)


class PairProbe:
    """Compiled two-geom scene; `contacts(pose0, pose1)` returns MuJoCo C's contact list."""

    def __init__(self, geom0, geom1, margin=0.0):
        spec = mj.MjSpec()
        spec.option.integrator = mj.mjtIntegrator.mjINT_IMPLICITFAST
        _add(spec, spec.worldbody.add_body(name='b0', mocap=True), 'g0', geom0, margin)
        body = spec.worldbody.add_body(name='b1')
        body.add_freejoint()
        _add(spec, body, 'g1', geom1, margin)
        self.model = spec.compile()
        self.data = mj.MjData(self.model)

    def contacts(self, pos0, quat0, pos1, quat1):
        """List of dicts (pos, frame (3, 3), dist, geom (g0, g1), dim) in MuJoCo's order."""
        m, d = self.model, self.data
        d.mocap_pos[0], d.mocap_quat[0] = pos0, quat0
        d.qpos[:3], d.qpos[3:7] = pos1, quat1
        mj.mj_kinematics(m, d)
        mj.mj_collision(m, d)
        return [dict(pos=c.pos.copy(), frame=c.frame.reshape(3, 3).copy(), dist=float(c.dist),
                     geom=(int(c.geom1), int(c.geom2)), dim=int(c.dim)) for c in d.contact[:d.ncon]]

    def geom_poses(self):
        d = self.data
        return d.geom_xpos.copy(), d.geom_xmat.reshape(-1, 3, 3).copy()


def mujoco_contacts(m, d):
    """MuJoCo's active contacts (those with constraint rows) as the dicts constraints.build_rows takes."""
    return [dict(geom=(int(c.geom1), int(c.geom2)), pos=c.pos.copy(), frame=c.frame.reshape(3, 3).copy(), dist=float(c.dist),
                 includemargin=float(c.includemargin), dim=int(c.dim), friction=c.friction.copy(), solref=c.solref.copy(),
                 solreffriction=c.solreffriction.copy(), solimp=c.solimp.copy())
            for c in d.contact[:d.ncon] if c.efc_address >= 0]
