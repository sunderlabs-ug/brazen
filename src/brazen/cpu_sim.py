"""MuJoCo stepping replaced by the float32 kernels' CPU build: collision (rc_*: the scene's
candidate pairs, bounding spheres, narrowphase) and the contact step (rs_*), for running real
episodes on these kernels while their controllers keep reading MuJoCo's data. `shadow(m)` patches mujoco.mj_step for one model:
mj_forward on the current state (as mj_step starts), then our step writes qpos and qvel."""
from contextlib import contextmanager

import tempfile

import mujoco as mj
import numpy as np

from .collision.native import build as build_narrow, mesh_tables, narrow_batch
from .collision.scene import Layout
from .export import export
from .gpu_cpu import CpuStep

_FORWARD, _STEP = mj.mj_forward, mj.mj_step


class CpuSim:
    def __init__(self, m, focus_body, work_dir, max_rows=256, max_con=64):
        work_dir = tempfile.mkdtemp(dir=work_dir)   # own builds: several simulators may share work_dir
        self.m, self.tm = m, export(m)
        lay = Layout(m)
        self.lay, self.cg, self.tables = lay, lay.cg, mesh_tables(m)
        self.step_lib = CpuStep(self.tm, lay.pairs, lay.pp, m.geom_bodyid, int(self.tm.body_link[focus_body]),
                                m.opt.impratio, max_rows, max_con, out_dir=work_dir)
        self.narrow = build_narrow(work_dir)
        reach = lay.pp.margin + lay.pp.gap
        g1, g2 = lay.pairs[:, 0], lay.pairs[:, 1]
        self.plane = self.cg.type[g1] == 0
        self.radius = self.cg.rbound[g1] + self.cg.rbound[g2] + reach
        self.on_gpu = lay.kind >= 0
        self.steps, self.status = 0, 0

    def contacts(self, xpose):
        """The collision pass on env-local float32 poses: (n, 14) rows as the GPU writes them."""
        pos = xpose[:, :3]
        g1, g2 = self.lay.pairs[:, 0], self.lay.pairs[:, 1]
        near = np.flatnonzero(self.on_gpu & (self.plane | (np.linalg.norm(pos[g1] - pos[g2], axis=1) <= self.radius)))
        a, b = g1[near], g2[near]
        gi = np.stack([self.cg.type[a], self.m.geom_dataid[a], self.cg.type[b], self.m.geom_dataid[b]], 1).astype(np.int32)
        geom_f = np.c_[xpose, self.cg.size, self.cg.rbound].astype(np.float32)   # pos 3, rot 9, size 3, rbound
        gf = np.ascontiguousarray(np.concatenate([geom_f[a], geom_f[b]], 1))
        mg = np.ascontiguousarray(np.stack([self.lay.pp.margin[near], self.lay.pp.gap[near]], 1), np.float32)
        return narrow_batch(self.narrow.lib, self.tables, np.ascontiguousarray(gi.ravel()), gf.ravel(), mg.ravel(),
                            near.astype(np.int32))

    def step(self, d):
        m = self.m
        _FORWARD(m, d)
        affine = m.actuator_biastype == mj.mjtBias.mjBIAS_AFFINE
        st = self.step_lib.state(d.qpos, d.qvel, d.ctrl, d.mocap_pos, d.mocap_quat, m.actuator_gainprm[:, 0],
                                 np.where(affine[:, None], m.actuator_biasprm[:, :3], 0.0), link_wrenches(self.tm, d),
                                 d.qacc_warmstart, d.eq_active, m.dof_frictionloss, link_limits(self.tm, m))
        sc, xpose = self.step_lib.kinematics(st)
        status = self.step_lib.step(st, sc, self.contacts(xpose))
        if status:
            raise RuntimeError(f'float32 step failed with status {status} at step {self.steps}')
        tm = self.tm
        d.qpos[:], d.qvel[:] = st[:tm.nq], st[tm.nq:tm.nq + tm.nv]
        w = self.step_lib.layout['ST_WARM']   # the next step's warmstart, as mj_step leaves it
        d.qacc_warmstart[:] = st[w:w + tm.nv]
        d.time += m.opt.timestep
        self.steps += 1


def link_limits(tm, m):
    """m.jnt_limited per link (the joint of each link's root body), the form the step kernels take."""
    out = tm.joints.limited.copy()
    for b in range(1, m.nbody):
        k = tm.body_link[b]
        if k >= 0 and m.body_jntnum[b] == 1 and m.jnt_type[m.body_jntadr[b]] != mj.mjtJoint.mjJNT_FREE:
            out[k] = bool(m.jnt_limited[m.body_jntadr[b]])
    return out


def link_wrenches(tm, d):
    """MuJoCo's xfrc_applied (force and torque at each body's COM) as one wrench per link at the
    link origin (L, 6), the form the step kernels take."""
    out = np.zeros((len(tm.links.parent), 6))
    for b in np.flatnonzero(np.abs(d.xfrc_applied).sum(1)):
        k = tm.bodies.link[b]
        R = d.xmat[b].reshape(3, 3) @ tm.bodies.rot[b].T
        origin = d.xpos[b] - R @ tm.bodies.pos[b]
        f, t = d.xfrc_applied[b, :3], d.xfrc_applied[b, 3:]
        out[k, :3] += f
        out[k, 3:] += t + np.cross(d.xipos[b] - origin, f)
    return out


@contextmanager
def shadow(sim):
    """mujoco.mj_step(sim.m, d) runs sim.step(d) inside the block (other models step as usual)."""
    def patched(m, d, *args):
        if m is sim.m:
            return sim.step(d)
        return _STEP(m, d, *args)
    mj.mj_step = patched
    try:
        yield sim
    finally:
        mj.mj_step = _STEP


@contextmanager
def rounded(m):
    """MuJoCo's own step with qpos and qvel rounded to float32 after every step: the baseline
    of how much a task outcome moves with float32 state resolution alone."""
    def patched(model, d, *args):
        _STEP(model, d, *args)
        if model is m:
            d.qpos[:] = d.qpos.astype(np.float32)
            d.qvel[:] = d.qvel.astype(np.float32)
    mj.mj_step = patched
    try:
        yield
    finally:
        mj.mj_step = _STEP
