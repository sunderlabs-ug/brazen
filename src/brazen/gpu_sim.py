"""Batched float32 simulation of one MuJoCo model on the GPU: kinematics, the scene collision
pass (collision/scene.py) and the contact step (native/rs_*.metal) in one command buffer
per step, all envs on the shared model. Golden: brazen/step.py with MuJoCo C's contacts.

The general path uses one SIMD group per env. Small contact-free Euler models can
batch steps within a lane (gpu_tiny.py). The env-local frame has its origin at the
FOCUS link (e.g. the manipulated part) at the start of each step,
so collision and constraint geometry stay small in float32. An env whose step fails (row or
contact overflow, a non-positive-definite matrix) keeps its status code and stops (later steps
skip it) until set_state sets it again; step() raises on one, run() leaves it to the caller."""
from dataclasses import replace

import numpy as np

from . import _metal as rm

from .collision.native import NATIVE
from .collision.scene import SceneCollision
from .diagnostics import BrazenError
from .export import export
from .force_limits import check as check_force_limits
from .collision.geoms import BOX, HFIELD
from .gpu_model import DEFAULT_CON, DEFAULT_ROWS, DEFAULT_WORK, LANES, fused_solve, header, simulation_buffers
from .gpu_tiny import TinyStepBatch, planar_axis
from .hfield_gpu import header_lines, payload_lines
from .model import FREE, WORLD

SMOOTH_FILES = ('rs_chol.metal', 'rs_kin.metal', 'rs_tree.metal', 'rs_dyn.metal')
STEP_FILES = ('rs_common.metal', *SMOOTH_FILES, 'rs_rows.metal', 'rs_contacts.metal', 'rs_newton.metal', 'rs_wide.metal', 'rs_solve.metal',
              'rs_qcqp.metal', 'rs_noslip.metal', 'rs_integrate.metal', 'rs_screw.metal', 'rs_step.metal', 'rs_kernels.metal', 'rs_reset.metal')
STEP_KERNELS = ('rs_kin_kernel', 'rs_prepare_kernel', 'rs_newton_kernel', 'rs_integrate_kernel')
STATUS = {1: 'constraint rows overflow', 2: 'Newton Hessian not positive definite', 3: 'implicit matrix not positive definite',
          4: 'mass matrix not positive definite', 5: 'contacts overflow',
          6: 'non-finite force or acceleration'}


def _swept_box_defines(m, tm, layout, names):
    fixed_name, moving_name = names
    fixed, moving = m.geom(fixed_name).id, m.geom(moving_name).id
    fixed_link, moving_link = tm.geoms.link[[fixed, moving]]
    if m.geom_type[fixed] != BOX or m.geom_type[moving] != BOX:
        raise ValueError("swept_pair requires two box geoms")
    if fixed_link != WORLD and tm.links.mocap[fixed_link] < 0:
        raise ValueError("swept_pair requires a fixed world or mocap geom first")
    if moving_link == WORLD or tm.links.jnt_type[moving_link] != FREE:
        raise ValueError("swept_pair requires a free body geom second")
    ids = np.flatnonzero((layout.pairs == sorted((fixed, moving))).all(axis=1))
    if len(ids) != 1:
        raise ValueError("swept_pair must be a collidable pair in the model")
    k = int(ids[0])
    if tm.pyramidal or layout.pp.margin[k] != 0 or layout.pp.gap[k] != 0:
        raise ValueError("swept_pair requires elliptic contacts with zero margin and gap")
    return k, [f'#define RS_SWEEP_PAIR {k}', f'#define RS_SWEEP_FIXED {fixed}', f'#define RS_SWEEP_MOVING {moving}',
            f'#define RS_SWEEP_DOF {int(tm.links.dofadr[moving_link])}',
            f'#define RS_SWEEP_ORDER {1 if layout.pairs[k, 0] == fixed else -1}']


class RigidSim:
    def __init__(self, m, n_env, focus_body, max_con=DEFAULT_CON, max_rows=DEFAULT_ROWS, work_per_env=DEFAULT_WORK,
                 threads=64, screws=(), hfield=None, pair_friction=False, payload_body=None, link_dr=False,
                 model_iterations=False, env_source='', env_floats=0, env_global=0, force_limits=None, swept_pair=None,
                 memory_budget_bytes=None):
        """hfield: a hfield_gpu.HFieldGrid for the model's heightfield pairs (rc_hfield.metal);
        pair_friction: the pairs' sliding friction per env from the state (set_state); payload_body:
        a body that takes a per-env point-mass payload at its centre of mass; link_dr: each link's mass
        and centre of mass and each dof's armature per env from the state (set_state); model_iterations:
        cap Newton and its line search at the model's opt.iterations and opt.ls_iterations (MuJoCo's
        semantics) instead of iterating to float32 convergence; env_source: more Metal source for the same
        library (kernels of your own that read the state and scratch); env_floats: per-env floats after the
        status words in buffer 29 for such kernels (`envbuf`, (E, env_floats)); env_global: floats after
        those (`envglobal`), shared by all envs; force_limits: a force_limits.ForceLimits of vendor-spec
        limits the model's forcerange cannot state; swept_pair: (fixed geom name, free geom name),
        one aligned box pair with translation-only motion and elliptic contacts. memory_budget_bytes
        limits the sum of Metal buffer lengths at creation and after each work-list growth."""
        if not 0 <= focus_body < m.nbody:
            raise BrazenError('invalid_focus', 'focus_body', f'Body {focus_body} does not exist.',
                              f'Choose a body id from 0 to {m.nbody - 1}.')
        self.tm = tm = export(m)
        if force_limits is not None:
            check_force_limits(force_limits, tm)
            self.tm = tm = replace(tm, force_limits=force_limits)
        self.m, self.n_env = m, n_env
        probe = SceneCollision.layout(m)
        self.pairs, self.pp = probe.pairs, probe.pp
        lines = [f'#define PAIR_FRICTION {int(pair_friction)}', f'#define LINK_DR {int(link_dr)}']
        tiny = (not tm.noslip_iterations and hfield is None and swept_pair is None and not env_source and not screws
                and TinyStepBatch.supports(tm, probe.pairs))
        fused = not env_source and fused_solve(tm)
        if tiny:
            lines.append('#define RS_TINY_NO_CONTACT 1')
            if not link_dr and payload_body is None:
                axis = planar_axis(tm)
                if axis is not None:
                    lines.append(f'#define RS_PLANAR_AXIS {axis}')
        if model_iterations:
            lines += [f'#define NEWTON_ITERS {min(50, tm.iterations)}', f'#define LS_ITERS {min(20, tm.ls_iterations)}']
        if payload_body is not None:
            lines += payload_lines(tm, m, payload_body)
        if hfield is not None:
            lines += header_lines(hfield, probe.pairs, probe.pp, m.geom_type)
        self.sweep_pair_id = -1
        if swept_pair is not None:
            self.sweep_pair_id, sweep_lines = _swept_box_defines(m, tm, probe, swept_pair)
            lines += sweep_lines
        hdr = header(tm, probe.pairs, probe.pp, m.geom_bodyid, int(tm.body_link[focus_body]), max_rows, max_con,
                     m.opt.impratio, screws, extra=lines, fused=fused)
        files = STEP_FILES + (('rc_hfield_warp.metal', 'rc_hfield.metal') if hfield is not None else ())
        if swept_pair is not None:
            files += ('rs_swept_box.metal',)
        if tiny:
            files += ('rs_serial.metal', *SMOOTH_FILES, 'rs_planar.metal', 'rs_tiny.metal')
        extra = hdr + '\n'.join((NATIVE / f).read_text() for f in files) + '\n' + env_source
        from .gpu_cpu import layout
        self.offsets = layout(hdr)
        sizes = self.offsets['ST_STRIDE'], self.offsets['SC_STRIDE']
        table = 0 if hfield is None else hfield.heights.size
        kernels = ('rs_kin_kernel', 'rs_solve_kernel') if fused else STEP_KERNELS
        stages = [(k, LANES, LANES) for k in kernels]
        if tm.noslip_iterations:
            stages.insert(-1, ('rs_noslip_kernel', LANES, LANES))
        if hfield is not None:   # after the scene pass, before the step: kinematics, pass, heightfield, step
            stages.insert(1, ('rc_hfield_kernel', len(self._hf_pairs(m, probe)), 64))
        if swept_pair is not None:
            stages.insert(1, ('rs_swept_box_kernel', 1, 64))
        frames, extra_sizes = simulation_buffers(tm, self.offsets, n_env, table, env_floats, env_global)
        self.sc = SceneCollision(m, n_env, max_con=max_con, work_per_env=work_per_env, threads=threads,
                                 extra_source=extra, extra_sizes=extra_sizes,
                                 extra_stages=stages, memory_budget_bytes=memory_budget_bytes, layout=probe,
                                 frames=frames)
        self._tiny = TinyStepBatch(self.sc.ctx, n_env, LANES) if tiny else None
        self.st_stride, self.sc_stride = sizes
        self.state = rm.view(self.sc.ctx, 27, 'f').reshape(n_env, self.st_stride)
        sc_all = rm.view(self.sc.ctx, 28, 'f')
        self.scratch = sc_all[:n_env * self.sc_stride].reshape(n_env, self.sc_stride)
        if hfield is not None:
            sc_all[n_env * self.sc_stride:] = hfield.heights.ravel()
        self.hfield, self.pair_friction, self.link_dr = hfield, pair_friction, link_dr
        self.status = rm.view(self.sc.ctx, 29, 'i')[:n_env]
        tail = rm.view(self.sc.ctx, 29, 'f')[n_env:]
        self.envbuf = tail[:n_env * env_floats].reshape(n_env, env_floats) if env_floats else None
        self.envglobal = tail[n_env * env_floats:] if env_global else None

    @staticmethod
    def _hf_pairs(m, layout):
        return [k for k, (a, b) in enumerate(layout.pairs) if m.geom_type[a] == HFIELD or m.geom_type[b] == HFIELD]

    def set_state(self, q, qd, ctrl, mocap_pos=None, mocap_quat=None, gain=None, bias=None, envs=None, xfrc=None,
                  warm=None, eq_active=None, frictionloss=None, limited=None, hf=None, pair_friction=None, payload=None,
                  link_mass=None, link_com=None, armature=None):
        """State of the envs `envs` (default all; arrays have one row per env set) and their
        status cleared; actuator gain (E, U) and bias (E, U, 3) default to the model's; xfrc
        (E, L, 6) applied wrenches per link at its origin (cpu_sim.link_wrenches), default none;
        warm (E, NV) the solver's warmstart (MuJoCo's qacc_warmstart), default zero; eq_active
        (E, NEQ), frictionloss (E, NV) and limited (E, L): MuJoCo's d.eq_active, dof_frictionloss and
        per-link jnt_limited (cpu_sim.link_limits), default the model's; hf (E, 5) the heightfield tile
        placement (hfield_gpu.HFieldGrid.placement); pair_friction (E, NP) sliding friction per pair in
        the scene pass's order (default the model's); payload (E,) kg at the payload body; link_mass (E, L),
        link_com (E, L, 3) in the link frame and armature (E, NV) for link_dr sims (default the model's)."""
        tm, nu = self.tm, len(self.tm.actuators.gain)
        envs = np.arange(self.n_env) if envs is None else np.asarray(envs)
        s = self.state[envs]
        n = len(envs)
        s[:, :tm.nq], s[:, tm.nq:tm.nq + tm.nv], s[:, tm.nq + tm.nv:tm.nq + tm.nv + nu] = q, qd, ctrl
        o = tm.nq + tm.nv + nu
        if tm.nmocap:
            s[:, o:o + 3 * tm.nmocap] = np.reshape(mocap_pos, (n, -1))
            s[:, o + 3 * tm.nmocap:o + 7 * tm.nmocap] = np.reshape(mocap_quat, (n, -1))
        o += 7 * tm.nmocap
        if nu:
            s[:, o:o + nu] = tm.actuators.gain if gain is None else gain
            s[:, o + nu:o + 4 * nu] = np.reshape(tm.actuators.bias if bias is None else bias, (-1, 3 * nu))
        nl = len(tm.links.parent)
        s[:, o + 4 * nu:o + 4 * nu + 6 * nl] = 0.0 if xfrc is None else np.reshape(xfrc, (n, -1))
        s[:, o + 4 * nu + 6 * nl:o + 4 * nu + 6 * nl + tm.nv] = 0.0 if warm is None else warm
        lo, neq = self.offsets, len(tm.equalities.type)
        s[:, lo['ST_EQACT']:lo['ST_EQACT'] + neq] = tm.equalities.active if eq_active is None else eq_active
        s[:, lo['ST_FRIC']:lo['ST_FRIC'] + tm.nv] = tm.dofs.frictionloss if frictionloss is None else frictionloss
        s[:, lo['ST_LIM']:lo['ST_LIM'] + nl] = tm.joints.limited if limited is None else limited
        s[:, lo['ST_HF']:lo['ST_HF'] + 5] = 0.0 if hf is None else hf
        if pair_friction is not None and not self.pair_friction:
            raise ValueError('pair_friction given, but the sim was built without pair_friction=True')
        if self.pair_friction:   # the state holds a friction per pair only for PAIR_FRICTION models
            s[:, lo['ST_PFRIC']:lo['ST_PFRIC'] + len(self.pp.friction)] = \
                self.pp.friction[:, 0] if pair_friction is None else pair_friction
        s[:, lo['ST_PAYLOAD']] = 0.0 if payload is None else payload
        if (link_mass is not None or link_com is not None or armature is not None) and not self.link_dr:
            raise ValueError('per-env link inertia given, but the sim was built without link_dr=True')
        if self.link_dr:
            s[:, lo['ST_LMASS']:lo['ST_LMASS'] + nl] = tm.links.mass if link_mass is None else link_mass
            s[:, lo['ST_LCOM']:lo['ST_LCOM'] + 3 * nl] = np.reshape(tm.links.com if link_com is None else link_com, (-1, 3 * nl))
            s[:, lo['ST_ARM']:lo['ST_ARM'] + tm.nv] = tm.dofs.armature if armature is None else armature
        s[:, lo['ST_STATS'] + 4] = 0.0
        self.state[envs] = s
        self.status[envs] = 0

    def set_ctrl(self, ctrl):
        tm = self.tm
        self.state[:, tm.nq + tm.nv:tm.nq + tm.nv + len(tm.actuators.gain)] = ctrl

    @property
    def qpos(self):
        return self.state[:, :self.tm.nq]

    @property
    def qvel(self):
        return self.state[:, self.tm.nq:self.tm.nq + self.tm.nv]

    def views(self):
        """Per-env views (no copies) of what the last step left in scratch: link poses R (E, L, 3, 3)
        and P (E, L, 3), joint axes (E, L, 3) and spatial velocities V and velocity-product accelerations ACC (E, L, 6)
        about the env-local origin (E, 3), all at the step's start; motion subspaces S (E, NV, 6);
        Newton's qacc (E, NV); row forces (E, MAXROWS) and per contact in rows its first row and
        dim (E, MAXCON, 8); the collision pass's contact slots (E, MAXCON, 14) and their counts."""
        o, sc, n = self.offsets, self.scratch, self.n_env
        nl, nv = len(self.tm.links.parent), self.tm.nv
        cut = lambda k, size, shape: sc[:, o[k]:o[k] + size].reshape(n, *shape)  # noqa: E731
        mr = (o['SC_D'] - o['SC_AREF'])
        mc = (o['SC_ZONE'] - o['SC_CON']) // 8
        return dict(R=cut('SC_R', 9 * nl, (nl, 3, 3)), P=cut('SC_P', 3 * nl, (nl, 3)), origin=cut('SC_ORIGIN', 3, (3,)),
                    axis=cut('SC_AXIS', 3 * nl, (nl, 3)),
                    S=cut('SC_S', 6 * nv, (nv, 6)), V=cut('SC_V', 6 * nl, (nl, 6)), ACC=cut('SC_ACC', 6 * nl, (nl, 6)),
                    qacc=sc[:, o['SC_W'] + o['TW_QACC']:o['SC_W'] + o['TW_QACC'] + nv], force=cut('SC_FORCE', mr, (mr,)),
                    con=cut('SC_CON', 8 * mc, (mc, 8)), ncon_rows=sc[:, o['SC_COUNT'] + 1],
                    contacts=self.sc.contacts_buf[:n * self.sc.max_con * 14].reshape(n, self.sc.max_con, 14),
                    ncontacts=self.sc.counts[:n])

    @property
    def stats(self):
        """Per env: Newton iterations, rows, contacts (0 under pyramidal cones, whose contacts are plain
        rows; views()['ncontacts'] counts them), noslip sweeps of the last step."""
        o = self.offsets['ST_STATS']
        return self.state[:, o:o + 4]

    @property
    def unconverged(self):
        """Per env: Newton solves since set_state that ended without passing the gradient test."""
        return self.state[:, self.offsets['ST_STATS'] + 4]

    def _programs(self, n):
        return self._tiny.programs(n) if self._tiny is not None else [self.sc.full_program] * n

    def run(self, n=1):
        """n steps in one command buffer; failed envs stop with their status (self.status); returns GPU ms."""
        return self.sc._checked(rm.run(self.sc.ctx, self._programs(n)), retry=True)

    def step(self, n=1):
        """n steps; raises when an env fails; returns GPU ms."""
        ms = 0.0
        for _ in range(n):
            ms += self.sc.run_program()
            bad = np.flatnonzero(self.status[:self.n_env])
            if len(bad):
                e = int(bad[0])
                code = int(self.status[e])
                fix = {1: 'Increase max_rows.', 5: 'Increase max_con.',
                       6: 'Look for NaN or infinity in the controls, applied wrenches and state.'}.get(code, 'Check the model inertias and constraints.')
                raise BrazenError('step_failed', f'status[{e}]',
                                  f'env {e}: {STATUS.get(code, code)} ({len(bad)} envs failed)', fix)
        return ms
