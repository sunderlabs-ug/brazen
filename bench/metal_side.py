"""Our side: the same control step on the Metal contact solver (brazen.gpu_sim.RigidSim:
kinematics, the scene collision pass and the contact step, all `substeps` steps in one command
buffer), from the same recorded states with the same run-time parameters."""
import time

import mujoco as mj
import numpy as np

from brazen import _metal as rm
from brazen.cpu_sim import link_limits
from brazen.gpu_sim import RigidSim

from scenes import model_for, param_groups


class MetalBatch:
    def __init__(self, scene, n_env, idx=None):
        st, m = scene.states, scene.model
        self.scene, self.n_env = scene, n_env
        self.sim = sim = RigidSim(m, n_env, scene.focus, **scene.sim_kwargs)
        group, reps = param_groups(st)
        limited = np.array([link_limits(sim.tm, model_for(m, st, i)) for i in reps])[group]
        affine = m.actuator_biastype == mj.mjtBias.mjBIAS_AFFINE
        bias = np.where(affine[None, :, None], st['bias'], 0.0)
        idx = np.arange(n_env) % len(st['qpos']) if idx is None else np.asarray(idx)
        self.idx = idx
        self.args = (st['qpos'][idx], st['qvel'][idx], st['ctrl'][idx], st['mocap_pos'][idx], st['mocap_quat'][idx],
                     st['gain'][idx], bias[idx])
        self.kw = dict(warm=st['qacc_warmstart'][idx], eq_active=st['eq_active'][idx],
                       frictionloss=st['frictionloss'][idx], limited=limited[idx])
        self.program = [sim.sc.full_program] * scene.substeps

    def reset(self):
        self.sim.set_state(*self.args, **self.kw)

    def _require_ok(self):
        bad = np.flatnonzero(self.sim.status[:self.n_env])
        if len(bad):
            codes = np.unique(self.sim.status[bad]).tolist()
            raise RuntimeError(f'{self.scene.name}: {len(bad)} of {self.n_env} envs failed (status {codes})')

    def time(self, repeats):
        """(wall seconds, GPU seconds) of each of `repeats` control steps from the recorded
        states, after one warm-up; the last repeat's Newton solves that ended without passing
        the gradient test, of how many; and its final qpos. Raises when an env's step failed."""
        wall, gpu = [], []
        for rep in range(repeats + 1):
            self.reset()
            t0 = time.perf_counter()
            ms = self.sim.sc._checked(rm.run(self.sim.sc.ctx, self.program))
            wall.append(time.perf_counter() - t0)
            gpu.append(ms * 1e-3)
        self._require_ok()
        solves = dict(unconverged_solves=int(self.sim.unconverged.sum()), solves=self.n_env * self.scene.substeps)
        return wall[1:], gpu[1:], solves, self.sim.qpos.copy()

    def reference(self):
        """Step by step over one control step: qvel and qpos after the first step, qpos after the
        last, and per step contacts, constraint rows and Newton iterations of every env."""
        self.reset()
        rec = dict(ncon=[], nrows=[], niter=[])
        for s in range(self.scene.substeps):
            self.sim.run(1)
            it, rows, con, _ = self.sim.stats.T
            rec['niter'].append(it.copy()); rec['nrows'].append(rows.copy()); rec['ncon'].append(con.copy())
            if s == 0:
                rec['qvel1'], rec['qpos1'] = self.sim.qvel.copy(), self.sim.qpos.copy()
        rec['qposK'] = self.sim.qpos.copy()
        self._require_ok()
        rec['failed'], rec['unconverged'] = 0, int(self.sim.unconverged.sum())
        return {k: np.array(v) for k, v in rec.items()}
