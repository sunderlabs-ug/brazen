"""MuJoCo C side: one control step of physics from recorded states, stepped by MuJoCo's own
threaded C++ rollout (mujoco.rollout: a thread pool, one MjData per thread, mj_step in a tight
C loop; Python only enters once per batch). Sensors are disabled because our step computes
none (this only makes MuJoCo faster); every other option is the scene's."""
import time

import mujoco as mj
import numpy as np
from mujoco import rollout

from scenes import model_for, param_groups

STATE = mj.mjtState.mjSTATE_FULLPHYSICS.value
CONTROL = int(mj.mjtState.mjSTATE_CTRL.value | mj.mjtState.mjSTATE_MOCAP_POS.value | mj.mjtState.mjSTATE_MOCAP_QUAT.value
              | mj.mjtState.mjSTATE_EQ_ACTIVE.value)


class MujocoBatch:
    def __init__(self, scene):
        st = scene.states
        self.scene, self.n_states = scene, len(st['qpos'])
        self.group, reps = param_groups(st)
        self.models = [model_for(scene.model, st, i) for i in reps]
        for m in self.models:
            m.opt.disableflags |= int(mj.mjtDisableBit.mjDSBL_SENSOR.value)
        m = self.models[0]
        d = mj.MjData(m)
        self.init = np.zeros((self.n_states, mj.mj_stateSize(m, STATE)))
        self.ctrl = np.zeros((self.n_states, mj.mj_stateSize(m, CONTROL)))
        for i in range(self.n_states):
            self.set(d, i)
            mj.mj_getState(m, d, self.init[i], STATE)
            mj.mj_getState(m, d, self.ctrl[i], CONTROL)
        self.warm = st['qacc_warmstart']

    def set(self, d, i):
        st = self.scene.states
        mj.mj_resetData(self.models[self.group[i]], d)
        d.qpos[:], d.qvel[:], d.ctrl[:] = st['qpos'][i], st['qvel'][i], st['ctrl'][i]
        d.mocap_pos[:], d.mocap_quat[:] = st['mocap_pos'][i], st['mocap_quat'][i]
        d.eq_active[:] = st['eq_active'][i]
        d.qacc_warmstart[:] = st['qacc_warmstart'][i]

    def time(self, n_env, nthread, repeats, qpos_noise=0.0):
        """Wall seconds of each of `repeats` rollouts of one control step for n_env envs (states
        tiled), after one warm-up, and the final states; nthread 1 runs in the calling thread.
        qpos_noise shifts every qpos by that times N(0, 1): MuJoCo's own sensitivity to the change."""
        idx = np.arange(n_env) % self.n_states
        models = [self.models[g] for g in self.group[idx]]
        datas = [mj.MjData(self.models[0]) for _ in range(nthread)]
        k = self.scene.substeps
        init, ctrl, warm = self.init[idx], np.repeat(self.ctrl[idx][:, None, :], k, axis=1), self.warm[idx]
        if qpos_noise:   # the full physics state is time, qpos, ...
            nq = self.models[0].nq
            init[:, 1:1 + nq] += qpos_noise * np.random.default_rng(0).standard_normal((n_env, nq))
        out = np.empty((n_env, k, init.shape[1]))
        times = []
        with rollout.Rollout(nthread=0 if nthread == 1 else nthread) as r:
            for rep in range(repeats + 1):
                t0 = time.perf_counter()
                r.rollout(models, datas, init, ctrl, control_spec=CONTROL, nstep=k, initial_warmstart=warm, state=out,
                          skip_checks=rep > 0)
                times.append(time.perf_counter() - t0)
        return times[1:], out[:, -1]

    def reference(self, idx):
        """Single-threaded mj_step over one control step from states idx: the state after the
        first step and after the last, and per step contacts, constraint rows and Newton
        iterations (MuJoCo counts per island; the largest island count is the step's)."""
        k, nv = self.scene.substeps, self.models[0].nv
        d = mj.MjData(self.models[0])
        rec = dict(qvel1=np.zeros((len(idx), nv)), qpos1=[], qposK=[], ncon=[], nefc=[], niter=[])
        for j, i in enumerate(idx):
            m = self.models[self.group[i]]
            self.set(d, i)
            for s in range(k):
                mj.mj_step(m, d)
                rec['ncon'].append(d.ncon)
                rec['nefc'].append(d.nefc)
                rec['niter'].append(int(np.max(d.solver_niter[:max(1, d.nisland)])))
                if s == 0:
                    rec['qvel1'][j] = d.qvel
                    rec['qpos1'].append(d.qpos.copy())
            rec['qposK'].append(d.qpos.copy())
        return {k: np.array(v) for k, v in rec.items()}

    def opt(self):
        o = self.models[0].opt
        return dict(timestep=o.timestep, integrator=int(o.integrator), cone=int(o.cone), solver=int(o.solver),
                    iterations=o.iterations, tolerance=o.tolerance, ls_iterations=o.ls_iterations,
                    ls_tolerance=o.ls_tolerance, noslip_iterations=o.noslip_iterations, impratio=o.impratio,
                    disableflags=int(o.disableflags), enableflags=int(o.enableflags), nq=self.models[0].nq,
                    nv=self.models[0].nv, ngeom=self.models[0].ngeom, param_sets=len(self.models))
