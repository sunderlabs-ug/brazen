"""MuJoCo C side through mujoco.batch (MuJoCo >= 3.17): many simulations of one model on a thread
pool, state rows loaded into a per-thread MjData, mj_step nstep times, saved back. Same recorded
states, run-time parameters and control step as mujoco_side.MujocoBatch (whose models, with
sensors disabled, it reuses)."""
import time

import mujoco as mj
import numpy as np
from mujoco import batch as mjbatch

INTEGRATION = mj.mjtState.mjSTATE_INTEGRATION.value


class MujocoBatchApi:
    def __init__(self, mb):
        """mb: a mujoco_side.MujocoBatch (models per parameter set, state setter)."""
        self.mb = mb
        m = mb.models[0]
        d = mj.MjData(m)
        self.rows = np.zeros((mb.n_states, mj.mj_stateSize(m, INTEGRATION)))
        for i in range(mb.n_states):   # qpos, qvel, ctrl, mocap, eq_active, warmstart of state i
            mb.set(d, i)
            mj.mj_getState(m, d, self.rows[i], INTEGRATION)

    def time(self, n_env, nthread, repeats):
        """Wall seconds of each of `repeats` control steps for n_env envs (states tiled), after one
        warm-up, and the final qpos (n_env, nq); nthread 1 runs in the calling thread."""
        mb, k = self.mb, self.mb.scene.substeps
        idx = np.arange(n_env) % mb.n_states
        b = mjbatch.Batch(mb.models[0], n_env, nthread=nthread)
        if len(mb.models) > 1:
            b.set_models([mb.models[g] for g in mb.group[idx]])
        rows = self.rows[idx]
        if b.state.shape != rows.shape:
            raise RuntimeError(f'batch state rows {b.state.shape} != recorded rows {rows.shape}')
        times = []
        for _ in range(repeats + 1):
            b.state[:] = rows
            t0 = time.perf_counter()
            b.step(nstep=k)
            times.append(time.perf_counter() - t0)
        return times[1:], b.bind('qpos').copy()
