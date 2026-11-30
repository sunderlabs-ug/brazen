"""MuJoCo C (float64) on 14 threads through mujoco.rollout and mujoco.batch, as in
bench/mujoco_side.py and bench/mujoco_batch.py; sensors disabled (no GPU engine computes them).
The timed path is chosen with --mj-path; run_all runs both and the report keeps the faster."""
import os

import mujoco as mj
import numpy as np
from mujoco import batch as mjbatch
from mujoco import rollout

FULL = mj.mjtState.mjSTATE_FULLPHYSICS.value
INTEGRATION = mj.mjtState.mjSTATE_INTEGRATION.value
CONTROL = int(mj.mjtState.mjSTATE_CTRL.value | mj.mjtState.mjSTATE_MOCAP_POS.value
              | mj.mjtState.mjSTATE_MOCAP_QUAT.value | mj.mjtState.mjSTATE_EQ_ACTIVE.value)
NTHREAD = int(os.environ.get('H2H_MJ_THREADS', '14'))
ROLLOUT_MAX_BYTES = 2 << 30   # rollout keeps every step's state; larger runs use batch only


def set_data(m, d, s, i):
    mj.mj_resetData(m, d)
    d.qpos[:], d.qvel[:], d.ctrl[:] = s['qpos'][i], s['qvel'][i], s['ctrl'][i]
    d.mocap_pos[:], d.mocap_quat[:] = s['mocap_pos'][i], s['mocap_quat'][i]
    d.eq_active[:] = s['eq_active'][i]
    d.qacc_warmstart[:] = s['warm'][i]


def rows(m, s, spec):
    d = mj.MjData(m)
    out = np.zeros((len(s['qpos']), mj.mj_stateSize(m, spec)))
    for i in range(len(out)):
        set_data(m, d, s, i)
        mj.mj_getState(m, d, out[i], spec)
    return out


class Engine:
    name = 'mujoco_c'

    def __init__(self, wl, m, st, n, path='batch', steps=1):
        m.opt.disableflags |= int(mj.mjtDisableBit.mjDSBL_SENSOR)
        self.m, self.st, self.n, self.path = m, st, n, path
        if path == 'rollout':
            if n * steps * mj.mj_stateSize(m, FULL) * 8 > ROLLOUT_MAX_BYTES:
                raise MemoryError(f'rollout trajectory buffer over {ROLLOUT_MAX_BYTES >> 30} GiB')
            self.init, self.ctrl = rows(m, st, FULL), rows(m, st, CONTROL)
            self.datas = [mj.MjData(m) for _ in range(NTHREAD)]
            self.r = rollout.Rollout(nthread=NTHREAD)
            self.out = np.empty((n, steps, self.init.shape[1]))
            self.first = True
        else:
            self.b = mjbatch.Batch(m, n, nthread=NTHREAD)
            self.rows = rows(m, st, INTEGRATION)

    def reset(self):
        if self.path == 'batch':
            self.b.state[:] = self.rows

    def run(self, steps):
        if self.path == 'batch':
            self.b.step(nstep=steps)
            return
        ctrl = np.repeat(self.ctrl[:, None, :], steps, axis=1)
        self.r.rollout([self.m] * self.n, self.datas, self.init, ctrl, control_spec=CONTROL, nstep=steps,
                       initial_warmstart=self.st['warm'], state=self.out, skip_checks=not self.first)
        self.first = False

    def qpos(self):
        if self.path == 'batch':
            return self.b.bind('qpos').copy()
        return self.out[:, -1, 1:1 + self.m.nq].copy()

    def meta(self):
        return dict(precision='float64', threads=NTHREAD, path=self.path, notes='sensors disabled', rewrites=[])


def reference(m, st, steps, k):
    """Serial mj_step from the first k start states: qpos after `steps` and contacts per step."""
    d = mj.MjData(m)
    qpos, ncon = [], []
    for i in range(min(k, len(st['qpos']))):
        set_data(m, d, st, i)
        c = []
        for _ in range(steps):
            mj.mj_step(m, d)
            c.append(d.ncon)
        qpos.append(d.qpos.copy())
        ncon.append(c)
    return np.array(qpos), np.array(ncon).T   # (k, nq), (steps, k)
