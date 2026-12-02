"""Brazen (brazen.gpu_sim.RigidSim): every physics step of a timed run in one command buffer;
wall time includes submit and wait, as in bench/metal_side.py."""
import numpy as np

from brazen.gpu_sim import RigidSim
from workloads import WORKLOADS, contact_off


class Engine:
    name = 'brazen'

    def __init__(self, wl, m, st, n):
        self.rewrites = contact_off(m, 'native')
        w = WORKLOADS[wl]
        focus = m.body(w['focus']).id if 'focus' in w else 1
        self.sim = RigidSim(m, n_env=n, focus_body=focus, **w.get('sim_kw', {}))
        self.st, self.n = st, n

    def reset(self):
        s = self.st
        kw = dict(warm=s['warm'])
        if self.sim.tm.nmocap:
            kw.update(mocap_pos=s['mocap_pos'], mocap_quat=s['mocap_quat'])
        if s['eq_active'].shape[1]:
            kw['eq_active'] = s['eq_active']
        self.sim.set_state(s['qpos'], s['qvel'], s['ctrl'], **kw)

    def run(self, steps):
        self.sim.run(steps)
        bad = np.flatnonzero(self.sim.status[:self.n])
        if len(bad):
            raise RuntimeError(f'{len(bad)} of {self.n} envs failed (status {np.unique(self.sim.status[bad]).tolist()})')

    def qpos(self):
        return np.array(self.sim.qpos, np.float64)

    def ncon_trace(self, steps, k):
        """Contacts of the first k envs after each of `steps` single steps (from reset), from the
        collision pass: the solver's stats report 0 under pyramidal cones, whose contacts are plain rows."""
        self.reset()
        out = []
        for _ in range(steps):
            self.run(1)
            out.append(np.array(self.sim.views()['ncontacts'][:k]))
        return np.array(out)

    def meta(self):
        return dict(precision='float32', notes='integrator, cone and solver taken from the model; unsupported '
                    'features raise at export', rewrites=self.rewrites)
