"""lucidrains' MuJoCo Warp fork, MLX engine (mujoco_warp.mps.robot.BatchedEngine), float32.
fused=False is its bench.py protocol (one step(), then mx.eval, per physics step);
fused=True runs all steps through step(substeps=N) and evaluates once."""
import mlx.core as mx
import mujoco as mj
import numpy as np
from mujoco_warp.mps.robot import BatchedEngine

from workloads import contact_off


class Engine:
    name = 'mlx_warp_fork'

    def __init__(self, wl, m, st, n, fused=False, *, cooperative=False):
        self.rewrites = contact_off(m, 'contype')
        ccd = int(mj.mjtDisableBit.mjDSBL_MULTICCD) | int(mj.mjtDisableBit.mjDSBL_NATIVECCD)
        if m.opt.disableflags & ccd != ccd and np.any(m.geom_margin):
            # mujoco_warp refuses margin > 0 with native CCD or multi-CCD; on these models no contact
            # goes through CCD (MuJoCo C qpos is bit-identical with both off; the agreement column re-checks)
            m.opt.disableflags |= ccd
            self.rewrites.append('native CCD and multi-CCD disabled (margin > 0 refused otherwise)')
        kwargs = {'coop_max_worlds': n} if cooperative else {}
        self.eng = BatchedEngine(m, nworld=n, **kwargs)
        if cooperative and not self.eng.coop:
            raise RuntimeError('MLX did not select the cooperative solver')
        self.st, self.n, self.fused = st, n, fused
        if np.any(st['warm']):
            self.rewrites.append('recorded warmstart dropped (set_state zeroes it)')

    def reset(self):
        self.eng.set_state(self.st['qpos'], self.st['qvel'], self.st['ctrl'])
        mx.eval(self.eng.qpos, self.eng.qvel)

    def run(self, steps):
        if self.fused:
            self.eng.step(substeps=steps)
        else:
            for _ in range(steps):
                self.eng.step()
                mx.eval(self.eng.qpos, self.eng.qvel)
        mx.eval(self.eng.qpos, self.eng.qvel)

    def qpos(self):
        return np.array(self.eng.qpos, np.float64)

    def ncon_trace(self, steps, k):
        self.reset()
        out = []
        for _ in range(steps):
            self.eng.step()
            out.append(np.array(self.eng.ncon)[:k].reshape(-1))
        if np.any(np.array(self.eng.overflow)):
            raise RuntimeError('contact row overflow')
        return np.array(out)

    def meta(self):
        e = self.eng
        return dict(precision='float32 (MLX)', coop=bool(getattr(e, 'coop', False)), fused=self.fused,
                    rewrites=self.rewrites, notes='Euler + pyramidal only (other options raise); Newton tolerance '
                    'floored at 1e-6; warmstart zero after set_state')
