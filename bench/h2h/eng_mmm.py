"""mujoco-mac-metal 0.4.0 (PyPI), MuJoCo 3.10.0, torch MPS: MetalSimulation under the first
stepping profile that accepts the model; timing as its pendulum_scaling.py (sync before and after)."""
import os

import numpy as np
import torch
from mujoco_metal import MetalSimulation

from workloads import contact_off

PROFILES = ('contact_free_euler_v1', 'contact_free_motor_euler_v1', 'contact_free_passive_euler_v1',
            'joint_constraints_euler_v1', 'contact_free_implicitfast_v1', 'friction_contact_euler_v1',
            'normal_contact_euler_v1')
CTRL_PROFILES = ('contact_free_motor_euler_v1',)


class Engine:
    name = 'mujoco_mac_metal'

    def __init__(self, wl, m, st, n):
        if os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK') != '0':
            raise RuntimeError('set PYTORCH_ENABLE_MPS_FALLBACK=0 (no silent CPU fallback)')
        self.rewrites = contact_off(m, 'flag')
        self.st, self.n = st, n
        errors = {}
        for p in PROFILES:
            try:
                self.sim = MetalSimulation(m, n, qpos=st['qpos'], qvel=st['qvel'], profile=p)
                self.profile = p
                break
            except (ValueError, RuntimeError, NotImplementedError) as e:
                errors[p] = f'{type(e).__name__}: {e}'
        else:
            raise ValueError('no stepping profile accepts the model: ' + ' | '.join(f'{k}: {v}' for k, v in errors.items()))
        self.rejected = errors
        self.ctrl = None
        if np.any(st['ctrl']):
            if self.profile not in CTRL_PROFILES:
                raise ValueError(f'nonzero ctrl but profile {self.profile} takes none')
            self.ctrl = torch.tensor(st['ctrl'], dtype=torch.float32, device='mps').contiguous()

    def reset(self):
        self.sim.state.reset(qpos=self.st['qpos'], qvel=self.st['qvel'])
        torch.mps.synchronize()

    def run(self, steps):
        if self.ctrl is None:
            self.sim.step(steps)
        else:
            self.sim.step(steps, ctrl=self.ctrl)
        torch.mps.synchronize()

    def qpos(self):
        snap = self.sim.state.snapshot()
        if np.any(snap.status != 0):
            raise RuntimeError(f'native failure status in {int(np.count_nonzero(snap.status))} worlds')
        return np.array(snap.qpos, np.float64)

    def meta(self):
        return dict(precision='float32 (MPS)', profile=self.profile, rewrites=self.rewrites,
                    profiles_rejected=self.rejected, notes='contacts per step not exposed')
