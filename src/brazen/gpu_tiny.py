"""Batched dispatch for small undamped Euler models with no candidate contacts."""
from operator import index
from struct import pack

from . import _metal as rm

# Bound the steps in a dispatch and the number of registered programs on a context.
_STEPS_PER_DISPATCH = 256


class TinyStepBatch:
    @staticmethod
    def supports(model, pairs):
        return (0 < model.nv <= 4 and len(pairs) == 0 and model.euler
                and model.nq == model.nv and not model.nmocap and len(model.actuators.gain) <= 4
                and not len(model.equalities.type) and not len(model.tendons.adr)
                and (not model.eulerdamp or not model.dofs.damping.any()))

    def __init__(self, ctx, n_env, lanes):
        self.ctx = ctx
        self.n_env = n_env
        self.lanes = lanes
        self._programs = {}

    def _program(self, steps):
        if steps not in self._programs:
            params = pack('2I', self.n_env, steps)
            dispatch = ('rs_tiny_step_kernel', (self.n_env, 1, 1), (self.lanes, 1, 1), params)
            groups = (self.n_env + self.lanes - 1) // self.lanes
            serial = ('rs_serial_kernel', (groups, 1, 1), (self.lanes, 1, 1), params)
            self._programs[steps] = rm.program(self.ctx, [serial, dispatch] if steps > 1 else [dispatch])
        return self._programs[steps]

    def programs(self, steps):
        full, tail = divmod(max(index(steps), 0), _STEPS_PER_DISPATCH)
        programs = [self._program(_STEPS_PER_DISPATCH)] * full if full else []
        if tail:
            programs.append(self._program(tail))
        return programs
