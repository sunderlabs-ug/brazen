"""Shared Metal buffers for MLX policies. Install with `pip install 'brazen[mlx]'`."""
from operator import index

import mlx.core as mx

from . import _metal as rm

_METAL = (8, 0)  # DLPack kDLMetal, Apple silicon's single GPU
_STATE = 27


class _StateView:
    def __init__(self, sim, width, offset):
        self._geometry = (sim.sc.ctx, _STATE, sim.n_env, width, sim.st_stride, offset)

    def __dlpack_device__(self):
        return _METAL

    def __dlpack__(self, *, stream=None, max_version=None, dl_device=None, copy=None):
        # Brazen's run and step return only after their Metal command buffer completes.
        if copy or (dl_device is not None and dl_device != _METAL):
            raise BufferError('Brazen exposes a shared Metal view')
        return rm.dlpack_view(*self._geometry)


def state_view(sim):
    """Return live MLX views of qpos and qvel without copying.

    Treat these like RigidSim's NumPy views. Finish any MLX work that reads them
    before mutating or stepping the same sim. For a stable snapshot, evaluate an
    MLX copy before the next write.
    """
    nq, nv = sim.tm.nq, sim.tm.nv
    return (mx.from_dlpack(_StateView(sim, nq, 0), copy=False),
            mx.from_dlpack(_StateView(sim, nv, nq), copy=False))


def run(sim, controls, steps=1):
    """Evaluate an MLX float32 policy output, then run Brazen on Metal.

    Controls have shape (n_env, nu) and stay constant for all steps. One Metal
    dispatch writes them into the strided simulation state before the physics
    dispatches in the same command buffer. Returns GPU ms, as RigidSim.run does.
    Access the sim from one caller at a time.
    """
    steps = index(steps)
    if steps < 1:
        raise ValueError('steps must be positive')
    shape = (sim.n_env, len(sim.tm.actuators.gain))
    if shape[1] == 0:
        raise ValueError('MLX controls require a model with actuators')
    if not isinstance(controls, mx.array) or controls.shape != shape or controls.dtype != mx.float32:
        raise ValueError(f'expected an MLX float32 controls array of shape {shape}')
    controls = mx.contiguous(controls, stream=mx.gpu)
    # DLPack export evaluates the result and waits for MLX before Brazen reads it.
    capsule = controls.__dlpack__(dl_device=_METAL, copy=False)
    return sim.sc._checked(rm.run(sim.sc.ctx, [sim.sc.full_program] * steps, capsule, *shape))
