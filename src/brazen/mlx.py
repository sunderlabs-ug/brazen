"""Shared Metal buffers for MLX policies. Install with `pip install 'brazen[mlx]'`."""
from operator import index

import mlx.core as mx
import numpy as np

from . import _metal as rm
from .collision.native import NATIVE

_METAL = (8, 0)  # DLPack kDLMetal, Apple silicon's single GPU
_STATE = 27


class _BufferView:
    def __init__(self, sim, buffer, width, stride, offset, rows):
        self._geometry = (sim.sc.ctx, buffer, rows, width, stride, offset)

    def __dlpack_device__(self):
        return _METAL

    def __dlpack__(self, *, stream=None, max_version=None, dl_device=None, copy=None):
        # Brazen's run and step return only after their Metal command buffer completes.
        if copy or (dl_device is not None and dl_device != _METAL):
            raise BufferError('Brazen exposes a shared Metal view')
        return rm.dlpack_view(*self._geometry)


def _view(sim, buffer, width, stride, offset=0, rows=None):
    # Keep imports alive through MLX GPU completion handlers. In particular,
    # finalizing a temporary DLPack owner there during CPython shutdown can
    # try to acquire the GIL after the interpreter has stopped.
    key = (buffer, width, stride, offset, sim.n_env if rows is None else rows)
    cache = vars(sim).setdefault('_mlx_imports', {})
    if key not in cache:
        cache[key] = mx.from_dlpack(_BufferView(sim, *key), copy=False)
    return cache[key][:]


def state_view(sim):
    """Return live MLX views of qpos and qvel without copying.

    Treat these like RigidSim's NumPy views. Finish any MLX work that reads them
    before mutating or stepping the same sim. For a stable snapshot, evaluate an
    MLX copy before the next write.
    """
    nq, nv = sim.tm.nq, sim.tm.nv
    return (_view(sim, _STATE, nq, sim.st_stride),
            _view(sim, _STATE, nv, sim.st_stride, nq))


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
    return sim.sc._checked(rm.run(sim.sc.ctx, sim._programs(steps), capsule, *shape), retry=True)


def state_matrix(sim):
    """Live (E, ST_STRIDE) state. Evaluate a copy to save a reset bank."""
    return _view(sim, _STATE, sim.st_stride, sim.st_stride)


def envglobal_view(sim):
    """Live 1-D float32 view of the shared storage for custom environment kernels."""
    if sim.envglobal is None:
        raise ValueError('RigidSim was created without env_global storage')
    offset = sim.n_env + (0 if sim.envbuf is None else sim.envbuf.size)
    size = sim.envglobal.size
    return _view(sim, 29, size, size, offset, rows=1).reshape(-1)


def envbuf_view(sim):
    """Live (E, env_floats) float32 view of per-environment kernel storage."""
    if sim.envbuf is None:
        raise ValueError('RigidSim was created without env_floats storage')
    width = sim.envbuf.shape[1]
    return _view(sim, 29, width, width, sim.n_env)


def status_view(sim):
    """Live int32 failure codes, one per environment. Zero means no fatal error."""
    return mx.view(_view(sim, 29, 1, 1), mx.int32).reshape(-1)


def views(sim):
    """Live zero-copy views with the shapes and timing of RigidSim.views().

    Read only slots below the corresponding counts and only for healthy rows.
    Cache these views across steps. Evaluate derived outputs before stepping.
    """
    out = {}
    for name, a in sim.views().items():
        if name == 'contacts':
            buffer, base = 20, sim.sc.contacts_buf
        elif name == 'ncontacts':
            buffer, base = 18, sim.sc.counts
        else:
            buffer, base = 28, sim.scratch
        offset = (a.ctypes.data - base.ctypes.data) // a.itemsize
        v = _view(sim, buffer, a.size // sim.n_env, a.strides[0] // a.itemsize, offset)
        out[name] = (mx.view(v, mx.uint32) if name == 'ncontacts' else v).reshape(a.shape)
    return out


def masked_reset(sim, mask, states):
    """Restore selected rows from a matching simulation state bank on Metal.

    Provide (E,) bool and (E, ST_STRIDE) float32 MLX arrays. Resets status
    and solver counters, clears contacts and dynamics and refreshes kinematics.
    Custom envbuf/envglobal and user observations are the caller's responsibility.
    Returns GPU milliseconds after the command completes, like run().
    """
    if not isinstance(mask, mx.array) or mask.shape != (sim.n_env,) or mask.dtype != mx.bool_:
        raise ValueError(f'expected an MLX bool mask of shape ({sim.n_env},)')
    shape = (sim.n_env, sim.st_stride)
    if not isinstance(states, mx.array) or states.shape != shape or states.dtype != mx.float32:
        raise ValueError(f'expected an MLX float32 state bank of shape {shape}')
    packed = mx.concatenate([mask[:, None].astype(mx.float32), states], axis=1, stream=mx.gpu)
    capsule = packed.__dlpack__(dl_device=_METAL, copy=False)
    return rm.run(sim.sc.ctx, [], capsule, *packed.shape, True)


def site_pose(sim, site_id):
    """MLX world position and rotation at the start of the last substep or masked reset."""
    site_id = index(site_id)
    sites = sim.tm.sites
    if not 0 <= site_id < len(sites.link):
        raise IndexError('invalid site id')
    link = int(sites.link[site_id])
    pos, rot = mx.array(sites.pos[site_id], mx.float32), mx.array(sites.rot[site_id], mx.float32)
    if link == -1:
        return mx.broadcast_to(pos, (sim.n_env, 3)), mx.broadcast_to(rot, (sim.n_env, 3, 3))
    o, stride = sim.offsets, sim.sc_stride
    R = _view(sim, 28, 9, stride, o['SC_R'] + 9 * link).reshape(-1, 3, 3)
    P = _view(sim, 28, 3, stride, o['SC_P'] + 3 * link)
    return _view(sim, 28, 3, stride, o['SC_ORIGIN']) + (P + R @ pos), R @ rot


_philox = mx.fast.metal_kernel(
    name='brazen_philox',
    input_names=['keys', 'lanes', 'episodes'],
    output_names=['samples'],
    source="""
        uint i = thread_position_in_grid.x;
        uint a = episodes[i], b = keys[1], c = 0, d = 0;
        uint x = keys[0], y = lanes[i];
        for (int j = 0; j < 10; ++j) {
            uint hiA = metal::mulhi(a, 0xd2511f53u), hiC = metal::mulhi(c, 0xcd9e8d57u);
            uint loA = a * 0xd2511f53u, loC = c * 0xcd9e8d57u;
            a = hiC ^ b ^ x; b = loC; c = hiA ^ d ^ y; d = loA;
            x += 0x9e3779b9u; y += 0xbb67ae85u;
        }
        // The upper 24 bits are exactly representable, so 1.0 is excluded.
        for (int j = 0; j < 4; ++j)
            samples[4*i + j] = float(uint4(a, b, c, d)[j] >> 8) * 0x1p-24f;
    """)


def philox(seed, env_ids, episodes, stream=0):
    """One Philox4x32-10 block per row, as four float32 uniforms in [0,1).

    Key (seed, logical environment id), counter (episode, stream, 0, 0).
    Use a different stream for each domain and stable ids across batch sizes.
    """
    seed, stream = index(seed), index(stream)
    if not (0 <= seed < 2**32 and 0 <= stream < 2**32):
        raise ValueError('seed and stream must fit uint32')
    if (any(not isinstance(a, mx.array) or a.ndim != 1 or a.dtype != mx.uint32 for a in (env_ids, episodes))
            or not env_ids.size or env_ids.shape != episodes.shape):
        raise ValueError('expected matching nonempty MLX uint32 vectors of environment ids and episodes')
    keys = mx.array([seed, stream], mx.uint32)
    return _philox(inputs=[keys, env_ids, episodes], grid=(env_ids.size, 1, 1), threadgroup=(128, 1, 1),
                   output_shapes=[(env_ids.size, 4)], output_dtypes=[mx.float32], stream=mx.gpu)[0]


_wrench = mx.fast.metal_kernel(
    name='brazen_contact_wrench',
    input_names=['slots', 'counts', 'rows', 'forces', 'status', 'margin', 'weight', 'site'],
    output_names=['result'], source=(NATIVE / 'rs_mlx_wrench.metal').read_text(), ensure_row_contiguous=False)


class ContactWrench:
    """External contact force (N) and torque (N m) on the site's body subtree.

    Call after stepping. Returns (E, 6) in world axes, torque taken about the
    site at the last substep's start. Excludes gravity, inertia and all internal
    contacts. This is not a wrist force/torque sensor. Failed rows return NaNs.
    """

    def __init__(self, sim, site_id):
        site_id = index(site_id)
        if not 0 <= site_id < sim.m.nsite:
            raise IndexError('invalid site id')
        root = sim.m.site_bodyid[site_id]
        if root == 0:
            raise ValueError('contact wrench requires a site on a non-world body')
        sub = np.zeros(sim.m.nbody, np.float32)
        sub[root] = 1
        for b in range(root + 1, sim.m.nbody):
            sub[b] = sub[sim.m.body_parentid[b]]
        a, b = sim.m.geom_bodyid[sim.pairs].T
        v = views(sim)
        self._inputs = [v['contacts'], v['ncontacts'], v['con'], v['force'], status_view(sim),
                        mx.array(sim.pp.margin, mx.float32), mx.array(sub[b] - sub[a])]
        self._template = [('PYRAMID', bool(sim.tm.pyramidal)), ('SWEEP', sim.sweep_pair_id)]
        self._link = int(sim.tm.sites.link[site_id])
        self._pos = mx.array(sim.tm.sites.pos[site_id], mx.float32)
        self._n = sim.n_env
        if self._link == -1:
            self._origin = v['origin']
        else:
            self._R, self._P = v['R'][:, self._link], v['P'][:, self._link]

    def __call__(self):
        pos = self._pos - self._origin if self._link == -1 else self._P + self._R @ self._pos
        return _wrench(inputs=[*self._inputs, mx.contiguous(pos)], template=self._template, grid=(self._n, 1, 1),
                       threadgroup=(64, 1, 1), output_shapes=[(self._n, 6)], output_dtypes=[mx.float32], stream=mx.gpu)[0]
