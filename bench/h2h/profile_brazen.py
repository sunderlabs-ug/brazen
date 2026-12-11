"""Profile the shared humanoid rollout on Metal. Run alongside bench/roofline.py.

Isolated stages use a separate command buffer per dispatch. The CPU counting
build estimates scalar operations for the first environment by algorithm phase
using the GPU's actual inputs and contacts. These are algorithmic counts, not
GPU instruction counters. They exclude collision and redundant SIMD work.
The GPU can combine phases or move row assembly into the solve dispatch.
"""
import json
import os
import statistics
import tempfile
import time
from pathlib import Path

import numpy as np

from brazen import _metal as rm
from brazen.gpu_cpu import StepCounter
from brazen.gpu_model import header
from eng_brazen import Engine
from workloads import WORKLOADS, load, tile


def profile(n=16384):
    model, states = load('humanoid')
    steps = WORKLOADS['humanoid']['steps']
    engine = Engine('humanoid', model, tile(states, n), n)
    sim = engine.sim
    sc = sim.sc
    max_rows = sim.offsets['SC_D'] - sim.offsets['SC_AREF']
    with tempfile.TemporaryDirectory() as d:
        hdr = header(sim.tm, sim.pairs, sim.pp, model.geom_bodyid, int(sim.tm.body_link[1]),
                     max_rows, sc.max_con, model.opt.impratio)
        (Path(d) / 'rs_model.h').write_text(hdr)
        count = StepCounter(d, d)
        engine.reset()
        engine.run(steps)
        dispatch = [(cmd[0], rm.program(sc.ctx, [cmd])) for cmd in sc.full_dispatches]
        times = {key: [] for key, _ in dispatch}
        operations, stats = [], []
        engine.reset()
        views = sim.views()
        for _ in range(steps):
            st = sim.state[0].copy()
            for key, program in dispatch:
                times[key].append(rm.run(sc.ctx, [program]))
            if sim.status.any():
                raise RuntimeError(f'failed step with status {np.unique(sim.status)}')
            contacts = views['contacts'][0, :views['ncontacts'][0]]
            operations.append(count(st, contacts))
            stats.append([*sim.stats[0, :2], len(contacts)])
        reference = sim.state.copy()

    # Compare GPU timestamps with the time a caller waits for the full rollout.
    gpu, wall = [], []
    for _ in range(7):
        engine.reset()
        start = time.perf_counter()
        ms = sim.run(steps)
        if sim.status.any():
            raise RuntimeError(f'failed rollout with status {np.unique(sim.status)}')
        wall.append((time.perf_counter() - start) * 1000)
        gpu.append(ms)
    np.testing.assert_array_equal(sim.state, reference)
    parts = ('kinematics', 'dynamics_and_rows', 'newton', 'integration_and_noslip')
    return dict(model='humanoid', envs=n, steps=steps, load=os.getloadavg(),
                scratch_bytes_per_env=sim.sc_stride * 4, collision_work_bytes=2 * 6 * sc.capacity * 4,
                median_dispatch_ms={k: statistics.median(v) for k, v in times.items()},
                mean_cpu_scalar_ops_per_env_step=dict(zip(parts, np.mean(operations, axis=0).tolist())),
                mean_iterations_rows_contacts=np.mean(stats, axis=0).tolist(),
                gpu_ms=gpu, wall_ms=wall, median_wall_minus_gpu_ms=statistics.median(np.subtract(wall, gpu)))


if __name__ == '__main__':
    print(json.dumps(profile(), indent=2))
