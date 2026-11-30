#!/usr/bin/env python
"""GPU time of every dispatch of one physics step of a bench scene, each in its own command
buffer, replayed in step order from the recorded states; plus the full step and a whole
control step (all substeps in one command buffer). Prints JSON."""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from metal_side import MetalBatch  # noqa: E402
from scenes import build_scene  # noqa: E402

from brazen import _metal as rm  # noqa: E402


def profile(name, n, reps):
    scene = build_scene(name)
    b = MetalBatch(scene, n)
    sim, sc = b.sim, b.sim.sc
    steps = [sc.extra_dispatches[0]] + [d for stage in sc.stages for d in stage] + sc.extra_dispatches[1:]
    progs = [(d[0], rm.program(sc.ctx, [d])) for d in steps]
    acc = {}
    for _ in range(reps):
        b.reset()
        for k, p in progs:
            acc.setdefault(k, []).append(rm.run(sc.ctx, [p]))
    full = []
    for _ in range(reps):
        b.reset()
        full.append(rm.run(sc.ctx, [sc.full_program]))
    b.reset()
    rm.run(sc.ctx, b.program)
    control = []
    for _ in range(reps):
        b.reset()
        control.append(rm.run(sc.ctx, b.program))
    b._require_ok()
    ms = float(np.median(control))
    st = sim.stats
    return dict(scene=name, n_env=n, substeps=scene.substeps, load=os.getloadavg(),
                dispatch_ms={k: round(float(np.median(v)), 4) for k, v in acc.items()},
                dispatch_sum_ms=float(sum(np.median(v) for v in acc.values())),
                one_step_ms=float(np.median(full)), control_step_ms=ms, per_physics_step_ms=ms / scene.substeps,
                env_steps_per_s=n * scene.substeps / (ms * 1e-3), work_lists=sc.work.tolist(),
                mean_newton_iters=float(st[:, 0].mean()), mean_rows=float(st[:, 1].mean()),
                mean_contacts=float(st[:, 2].mean()))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('scenes', nargs='*', default=['nist_round_8_board', 'pickplace_panda', 'go2_stand', 'go2_trot'])
    ap.add_argument('--envs', type=int, default=16384)
    ap.add_argument('--reps', type=int, default=7)
    ap.add_argument('--out', type=Path)
    a = ap.parse_args()
    res = [profile(s, a.envs, a.reps) for s in a.scenes]
    text = json.dumps(res, indent=1)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(text)
    print(text)


if __name__ == '__main__':
    main()
