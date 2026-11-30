"""One engine x workload x env count in its own process: build, warm up, time `repeats` runs of
the workload's physics steps from the same start (reset untimed; wall time includes the sync),
compare the final qpos with MuJoCo C, write one JSON record. An engine that cannot load the
model writes status 'unsupported' with its error. Run with `python -I` from any venv."""
import argparse
import json
import os
import platform
import statistics
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

import workloads as W  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--engine', required=True, choices=['brazen', 'mujoco_c', 'mmm', 'luc'])
ap.add_argument('--workload', required=True, choices=list(W.WORKLOADS))
ap.add_argument('--n', type=int, required=True)
ap.add_argument('--repeats', type=int, default=5)
ap.add_argument('--warmup', type=int, default=2)
ap.add_argument('--ref', type=Path, help='reference npz from ref.py')
ap.add_argument('--mj-path', default='batch', choices=['batch', 'rollout'])
ap.add_argument('--fused', action='store_true', help='MLX: all steps in one step(substeps=N) call')
ap.add_argument('--trace', action='store_true', help='also record contacts per step')
ap.add_argument('--out', type=Path, required=True)
a = ap.parse_args()

w = W.WORKLOADS[a.workload]
rec = dict(engine=a.engine, workload=a.workload, n=a.n, steps=w['steps'], repeats=a.repeats, pid=os.getpid(),
           python=platform.python_version(), platform=platform.platform())
if a.engine == 'mujoco_c':
    rec['engine'] = f'mujoco_c_{a.mj_path}'
if a.engine == 'luc' and a.fused:
    rec['engine'] = 'luc_fused'


def write():
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rec, indent=1, default=lambda x: x.tolist() if hasattr(x, 'tolist') else str(x)))


m, st0 = W.load(a.workload)
import mujoco  # noqa: E402

rec.update(mujoco=mujoco.__version__, options=W.options(m))
st = W.tile(st0, a.n)
try:
    if a.engine == 'brazen':
        from eng_brazen import Engine
        eng = Engine(a.workload, m, st, a.n)
    elif a.engine == 'mujoco_c':
        from eng_mujoco import Engine
        eng = Engine(a.workload, m, st, a.n, path=a.mj_path, steps=w['steps'])
    elif a.engine == 'mmm':
        from eng_mmm import Engine
        eng = Engine(a.workload, m, st, a.n)
    else:
        from eng_luc import Engine
        eng = Engine(a.workload, m, st, a.n, fused=a.fused)
except Exception as e:  # the engine refuses the model: record why
    rec.update(status='unsupported', error=f'{type(e).__name__}: {e}', trace=traceback.format_exc(limit=3))
    write()
    print(f"{rec['engine']:18s} {a.workload:20s} n={a.n:7d} UNSUPPORTED {rec['error'][:200]}")
    sys.exit(0)
rec['options_used'] = W.options(m)   # after the engine's own rewrites
rec['meta'] = eng.meta()

try:
    for _ in range(a.warmup):
        eng.reset()
        eng.run(w['steps'])
    wall, load = [], []
    for _ in range(a.repeats):
        eng.reset()
        before = os.getloadavg()
        t0 = time.perf_counter()
        eng.run(w['steps'])
        wall.append(time.perf_counter() - t0)
        load.append([before, os.getloadavg()])
    q = eng.qpos()
except Exception as e:
    rec.update(status='failed', error=f'{type(e).__name__}: {e}', trace=traceback.format_exc(limit=4))
    write()
    print(f"{rec['engine']:18s} {a.workload:20s} n={a.n:7d} FAILED {rec['error'][:200]}")
    sys.exit(0)

med = statistics.median(wall)
rec.update(status='ok', wall_s=wall, median_wall_s=med, env_steps_per_s=a.n * w['steps'] / med,
           loadavg=load, max_load1=max(x[0][0] for x in load), nonfinite=int(np.count_nonzero(~np.isfinite(q))))
if a.ref:
    z = np.load(a.ref)
    k = min(W.N_REF, a.n)
    idx = np.arange(k) % len(z['qpos'])   # one start state: every env is compared with it
    d = np.abs(q[:k] - z['qpos'][idx]).max(axis=1)
    rec['agree'] = dict(envs=k, max_abs_qpos=float(d.max()), median_env_max_abs_qpos=float(np.median(d)))
    if a.trace and hasattr(eng, 'ncon_trace'):
        try:
            c = eng.ncon_trace(w['steps'], k)
            ref = z['ncon'][:, idx]
            rec['agree'].update(ncon_mean=float(c.mean()), ncon_mean_mujoco=float(ref.mean()),
                                ncon_equal_frac=float((c == ref).mean()))
        except Exception as e:
            rec['agree']['ncon_error'] = f'{type(e).__name__}: {str(e)[:300]}'
write()
print(f"{rec['engine']:18s} {a.workload:20s} n={a.n:7d} {rec['env_steps_per_s'] / 1e6:8.3f} M env-steps/s  "
      f"median {med * 1e3:8.2f} ms  load {rec['max_load1']:.1f}  "
      f"qpos diff {rec.get('agree', {}).get('max_abs_qpos', float('nan')):.2e}")
