"""MuJoCo C 4.0.1 float64 reference per workload: qpos after the workload's steps and contacts per
step, serial mj_step from the first N_REF start states (the unmodified model).

    python bench/h2h/ref.py --out-dir DIR"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

import workloads as W  # noqa: E402
from eng_mujoco import reference  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--out-dir', type=Path, required=True)
ap.add_argument('--workloads', nargs='*', default=list(W.WORKLOADS))
a = ap.parse_args()
a.out_dir.mkdir(parents=True, exist_ok=True)
for wl in a.workloads:
    m, st = W.load(wl)
    qpos, ncon = reference(m, st, W.WORKLOADS[wl]['steps'], W.N_REF)
    np.savez(a.out_dir / f'ref_{wl}.npz', qpos=qpos, ncon=ncon)
    print(f'{wl:20s} {len(qpos)} states, contacts/step {ncon.mean():.3f}')
