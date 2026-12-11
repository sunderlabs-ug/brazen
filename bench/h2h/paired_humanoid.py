"""Alternate the two GPU engines that accept humanoid, each in its own venv.

Run after setup_engines.sh. Keep both processes resident, issue one rollout at
a time and reverse the order every pair to limit clock and temperature bias.
Use the cooperative MLX solver across all sizes. At 65,536 worlds this
raises its default cutoff of 16,384. run_all.py keeps the original cutoff.
"""
import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import workloads as W  # noqa: E402

STEPS = W.WORKLOADS['humanoid']['steps']
WARMUPS, PAIRS = 2, 10


def worker(engine, n):
    import numpy as np
    from eng_mujoco import reference

    m, start = W.load('humanoid')
    ref = reference(m, start, STEPS, 1)[0][0]
    batch = W.tile(start, n)
    if engine == 'brazen':
        from eng_brazen import Engine
        sim = Engine('humanoid', m, batch, n)
    else:
        from eng_luc import Engine
        sim = Engine('humanoid', m, batch, n, fused=True, cooperative=True)
    print('READY', flush=True)
    for _ in sys.stdin:
        sim.reset()
        load = os.getloadavg()[0]
        t0 = time.perf_counter_ns()
        sim.run(STEPS)
        elapsed = (time.perf_counter_ns() - t0) / 1e6
        load = max(load, os.getloadavg()[0])
        # As in worker.py, compare final positions. MLX's separate contact
        # diagnostic replays dynamics and is exercised by worker.py --trace
        # on the smallest batch, outside the paired measurements.
        error = np.max(np.abs(sim.qpos() - ref))
        if not error < 1e-5:
            raise RuntimeError(f'{engine} final qpos error {error}')
        print('TRIAL', elapsed, load, error, flush=True)


def receive(proc, marker):
    for line in proc.stdout:
        parts = line.split()
        if parts and parts[0] == marker:
            return parts[1:]
    raise RuntimeError(f'worker exited before {marker}')


def compare(venvs, n):
    workers = {}
    interpreters = {'brazen': sys.executable, 'luc_fused': venvs / 'luc/.venv/bin/python'}
    try:
        for engine, python in interpreters.items():
            proc = subprocess.Popen([python, '-I', __file__, '--worker', engine, str(n)],
                                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
            workers[engine] = proc
            receive(proc, 'READY')
        results = {engine: dict(wall_ms=[], load1=[], max_abs_qpos=0.) for engine in workers}
        for pair in range(-WARMUPS, PAIRS):
            for engine in (list(workers) if pair % 2 == 0 else reversed(workers)):
                proc = workers[engine]
                print('run', file=proc.stdin, flush=True)
                ms, load, err = map(float, receive(proc, 'TRIAL'))
                if pair >= 0:
                    rec = results[engine]
                    rec['wall_ms'].append(ms)
                    rec['load1'].append(load)
                    rec['max_abs_qpos'] = max(rec['max_abs_qpos'], err)
    finally:
        for proc in workers.values():
            proc.stdin.close()
        for proc in workers.values():
            proc.wait()

    for rec in results.values():
        rec['env_steps_per_s'] = n * STEPS * 1000 / statistics.median(rec['wall_ms'])
    a, b = results.values()
    wins = sum(x < y for x, y in zip(a['wall_ms'], b['wall_ms']))
    provisional = max(a['load1'] + b['load1']) > 6.
    print(f"{n:6d}  Brazen {a['env_steps_per_s']/1e6:.3f}  MLX {b['env_steps_per_s']/1e6:.3f} M env-steps/s  "
          f"Brazen faster in {wins}/{PAIRS} pairs  provisional={provisional}", flush=True)
    return dict(envs=n, provisional=provisional, brazen_faster_pairs=wins, **results)


if __name__ == '__main__':
    if sys.argv[1:2] == ['--worker']:
        worker(sys.argv[2], int(sys.argv[3]))
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument('--venvs', type=Path, required=True)
        parser.add_argument('--out', type=Path, required=True)
        args = parser.parse_args()
        data = dict(workload='humanoid', steps=STEPS, warmup_pairs=WARMUPS, pairs=PAIRS,
                    order='Brazen then batched MLX, reversed every pair',
                    mlx_options={'coop_max_worlds': 'batch size'},
                    records=[compare(args.venvs, n) for n in W.WORKLOADS['humanoid']['sizes']])
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
