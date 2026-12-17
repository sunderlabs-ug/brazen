#!/usr/bin/env python
"""Brazen (Metal) against MuJoCo C 4.0.1 on the same Mac, same scenes, same states.

Per scene (bench/scenes.py): one control step of physics from full MuJoCo states
recorded in real episodes, tiled to N envs.
- MuJoCo C: mujoco.rollout (C++ thread pool, one MjData per thread) and mujoco.batch (state
  rows on a thread pool), each at 1 thread and a sweep of thread counts; the best count is then
  run at each of our batch sizes. Speedups are reported against the faster of the two.
- Brazen: RigidSim, all substeps in one command buffer; wall time around submit-and-wait
  (GPU time recorded too).
Throughput is env-steps/s = envs x physics steps / median wall time over --repeats runs.
Alongside: per-step agreement on a subset of states (velocity change after one step, positions
after the control step) and the work both sides did (contacts, constraint rows, Newton
iterations). Load average is recorded around every measurement."""
import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from scenes import SCENES, build_scene  # noqa: E402
QPOS_NOISE = 1e-8   # about what float32 resolves at these magnitudes


def sh(*cmd):
    return subprocess.run(cmd, capture_output=True, text=True).stdout.strip()


def machine():
    return dict(chip=sh('sysctl', '-n', 'machdep.cpu.brand_string'), p_cores=int(sh('sysctl', '-n', 'hw.perflevel0.physicalcpu')),
                e_cores=int(sh('sysctl', '-n', 'hw.perflevel1.physicalcpu')), memory_gb=int(sh('sysctl', '-n', 'hw.memsize')) / 2**30,
                gpu_cores=next((ln.split(':')[1].strip() for ln in sh('system_profiler', 'SPDisplaysDataType').splitlines()
                                if 'Total Number of Cores' in ln), None),
                macos=platform.mac_ver()[0], power=sh('pmset', '-g', 'ps').splitlines()[0] if sh('pmset', '-g', 'ps') else None,
                mujoco=__import__('mujoco').__version__)


def snapshot():
    free = [ln for ln in sh('memory_pressure').splitlines() if 'free percentage' in ln]
    others = [ln for ln in sh('pgrep', '-fl', 'python').splitlines() if ln.strip() and ln.split()[0] != str(os.getpid())]
    return dict(time=time.strftime('%Y-%m-%d %H:%M:%S'), load=os.getloadavg(), memory_free=free[0].split(':')[1].strip() if free else None,
                other_python_processes=len(others))


def rate(n, steps, times):
    return n * steps / float(np.median(times))


def measured(fn):
    """fn() under load-average bookkeeping: (result, load before, load after)."""
    before = os.getloadavg()[0]
    out = fn()
    return out, before, os.getloadavg()[0]


def mujoco_sweep(timer, steps, sweep_envs, threads, repeats, envs):
    rows = []
    for t in threads:
        times, lb, la = measured(lambda: timer(sweep_envs if t > 1 else min(sweep_envs, 1024), t, repeats))
        n = sweep_envs if t > 1 else min(sweep_envs, 1024)
        rows.append(dict(threads=t, envs=n, times_s=times, env_steps_per_s=rate(n, steps, times), load=[lb, la]))
        print(f'  mujoco {t:2d} threads, {n} envs: {rows[-1]["env_steps_per_s"]:,.0f} env-steps/s (load {lb:.1f})', flush=True)
    best = max(rows, key=lambda r: r['env_steps_per_s'])['threads']
    matched = []
    for n in envs:
        times, lb, la = measured(lambda: timer(n, best, repeats))
        matched.append(dict(threads=best, envs=n, times_s=times, env_steps_per_s=rate(n, steps, times), load=[lb, la]))
        print(f'  mujoco best ({best} threads), {n} envs: {matched[-1]["env_steps_per_s"]:,.0f}', flush=True)
    return dict(sweep=rows, best_threads=best, single_thread=rows[0] if threads[0] == 1 else None, matched=matched)


def agreement(ref, ours, qd0):
    # MuJoCo records one trajectory at a time. Metal snapshots the batch at each step.
    contacts = ours['ncon'].T
    mismatch = contacts != ref['ncon'].reshape(contacts.shape)
    dv_mj, dv = ref['qvel1'] - qd0, ours['qvel1'] - qd0
    err = np.linalg.norm(dv - dv_mj, axis=1) / np.maximum(np.linalg.norm(dv_mj, axis=1), 1e-3)
    dq = np.abs(ours['qposK'] - ref['qposK']).max(axis=1)
    dqd = np.abs(ours['qvel1'] - ref['qvel1']).max(axis=1)
    pct = lambda a, p: float(np.percentile(a, p))  # noqa: E731
    return dict(states=len(qd0), dv_rel_err_p50=pct(err, 50), dv_rel_err_p90=pct(err, 90), dv_rel_err_p99=pct(err, 99),
                qvel_after_step_absdiff_p50=pct(dqd, 50), qvel_after_step_absdiff_p99=pct(dqd, 99),
                qvel_scale_p50=pct(np.abs(ref['qvel1']).max(axis=1), 50),
                qpos_after_control_step_absdiff_p50=pct(dq, 50), qpos_after_control_step_absdiff_p99=pct(dq, 99),
                contact_count_disagreements=int(mismatch.sum()), contact_count_comparisons=int(mismatch.size),
                work=dict(mujoco=dict(contacts=float(np.mean(ref['ncon'])), rows=float(np.mean(ref['nefc'])),
                                      newton_iters=float(np.mean(ref['niter'])), newton_iters_max=int(np.max(ref['niter']))),
                          ours=dict(contacts=float(np.mean(ours['ncon'])), rows=float(np.mean(ours['nrows'])),
                                    newton_iters=float(np.mean(ours['niter'])), newton_iters_max=int(np.max(ours['niter'])),
                                    failed_envs=int(ours['failed_envs']), unconverged_solves=int(ours['unconverged_solves']),
                                    solves=int(ours['solves']))))


def contact_scene(name, a):
    from metal_side import MetalBatch
    from mujoco_side import MujocoBatch
    scene = build_scene(name)
    mb, k = MujocoBatch(scene), scene.substeps
    if a.mujoco_tolerance:   # sensitivity only: a looser MuJoCo solver tolerance (default 1e-8 is the scene's)
        for m in mb.models:
            m.opt.tolerance = a.mujoco_tolerance
    out = dict(scene=name, states=mb.n_states, physics_steps_per_env=k, mujoco_opt=mb.opt(), ours={})
    idx = np.linspace(0, mb.n_states - 1, min(a.check_states, mb.n_states)).astype(int)
    ref = mb.reference(idx)
    ours_ref = MetalBatch(scene, len(idx), idx).reference()
    out['agreement'] = agreement(ref, ours_ref, scene.states['qvel'][idx])
    print(f'{name}: {json.dumps(out["agreement"])}', flush=True)
    ours_final, mujoco_final = {}, {}
    for n in a.envs:
        batch = MetalBatch(scene, n)
        (wall, gpu, solves, ours_final[n]), lb, la = measured(lambda: batch.time(a.repeats))
        out['ours'][n] = dict(times_s=wall, gpu_s=gpu, env_steps_per_s=rate(n, k, wall), gpu_env_steps_per_s=rate(n, k, gpu),
                              **solves, load=[lb, la])
        print(f'  ours {n} envs: {out["ours"][n]["env_steps_per_s"]:,.0f} env-steps/s (GPU-time {out["ours"][n]["gpu_env_steps_per_s"]:,.0f}, '
              f'unconverged {solves["unconverged_solves"]} of {solves["solves"]} solves, load {lb:.1f})', flush=True)
        del batch

    def timer(n, threads, repeats):
        times, mujoco_final[n] = mb.time(n, threads, repeats)
        return times
    out['mujoco'] = mujoco_sweep(timer, k, a.sweep_envs, a.threads, a.repeats, a.envs)
    if a.batch:   # the same work through mujoco.batch, its own thread sweep
        from mujoco_batch import MujocoBatchApi
        api = MujocoBatchApi(mb)
        print('  mujoco.batch:', flush=True)
        out['mujoco_batch'] = mujoco_sweep(lambda n, t, r: api.time(n, t, r)[0], k, a.sweep_envs, a.threads, a.repeats, a.envs)
    nq, best = mb.models[0].nq, out['mujoco']['best_threads']
    spread = lambda dq: dict(p50=float(np.percentile(dq, 50)), p99=float(np.percentile(dq, 99)), max=float(dq.max()))  # noqa: E731
    for n in a.envs:   # the timed runs themselves: every env's qpos after the control step, ours against MuJoCo's,
        reference = mujoco_final[n][:, 1:1 + nq]   # and MuJoCo against itself from qpos shifted by QPOS_NOISE
        shifted = mb.time(n, best, 0, qpos_noise=QPOS_NOISE)[1][:, 1:1 + nq]
        ours, own = np.abs(ours_final[n] - reference).max(axis=1), np.abs(shifted - reference).max(axis=1)
        out['ours'][n]['timed_run_qpos_absdiff'] = spread(ours)
        out['ours'][n]['mujoco_own_qpos_absdiff'] = dict(qpos_noise=QPOS_NOISE, **spread(own), envs_above_1e_3=int((own > 1e-3).sum()))
        out['ours'][n]['timed_run_envs_above_1e_3'] = int((ours > 1e-3).sum())
        print(f'  timed run at {n} envs, qpos against MuJoCo: {json.dumps(spread(ours))}, above 1e-3: {int((ours > 1e-3).sum())}; '
              f'MuJoCo against itself (qpos + {QPOS_NOISE:g}): {json.dumps(spread(own))}, above 1e-3: {int((own > 1e-3).sum())}', flush=True)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--scenes', nargs='+', default=list(SCENES), choices=list(SCENES))
    ap.add_argument('--envs', type=int, nargs='+', default=[1024, 4096, 16384])
    ap.add_argument('--threads', type=int, nargs='+', default=[1, 2, 4, 6, 8, 10, 12, 14])
    ap.add_argument('--sweep-envs', type=int, default=4096, help='envs for the MuJoCo thread sweep (1 thread: at most 1024)')
    ap.add_argument('--repeats', type=int, default=5)
    ap.add_argument('--mujoco-tolerance', type=float, default=0.0, help='sensitivity: override MuJoCo solver tolerance')
    ap.add_argument('--check-states', type=int, default=256)
    ap.add_argument('--no-batch', dest='batch', action='store_false', help='skip the mujoco.batch comparison')
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    report = dict(machine=machine(), start=snapshot(), args={k: str(v) for k, v in vars(a).items()}, scenes=[])
    print(json.dumps(report['machine']), json.dumps(report['start']), flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    for name in a.scenes:
        print(f'== {name}', flush=True)
        report['scenes'].append(contact_scene(name, a))
        a.out.write_text(json.dumps(report, indent=1, default=float))
    report['end'] = snapshot()
    a.out.write_text(json.dumps(report, indent=1, default=float))


if __name__ == '__main__':
    main()
