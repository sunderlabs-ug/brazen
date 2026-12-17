#!/usr/bin/env python
"""Markdown tables from a bench_vs_mujoco.py result: throughput and speedup per scene, and
the agreement / work check. Usage: table.py RESULT.json"""
import json
import sys

QUIET_LOAD = 6  # Default starting load limit in run_when_quiet.sh.


def k(x):
    return f'{x / 1e6:.2f} M' if x >= 1e6 else f'{x / 1e3:.0f} k'


def matched_cpu(scene, n):
    """Select the fastest measured MuJoCo API at this exact batch size."""
    rows = ((name, row) for key, name in (('mujoco', 'rollout'), ('mujoco_batch', 'batch')) if key in scene
            for row in scene[key]['matched'] if row['envs'] == n)
    return max(rows, key=lambda pair: pair[1]['env_steps_per_s'])


def main(path):
    with open(path) as f:
        r = json.load(f)
    if r['start']['load'][0] >= QUIET_LOAD:
        print('**Provisional timings.** The run started under high load.\n')
    print('| Scene | Physics steps per env | MuJoCo C, 1 thread | MuJoCo C at largest batch (envs, threads, API) '
          '| Brazen 1 024 | Brazen 4 096 | Brazen 16 384 | Speedup at 4 096 / 16 384 (matched batch) | Extra |')
    print('|---|---|---|---|---|---|---|---|---|')
    for s in r['scenes']:
        ours = s['ours']
        api, row = matched_cpu(s, max(map(int, ours)))
        label = f"{row['envs']:,} envs, {row['threads']} threads, {api}"
        singles = [s[key]['single_thread'] for key in ('mujoco', 'mujoco_batch') if key in s]
        one = max((trial['env_steps_per_s'] for trial in singles if trial is not None), default=None)
        matched = {n: matched_cpu(s, int(n))[1]['env_steps_per_s'] for n in ours}
        sizes = ('1024', '4096', '16384')
        cells = [k(ours[n]['env_steps_per_s']) if n in ours else '-' for n in sizes]
        speed = ' / '.join(f"{ours[n]['env_steps_per_s'] / matched[n]:.1f}x" if n in ours else '-' for n in sizes[1:])
        extra = ', '.join(f"{n}: {k(v['env_steps_per_s'])} ({v['env_steps_per_s'] / matched[n]:.1f}x)"
                          for n, v in ours.items() if n not in sizes)
        print(f"| {s['scene']} | {s['physics_steps_per_env']} | {k(one) if one is not None else '-'} | {k(row['env_steps_per_s'])} ({label}) | {' | '.join(cells)} "
              f"| {speed} | {extra} |")
    print('\n| Scene | dv rel. err p50 / p99 | qvel abs diff after 1 step p50 / p99 (scale p50) | qpos abs diff after the control step '
          'p50 / p99 | contacts MuJoCo / ours | rows | Newton iters mean (max) | failed envs | unconverged / solves | contact mismatches / steps |')
    print('|---|---|---|---|---|---|---|---|---|---|')
    for s in r['scenes']:
        a = s['agreement']
        mismatch = (f"{a['contact_count_disagreements']} / {a['contact_count_comparisons']}"
                    if 'contact_count_disagreements' in a else '-')
        w, o = a['work']['mujoco'], a['work']['ours']
        print(f"| {s['scene']} | {a['dv_rel_err_p50']:.1e} / {a['dv_rel_err_p99']:.1e} | {a['qvel_after_step_absdiff_p50']:.1e} / "
              f"{a['qvel_after_step_absdiff_p99']:.1e} ({a['qvel_scale_p50']:.2g}) | {a['qpos_after_control_step_absdiff_p50']:.1e} / "
              f"{a['qpos_after_control_step_absdiff_p99']:.1e} | {w['contacts']:.1f} / {o['contacts']:.1f} | {w['rows']:.1f} / {o['rows']:.1f} "
              f"| {w['newton_iters']:.2f} ({w['newton_iters_max']}) / {o['newton_iters']:.2f} ({o['newton_iters_max']}) | {o['failed_envs']} | "
              f"{o['unconverged_solves']} / {o.get('solves', a['states'] * s['physics_steps_per_env'])} | {mismatch} |")
    print('\n| Scene | Timed envs | Failed envs | Unconverged / solves |')
    print('|---|---|---|---|')
    for s in r['scenes']:
        for n, v in s['ours'].items():
            print(f"| {s['scene']} | {n} | {v['failed_envs']} | {v['unconverged_solves']} / {v['solves']} |")
    print('\nThread sweep (env-steps/s):')
    for s in r['scenes']:
        for side in ('mujoco', 'mujoco_batch'):
            if side in s:
                print(f"- {s['scene']} ({side}): " + ', '.join(f"{row['threads']}: {k(row['env_steps_per_s'])}" for row in s[side]['sweep']))
    loads = [x for s in r['scenes'] for side in ('mujoco', 'mujoco_batch') if side in s for row in s[side]['sweep'] + s[side]['matched']
             for x in row['load']]
    loads += [x for s in r['scenes'] for v in s['ours'].values() for x in v['load']]
    print(f"\nLoad average (1 min) during measurements: {min(loads):.1f}-{max(loads):.1f}")


if __name__ == '__main__':
    main(sys.argv[1])
