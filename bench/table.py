#!/usr/bin/env python
"""Markdown tables from a bench_vs_mujoco.py result: throughput and speedup per scene, and
the agreement / work check. Usage: table.py RESULT.json"""
import json
import sys


def k(x):
    return f'{x / 1e6:.2f} M' if x >= 1e6 else f'{x / 1e3:.0f} k'


def main(path):
    r = json.load(open(path))
    print('| Scene | Physics steps per env | MuJoCo C, 1 thread | MuJoCo C, best of rollout/batch (threads) | Brazen 1 024 | Brazen 4 096 | Brazen 16 384 '
          '| Speedup at 4 096 / 16 384 (matched batch) | Extra |')
    print('|---|---|---|---|---|---|---|---|---|')
    for s in r['scenes']:
        mj, ours = s['mujoco'], s['ours']
        matched = {str(row['envs']): row['env_steps_per_s'] for row in mj['matched']}
        if 'mujoco_batch' in s:   # the faster MuJoCo path per batch size
            for row in s['mujoco_batch']['matched']:
                matched[str(row['envs'])] = max(matched.get(str(row['envs']), 0.0), row['env_steps_per_s'])
            mj = dict(mj, single_thread=max(mj['single_thread'], s['mujoco_batch']['single_thread'], key=lambda r: r['env_steps_per_s']))
        best = max(matched.values())
        label = f"{mj['best_threads']} rollout"
        if 'mujoco_batch' in s and max(r['env_steps_per_s'] for r in s['mujoco_batch']['matched']) >= best:
            label = f"{s['mujoco_batch']['best_threads']} batch"
        one = mj['single_thread']['env_steps_per_s']
        cells = [k(ours[n]['env_steps_per_s']) if n in ours else '-' for n in ('1024', '4096', '16384')]
        speed = ' / '.join(f"{ours[n]['env_steps_per_s'] / matched[n]:.1f}x" for n in ('4096', '16384') if n in ours and n in matched)
        extra = ', '.join(f"{n}: {k(v['env_steps_per_s'])} ({v['env_steps_per_s'] / best:.1f}x)" for n, v in ours.items()
                          if n not in ('1024', '4096', '16384'))
        print(f"| {s['scene']} | {s['physics_steps_per_env']} | {k(one)} | {k(best)} ({label}) | {' | '.join(cells)} "
              f"| {speed} | {extra} |")
    print('\n| Scene | dv rel. err p50 / p99 | qvel abs diff after 1 step p50 / p99 (scale p50) | qpos abs diff after the control step '
          'p50 / p99 | contacts MuJoCo / ours | rows | Newton iters mean (max) | failed envs |')
    print('|---|---|---|---|---|---|---|---|')
    for s in r['scenes']:
        a = s['agreement']
        w, o = a['work']['mujoco'], a['work']['ours']
        print(f"| {s['scene']} | {a['dv_rel_err_p50']:.1e} / {a['dv_rel_err_p99']:.1e} | {a['qvel_after_step_absdiff_p50']:.1e} / "
              f"{a['qvel_after_step_absdiff_p99']:.1e} ({a['qvel_scale_p50']:.2g}) | {a['qpos_after_control_step_absdiff_p50']:.1e} / "
              f"{a['qpos_after_control_step_absdiff_p99']:.1e} | {w['contacts']:.1f} / {o['contacts']:.1f} | {w['rows']:.1f} / {o['rows']:.1f} "
              f"| {w['newton_iters']:.2f} ({w['newton_iters_max']}) / {o['newton_iters']:.2f} ({o['newton_iters_max']}) | {o['failed_envs']} |")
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
