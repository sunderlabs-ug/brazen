#!/usr/bin/env python
"""Speedup of Brazen at 16,384 envs over each MuJoCo version and path, and over our own
October port, from two bench_vs_mujoco.py results.
Usage: versions.py NOW.json HISTORY.json
NOW: a run of this repo (MuJoCo 4.0.1, rollout and batch). HISTORY: results/history-20261016-mujoco310.json
(the October port on MuJoCo 3.10 contact semantics against MuJoCo 3.10 rollout). MuJoCo 3.10 builds about
three times as many contacts on the cylinder-heavy scenes, so the 3.10 rows compare different work;
the contact counts are printed next to them."""
import json
import sys

N = '16384'


def k(x):
    return f'{x / 1e6:.2f} M' if x >= 1e6 else f'{x / 1e3:.0f} k'


def best(paths):
    return max(row['env_steps_per_s'] for p in paths for row in p['matched'] if str(row['envs']) == N)


def main(now_path, old_path):
    now = {s['scene']: s for s in json.load(open(now_path))['scenes']}
    old = {s['scene']: s for s in json.load(open(old_path))['scenes']}
    print('| Scene | Brazen 0.1.0 | vs MuJoCo 4.0.1, 1 thread | vs MuJoCo 4.0.1, all cores (rollout) '
          '| vs MuJoCo 4.0.1, all cores (batch) | vs MuJoCo 3.10, all cores | vs our October port | contacts 4.0.1 / 3.10 |')
    print('|---|---|---|---|---|---|---|---|')
    for name, s in now.items():
        ours = s['ours'][N]['env_steps_per_s']
        one = max([s['mujoco']['single_thread']] + ([s['mujoco_batch']['single_thread']] if 'mujoco_batch' in s else []),
                  key=lambda r: r['env_steps_per_s'])['env_steps_per_s']
        roll = best([s['mujoco']])
        batch = f"{ours / best([s['mujoco_batch']]):.1f}x ({k(best([s['mujoco_batch']]))})" if 'mujoco_batch' in s else '-'
        o = old.get(name)
        v310 = f"{ours / best([o['mujoco']]):.1f}x ({k(best([o['mujoco']]))})" if o else '-'
        port = f"{ours / o['ours'][N]['env_steps_per_s']:.2f}x ({k(o['ours'][N]['env_steps_per_s'])})" if o else '-'
        con = f"{s['agreement']['work']['mujoco']['contacts']:.1f} / {o['work']['mujoco']['contacts']:.1f}" if o else '-'
        print(f'| {name} | {k(ours)} | {ours / one:.0f}x ({k(one)}) | {ours / roll:.1f}x ({k(roll)}) | {batch} | {v310} | {port} | {con} |')


if __name__ == '__main__':
    main(*sys.argv[1:3])
