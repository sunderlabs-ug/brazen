#!/usr/bin/env python
"""README figures from benchmark results, each in a light and a dark variant (PNG, 2x).
Usage: figures.py BENCH.json PROFILE.json OUTDIR   (needs matplotlib)
- throughput: Brazen at 16,384 envs against MuJoCo 4.0.1 on 14 threads (faster of
  mujoco.rollout and mujoco.batch), per scene, speedup labelled.
- scaling: env-steps/s against batch size, Brazen and MuJoCo, one panel per scene.
- stages: GPU time of one physics step by stage, per scene."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

SCENES = {'nist_round_8_board': 'NIST peg insertion', 'pickplace_panda': 'Pick and place',
          'go2_stand': 'Go2 standing', 'go2_trot': 'Go2 trotting'}
THEMES = {
    'light': dict(bg='#ffffff', ink='#191919', muted='#666666', rule='#e3e3e3', brazen='#0e7c90', mujoco='#a3a3a3',
                  stages=['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac']),
    'dark': dict(bg='#0d1117', ink='#efefef', muted='#9c9c9c', rule='#30363d', brazen='#67d4e8', mujoco='#7a7a7a',
                 stages=['#338ced', '#e76624', '#00a888', '#d28e05', '#e24d8b']),
}
STAGES = [('Kinematics', ('rs_kin_kernel',)),
          ('Collision', ('rc_clear', 'rc_broad', 'rc_scan', 'rc_scatter', 'rc_prim', 'rc_gjk', 'rc_narrow')),
          ('Constraint setup', ('rs_prepare_kernel',)), ('Newton solve', ('rs_newton_kernel',)),
          ('Integrate', ('rs_finish_kernel',))]
N = '16384'


def rate(x):
    return f'{x / 1e6:.2f} M' if x >= 1e6 else f'{x / 1e3:.0f} k'


def mujoco_best(s, n):
    paths = [s['mujoco']] + ([s['mujoco_batch']] if 'mujoco_batch' in s else [])
    return max(r['env_steps_per_s'] for p in paths for r in p['matched'] if str(r['envs']) == str(n))


def style(t):
    plt.rcParams.update({'font.family': ['Helvetica Neue', 'Helvetica', 'Arial', 'DejaVu Sans'], 'font.size': 11,
                         'text.color': t['ink'], 'axes.labelcolor': t['muted'], 'xtick.color': t['muted'],
                         'ytick.color': t['ink'], 'axes.edgecolor': t['rule'], 'figure.facecolor': t['bg'],
                         'axes.facecolor': t['bg'], 'savefig.facecolor': t['bg']})


def frame(ax, t, grid='x'):
    for side in ('top', 'right', 'left'):
        ax.spines[side].set_visible(False)
    ax.spines['bottom'].set_color(t['rule'])
    ax.grid(axis=grid, color=t['rule'], linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def title(fig, text, sub, t):
    fig.text(0.02, 0.97, text, fontsize=15, fontweight='bold', color=t['ink'], va='top')
    fig.text(0.02, 0.97 - 0.26 / fig.get_figheight(), sub, fontsize=10.5, color=t['muted'], va='top')


def throughput(scenes, t, out):
    fig, ax = plt.subplots(figsize=(9, 4.6))
    names = [s['scene'] for s in scenes][::-1]
    by = {s['scene']: s for s in scenes}
    h = 0.36
    for i, name in enumerate(names):
        s = by[name]
        ours, mj = s['ours'][N]['env_steps_per_s'], mujoco_best(s, N)
        ax.barh(i + h / 2 + 0.02, ours, h, color=t['brazen'])
        ax.barh(i - h / 2 - 0.02, mj, h, color=t['mujoco'])
        ax.text(ours, i + h / 2 + 0.02, f'  {rate(ours)}   {ours / mj:.1f}×', va='center', fontsize=10.5, color=t['ink'],
                fontweight='bold')
        ax.text(mj, i - h / 2 - 0.02, f'  {rate(mj)}', va='center', fontsize=10.5, color=t['muted'])
    ax.set_yticks(range(len(names)), [SCENES[n] for n in names])
    ax.set_xlim(0, 2.45e6)
    ax.xaxis.set_major_formatter(lambda x, _: f'{x / 1e6:g} M' if x else '0')
    ax.set_xlabel('environment steps per second')
    frame(ax, t)
    handles = [plt.Rectangle((0, 0), 1, 1, color=t['brazen']), plt.Rectangle((0, 0), 1, 1, color=t['mujoco'])]
    ax.legend(handles, ['Brazen, 16,384 envs, GPU', 'MuJoCo 4.0.1, 14 CPU threads'], loc='lower right', frameon=False,
              labelcolor=t['ink'])
    title(fig, 'Brazen against MuJoCo 4.0.1 on one M4 Max',
          'Same scenes, same recorded states, same contacts. MuJoCo: faster of mujoco.rollout and mujoco.batch.', t)
    fig.subplots_adjust(left=0.2, right=0.97, top=0.82, bottom=0.13)
    fig.savefig(out, dpi=200)
    plt.close(fig)


def scaling(scenes, t, out):
    fig, axes = plt.subplots(1, 4, figsize=(11, 3.6), sharey=False)
    for ax, s in zip(axes, scenes):
        ns = sorted(int(n) for n in s['ours'])
        ours = [s['ours'][str(n)]['env_steps_per_s'] for n in ns]
        mj = [mujoco_best(s, n) for n in ns]
        ax.plot(ns, ours, color=t['brazen'], linewidth=2, marker='o', markersize=5)
        ax.plot(ns, mj, color=t['mujoco'], linewidth=2, marker='o', markersize=5)
        ax.annotate(rate(ours[-1]), (ns[-1], ours[-1]), textcoords='offset points', xytext=(0, 8), ha='right',
                    fontsize=9.5, color=t['ink'], fontweight='bold')
        ax.annotate(rate(mj[-1]), (ns[-1], mj[-1]), textcoords='offset points', xytext=(0, -14), ha='right',
                    fontsize=9.5, color=t['muted'])
        ax.set_xscale('log', base=2)
        ax.set_xticks(ns, [f'{n // 1024}k' for n in ns])
        ax.set_ylim(0, max(ours + mj) * 1.25)
        ax.yaxis.set_major_formatter(lambda y, _: f'{y / 1e6:g} M' if y else '0')
        ax.tick_params(axis='y', colors=t['muted'])
        ax.set_title(SCENES[s['scene']], fontsize=11, color=t['ink'], loc='left')
        ax.set_xlabel('environments')
        frame(ax, t, grid='y')
    axes[0].set_ylabel('env steps per second')
    fig.legend(axes[0].lines, ['Brazen (GPU)', 'MuJoCo 4.0.1 (14 threads)'], loc='upper right', bbox_to_anchor=(0.98, 0.98),
               frameon=False, fontsize=10, labelcolor=t['ink'], ncol=2)
    title(fig, 'Throughput against batch size', 'The GPU fills up with thousands of environments; MuJoCo is flat.', t)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.72, bottom=0.17, wspace=0.32)
    fig.savefig(out, dpi=200)
    plt.close(fig)


def stages(profile, t, out):
    fig, ax = plt.subplots(figsize=(9, 3.9))
    rows = [p for p in profile if p['scene'] in SCENES][::-1]
    for i, p in enumerate(rows):
        left = 0.0
        for (label, keys), color in zip(STAGES, t['stages']):
            w = sum(p['dispatch_ms'].get(k, 0.0) for k in keys)
            ax.barh(i, w, 0.6, left=left, color=color, edgecolor=t['bg'], linewidth=1.5)
            left += w
        ax.text(left, i, f'  {left:.1f} ms', va='center', fontsize=10, color=t['ink'])
    ax.set_yticks(range(len(rows)), [SCENES[p['scene']] for p in rows])
    ax.set_xlabel('GPU time per physics step, 16,384 environments (ms)')
    ax.set_xlim(0, max(sum(p['dispatch_ms'].values()) for p in rows) * 1.12)
    frame(ax, t)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in t['stages']]
    fig.legend(handles, [s[0] for s in STAGES], loc='upper left', bbox_to_anchor=(0.2, 0.86), ncol=5, frameon=False,
               fontsize=9.5, labelcolor=t['ink'], handlelength=1.2, columnspacing=1.2)
    title(fig, 'Where a physics step goes', 'Each stage timed in its own command buffer, so totals run above the time of a whole step. The solver dominates.', t)
    fig.subplots_adjust(left=0.2, right=0.97, top=0.72, bottom=0.15)
    fig.savefig(out, dpi=200)
    plt.close(fig)


def main(bench, profile, outdir):
    scenes = sorted(json.load(open(bench))['scenes'], key=lambda s: list(SCENES).index(s['scene']))
    prof = json.load(open(profile))
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    for mode, t in THEMES.items():
        style(t)
        throughput(scenes, t, outdir / f'throughput-{mode}.png')
        scaling(scenes, t, outdir / f'scaling-{mode}.png')
        stages(prof, t, outdir / f'stages-{mode}.png')


if __name__ == '__main__':
    main(*sys.argv[1:4])
