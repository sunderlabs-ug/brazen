#!/usr/bin/env python
"""Render the README figures. Usage: figures.py BENCH.json PROFILE.json OUTDIR"""
import json
import sys
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from table import QUIET_LOAD, matched_cpu  # noqa: E402

SCENES = {'nist_round_8_board': 'NIST peg insertion', 'pickplace_panda': 'Pick and place',
          'go2_stand': 'Go2 standing', 'go2_trot': 'Go2 trotting'}
THEMES = {
    'light': dict(bg='#ffffff', ink='#152739', muted='#46586c', rule='#dce3e9', gpu='#00766c', cpu='#5067a1',
                  stages=['#647a90', '#4b6db6', '#dfa33c', '#00766c', '#a35487']),
    'dark': dict(bg='#0d1117', ink='#eef4f9', muted='#b0bfce', rule='#303946', gpu='#45d4be', cpu='#9eb5f6',
                 stages=['#8c9fb4', '#739dea', '#f0bb58', '#42ceb9', '#d781b8']),
}
STAGES = [('Kinematics', ('rs_kin_kernel',)),
          ('Collision', ('rc_clear', 'rc_broad', 'rc_scan', 'rc_scatter', 'rc_prim', 'rc_gjk', 'rc_narrow')),
          ('Dynamics + constraints', ('rs_prepare_kernel',)), ('Newton solve', ('rs_newton_kernel',)),
          ('Integration + noslip', ('rs_finish_kernel',))]
N = 16384


def rates(scene, n):
    gpu = scene['ours'][str(n)]['env_steps_per_s']
    _, cpu = matched_cpu(scene, n)
    return gpu / 1e6, cpu['env_steps_per_s'] / 1e6, cpu['threads']


def style(t):
    plt.rcParams.update({'font.family': ['DejaVu Sans'], 'font.size': 11, 'text.color': t['ink'],
                         'axes.labelcolor': t['muted'], 'xtick.color': t['muted'], 'ytick.color': t['ink'],
                         'axes.edgecolor': t['rule'], 'figure.facecolor': t['bg'], 'axes.facecolor': t['bg'],
                         'savefig.facecolor': t['bg']})


def frame(ax, t, grid='x'):
    ax.spines[:].set_visible(False)
    ax.grid(axis=grid, color=t['rule'], linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=8)


def title(fig, text, sub, t):
    fig.text(0.025, 0.96, text, fontsize=16, fontweight='bold', va='top')
    fig.text(0.025, 0.96 - 0.34 / fig.get_figheight(), sub, fontsize=11, color=t['muted'], va='top')


def throughput(scenes, t, subtitle):
    fig, ax = plt.subplots(figsize=(10, 4))
    title(fig, f'Throughput at {N:,} environments', subtitle, t)
    fig.subplots_adjust(left=0.23, right=0.61, top=0.67, bottom=0.05)
    columns = [(1.25, 'Brazen', t['gpu']), (1.59, 'MuJoCo C', t['cpu']), (1.99, 'CPU threads', t['ink'])]
    for x, label, color in columns:
        ax.text(x, 1.055, label, ha='right', color=color, transform=ax.transAxes, weight='bold')
    for i, scene in enumerate(scenes):
        gpu, cpu, threads = rates(scene, N)
        ax.barh(i - 0.16, gpu, 0.26, color=t['gpu'])
        ax.barh(i + 0.16, cpu, 0.26, color=t['cpu'])
        values = (f'{gpu:.2f} M', f'{cpu:.2f} M', str(threads))
        for (x, _, color), value in zip(columns, values):
            ax.text(x, i, value, ha='right', va='center', color=color, transform=ax.get_yaxis_transform(),
                    weight='bold' if color == t['gpu'] else 'normal', fontsize=12)
        if i:
            ax.plot([-0.54, 1.99], [i - 0.5] * 2, color=t['rule'], lw=0.7,
                    transform=ax.get_yaxis_transform(), clip_on=False)
    ax.set_yticks(range(len(scenes)), [SCENES[s['scene']] for s in scenes])
    ax.set_ylim(len(scenes) - 0.5, -0.5)
    ax.set_xticks([])
    frame(ax, t)
    return fig


def scaling(scenes, t, subtitle):
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.4), sharey=True)
    title(fig, 'Throughput by batch size', subtitle, t)
    for ax, s in zip(axes.flat, scenes, strict=True):
        ns = sorted(map(int, s['ours']))
        gpu, cpu, _ = zip(*(rates(s, n) for n in ns))
        ax.plot(ns, gpu, color=t['gpu'], lw=2.5, marker='o', label='Brazen')
        ax.plot(ns, cpu, color=t['cpu'], lw=2, marker='s', linestyle='--', label='MuJoCo C')
        ax.set_xscale('log', base=2)
        ax.set_xticks(ns, [f'{n:,}' for n in ns])
        ax.margins(x=0.11, y=0.1)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.tick_params(axis='y', colors=t['muted'])
        ax.set_title(SCENES[s['scene']], fontsize=12, color=t['ink'], loc='left', weight='bold', pad=9)
        frame(ax, t, grid='y')
    axes[0, 0].set_ylim(bottom=0)
    fig.legend(handles=axes[0, 0].lines, loc='upper right', bbox_to_anchor=(0.985, 0.975),
               frameon=False, ncol=2)
    fig.supxlabel('Environments per batch', fontsize=11, y=0.025, color=t['muted'])
    fig.subplots_adjust(left=0.075, right=0.97, top=0.76, bottom=0.13, wspace=0.14, hspace=0.62)
    return fig


def stages(profile, t, subtitle):
    fig, ax = plt.subplots(figsize=(10, 4.3))
    n, = {p['n_env'] for p in profile}
    title(fig, 'GPU time by stage', f'{n:,} environments   /   Each dispatch timed separately   /   {subtitle}', t)
    for i, row in enumerate(profile):
        times = row['dispatch_ms']
        groups = list(STAGES)
        if 'rs_integrate_kernel' in times:
            finish = ('rs_integrate_kernel',) + (('rs_noslip_kernel',) if 'rs_noslip_kernel' in times else ())
            groups[-1] = (STAGES[-1][0], finish)
            if 'rc_gjk' in times:
                groups[1] = ('Collision', STAGES[1][1] + ('rc_scan_epa', 'rc_scatter_epa'))
            else:
                groups[1] = ('Collision', STAGES[1][1][:-2])
        keys = {k for _, group in groups for k in group}
        if times.keys() != keys:
            raise ValueError(f"Check stage labels for {row['scene']}: {times.keys() ^ keys}")
        left = 0.0
        for (label, group), color in zip(groups, t['stages'], strict=True):
            width = sum(times[k] for k in group)
            ax.barh(i, width, 0.57, left=left, color=color, edgecolor=t['bg'], linewidth=1,
                    label=label if i == 0 else None)
            left += width
        ax.annotate(f'{left:.2f}', (left, i), xytext=(6, 0), textcoords='offset points', va='center')
    ax.set_yticks(range(len(profile)), [SCENES[s['scene']] for s in profile])
    ax.invert_yaxis()
    ax.margins(x=0.12)
    ax.set_xlabel('Milliseconds per physics step', labelpad=8)
    frame(ax, t)
    fig.legend(loc='upper left', bbox_to_anchor=(0.013, 0.78), ncol=5, frameon=False,
               fontsize=10.5, handlelength=1, handletextpad=0.45, columnspacing=1.3)
    fig.subplots_adjust(left=0.23, right=0.97, top=0.64, bottom=0.17)
    return fig


def main(bench, profile, outdir):
    data = json.loads(Path(bench).read_text())
    machine = data['machine']
    date = datetime.fromisoformat(data['start']['time']).strftime('%d %b %Y')
    load = '   /   Provisional (high load)' if data['start']['load'][0] >= QUIET_LOAD else ''
    sub = f"{machine['chip']}   /   {date}   /   Million environment steps per second{load}"
    scenes = {s['scene']: s for s in data['scenes']}
    prof = {p['scene']: p for p in json.loads(Path(profile).read_text())}
    rows = [scenes[name] for name in SCENES]
    profiles = [prof[name] for name in SCENES]
    profile_sub = machine['chip']
    if any(p['load'][0] >= QUIET_LOAD for p in profiles):
        profile_sub += '   /   Provisional (high load)'
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    for mode, t in THEMES.items():
        style(t)
        for plot, inputs, caption in ((throughput, rows, sub), (scaling, rows, sub), (stages, profiles, profile_sub)):
            fig = plot(inputs, t, caption)
            fig.savefig(outdir / f'{plot.__name__}-{mode}.png', dpi=200)
            plt.close(fig)


if __name__ == '__main__':
    main(*sys.argv[1:4])
