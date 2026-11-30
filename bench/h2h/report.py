"""Markdown tables from run_all.py's results JSON: throughput (M env-steps/s; * = load above the
limit, provisional), agreement with MuJoCo C at the smallest size, and what each engine refused.

    python bench/h2h/report.py output/h2h/results.json"""
import json
import sys
from collections import defaultdict

r = json.load(open(sys.argv[1]))
recs = r['records']
print(f"Machine: {r['machine']}\n")
ok = [x for x in recs if x.get('status') == 'ok']
sizes = sorted({x['n'] for x in ok})
by = defaultdict(dict)
for x in ok:
    by[(x['workload'], x['engine'])][x['n']] = x

print('| Workload | Engine | ' + ' | '.join(f'{n:,}' for n in sizes) + ' |')
print('|---|---|' + '---:|' * len(sizes))
for (wl, eng), row in by.items():
    cells = []
    for n in sizes:
        x = row.get(n)
        cells.append('' if x is None else f"{x['env_steps_per_s'] / 1e6:.3f}{'*' if x['provisional'] else ''}")
    print(f'| {wl} | {eng} | ' + ' | '.join(cells) + ' |')

print('\n| Workload | Engine | Steps | Integrator / cone used | Precision | max abs qpos diff (64 envs) | contacts/step engine / MuJoCo | equal |')
print('|---|---|---:|---|---|---:|---|---:|')
for (wl, eng), row in by.items():
    x = row[min(row)]
    g, o = x.get('agree', {}), x.get('options_used', x['options'])
    con = f"{g['ncon_mean']:.3f} / {g['ncon_mean_mujoco']:.3f}" if 'ncon_mean' in g else ('n/a (' + g['ncon_error'][:40] + ')' if 'ncon_error' in g else ('reference' if eng.startswith('mujoco_c') else 'not exposed'))
    eq = f"{g['ncon_equal_frac']:.3f}" if 'ncon_equal_frac' in g else ''
    print(f"| {wl} | {eng} | {x['steps']} | {o['integrator'][6:]} / {o['cone'][7:]} | {x['meta']['precision']} | "
          f"{g.get('max_abs_qpos', float('nan')):.2e} | {con} | {eq} |")

print('\nRewrites made per engine (dynamics unchanged; see workloads.contact_off):')
for (wl, eng), row in by.items():
    rw = row[min(row)]['meta'].get('rewrites')
    if rw:
        print(f'- {eng} / {wl}: ' + '; '.join(rw))

print('\nNot run:')
for x in recs:
    if x.get('status') != 'ok':
        print(f"- {x['engine']} / {x['workload']} at {x['n']:,}: {x['status']}: {x.get('error', '')[:220]}")
loads = [x['max_load1'] for x in ok]
if loads:
    print(f"\n1-min load average during measurements: {min(loads):.1f} to {max(loads):.1f} "
          f"(limit {r['max_load']}; {sum(x['provisional'] for x in ok)} of {len(ok)} results provisional)")
if 'headline' in r:
    print('\nHeadline reproductions:', json.dumps(r['headline'], indent=1))
