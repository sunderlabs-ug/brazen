"""Head-to-head of Apple-GPU MuJoCo engines against MuJoCo C on one Mac. Every engine x workload x
env count runs in its own process (worker.py) under the engine's own venv; one JSON collects it all.

    bench/h2h/setup_engines.sh output/h2h/engines
    python bench/h2h/run_all.py --venvs output/h2h/engines --out output/h2h/results.json
    python bench/h2h/report.py output/h2h/results.json

DIR holds mmm/.venv (mujoco-mac-metal from PyPI) and luc/.venv (mujoco_warp_lucidrains_fork[mlx]
from PyPI); Brazen and MuJoCo C run in this interpreter (Brazen's venv). --headline also runs
both projects' own documented benchmarks (needs DIR/src/mmm, a clone of mujoco-mac-metal, for its
pendulum_scaling.py). Results taken with the 1-minute load average above --max-load are marked
provisional; rerun on a quiet machine (AC power, no other compute jobs)."""
import argparse
import json
import os
import platform
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import workloads as W  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--venvs', type=Path, required=True)
ap.add_argument('--out', type=Path, default=ROOT / 'output/h2h/results.json')
ap.add_argument('--engines', nargs='*', default=['brazen', 'mujoco_c:batch', 'mujoco_c:rollout', 'mmm', 'luc', 'luc:fused'])
ap.add_argument('--workloads', nargs='*', default=list(W.WORKLOADS))
ap.add_argument('--sizes', nargs='*', type=int, help='override every workload\'s sizes')
ap.add_argument('--repeats', type=int, default=5)
ap.add_argument('--max-load', type=float, default=6.0)
ap.add_argument('--min-free-pct', type=int, default=40, help='skip a run when memory_pressure reports less free')
ap.add_argument('--timeout', type=int, default=1200)
ap.add_argument('--headline', action='store_true')
ap.add_argument('--cooldown', type=int, default=180,
                help='before each run wait up to this many s for the 1-min load to fall below --max-load '
                     '(MuJoCo C on 14 threads raises it by itself, and it decays slowly)')
a = ap.parse_args()

PY = dict(brazen=sys.executable, mujoco_c=sys.executable, mmm=str(a.venvs / 'mmm/.venv/bin/python'),
          luc=str(a.venvs / 'luc/.venv/bin/python'))
ENV = dict(os.environ, PYTORCH_ENABLE_MPS_FALLBACK='0')
raw = a.out.parent / 'raw'
ref = a.out.parent / 'ref'


def sh(cmd):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout.strip()


def free_pct():
    m = re.search(r'free percentage: (\d+)%', sh('memory_pressure'))
    return int(m.group(1)) if m else -1


def machine():
    return dict(cpu=sh('sysctl -n machdep.cpu.brand_string'), cores=sh('sysctl -n hw.ncpu'),
                mem_gb=int(sh('sysctl -n hw.memsize')) / 2**30, os=platform.platform(),
                power=sh("pmset -g batt | head -1"), date=time.strftime('%Y-%m-%d %H:%M:%S'))


def cool():
    t0 = time.time()
    while os.getloadavg()[0] > a.max_load and time.time() - t0 < a.cooldown:
        time.sleep(5)
    return os.getloadavg()[0]


def worker(engine, wl, n, trace):
    eng, _, opt = engine.partition(':')
    out = raw / f'{engine.replace(":", "_")}-{wl}-{n}.json'
    cmd = [PY[eng], '-I', str(HERE / 'worker.py'), '--engine', eng, '--workload', wl, '--n', str(n),
           '--repeats', str(a.repeats), '--ref', str(ref / f'ref_{wl}.npz'), '--out', str(out)]
    cmd += ['--mj-path', opt] if eng == 'mujoco_c' else []
    cmd += ['--fused'] if opt == 'fused' else []
    cmd += ['--trace'] if trace else []
    try:
        p = subprocess.run(cmd, env=ENV, capture_output=True, text=True, timeout=a.timeout)
    except subprocess.TimeoutExpired:
        print(f'{engine} {wl} {n} timed out after {a.timeout} s', flush=True)
        return dict(engine=engine, workload=wl, n=n, status='timeout', error=f'over {a.timeout} s')
    if out.exists() and out.stat().st_mtime > time.time() - a.timeout - 5:
        rec = json.loads(out.read_text())
    else:
        rec = dict(engine=engine, workload=wl, n=n, status='crashed', error=(p.stderr or p.stdout)[-1500:])
    print((p.stdout.strip().splitlines() or [f'{engine} {wl} {n} {rec["status"]}'])[-1], flush=True)
    return rec


def headline():
    res = {}
    mmm = a.venvs / 'src/mmm/metal/benchmarks/pendulum_scaling.py'
    for n in (16384, 131072, 524288):
        o = raw / f'headline-mmm-metal-{n}.json'
        subprocess.run([PY['mmm'], '-I', str(mmm), '--backend', 'metal', '--batch', str(n), '--output', str(o)],
                       env=ENV, capture_output=True, timeout=a.timeout)
        if o.exists():
            r = json.loads(o.read_text())
            res[f'mmm_pendulum_metal_{n}'] = dict(world_steps_per_s=r['world_steps_per_second'],
                                                  wall_s=r['wall_seconds'], max_qpos_error=r['max_qpos_error'])
    p = subprocess.run([PY['luc'], '-I', '-m', 'mujoco_warp.mps.bench', '--worlds', '64,256,1024,4096,16384',
                        '--steps', '50', '--cpu-worlds', ''], env=ENV, capture_output=True, text=True, timeout=a.timeout)
    res['luc_humanoid_bench'] = [ln for ln in p.stdout.splitlines() if ln.startswith('MLX')]
    res['loadavg_after'] = os.getloadavg()
    return res


raw.mkdir(parents=True, exist_ok=True)
subprocess.run([sys.executable, '-I', str(HERE / 'ref.py'), '--out-dir', str(ref), '--workloads', *a.workloads], check=True)
results = dict(machine=machine(), max_load=a.max_load, records=[])
if a.headline:
    results['headline'] = headline()
for wl in a.workloads:
    for engine in a.engines:
        for n in a.sizes or W.WORKLOADS[wl]['sizes']:
            pct = free_pct()
            if 0 <= pct < a.min_free_pct:
                results['records'].append(dict(engine=engine, workload=wl, n=n, status='skipped',
                                               error=f'memory_pressure free {pct}% < {a.min_free_pct}%'))
                continue
            load0 = cool()
            rec = worker(engine, wl, n, trace=n == min(W.WORKLOADS[wl]['sizes']))
            rec.update(engine_arg=engine, free_pct_before=pct, load1_before_run=load0)
            # MuJoCo C's own 14 threads raise the load during its run; judge it by the load before
            rec['provisional'] = load0 > a.max_load or (not engine.startswith('mujoco_c')
                                                        and rec.get('max_load1', 0) > a.max_load)
            results['records'].append(rec)
            a.out.write_text(json.dumps(results, indent=1))
            if rec['status'] in ('unsupported', 'crashed'):
                break   # same answer at every size
print(f'wrote {a.out}')
