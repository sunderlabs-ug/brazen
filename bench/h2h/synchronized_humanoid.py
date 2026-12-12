"""Measure Brazen on the synchronized MuJoCo Warp Humanoid workload.

The pinned Warp environment from setup_engines.sh generates controls on CPU.
Only Brazen runs in the timed interval. Each step includes submission and wait.
"""
import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import mujoco as mj
import numpy as np

WORLDS, STEPS = 8192, 1000
MODEL = Path(__file__).parent / 'models/humanoid.xml'


def squat():
    model = mj.MjModel.from_xml_path(str(MODEL))
    # The shared Apple benchmark caps solver iterations in the XML. The Warp
    # workload uses the same scene with MuJoCo's default iteration budgets.
    defaults = mj.MjOption()
    model.opt.iterations, model.opt.ls_iterations = defaults.iterations, defaults.ls_iterations
    data = mj.MjData(model)
    mj.mj_resetDataKeyframe(model, data, model.key('squat').id)
    return model, data


def generate_controls(path):
    import warp as wp
    from mujoco_warp._src.cli import _ctrl_noise

    model, data = squat()
    with wp.ScopedDevice('cpu'):
        dt = wp.array([model.opt.timestep], dtype=wp.float32)
        limited = wp.array(model.actuator_ctrllimited.astype(bool), dtype=wp.bool)
        bounds = wp.array(model.actuator_ctrlrange[None].astype('f'), dtype=wp.vec2)
        center = wp.array(data.ctrl.astype('f'), dtype=wp.float32)
        ctrl = wp.array(np.tile(data.ctrl.astype('f'), (WORLDS, 1)), dtype=wp.float32)
        controls = np.lib.format.open_memmap(path, mode='w+', dtype='f', shape=(STEPS, WORLDS, model.nu))
        for step in range(STEPS):
            wp.launch(_ctrl_noise, dim=(WORLDS, model.nu),
                      inputs=[dt, limited, bounds, ctrl, center, step, .01, .1], outputs=[ctrl])
            controls[step] = ctrl.numpy()
        controls.flush()


def power_source():
    return subprocess.check_output(['pmset', '-g', 'batt'], text=True).splitlines()[0]


def measure(controls):
    from brazen.gpu_sim import RigidSim

    model, data = squat()
    sim = RigidSim(model, WORLDS, model.body('torso').id, max_con=24, max_rows=64)
    initial = [np.tile(a, (WORLDS, 1)) for a in (data.qpos, data.qvel, data.ctrl)]
    trials = []
    power = [power_source()]
    for rep in range(-2, 7):
        sim.set_state(*initial)
        load = os.getloadavg()[0]
        wall_ns = 0
        gpu_ms = 0.
        for step, ctrl in enumerate(controls):
            sim.set_ctrl(ctrl)
            start = time.perf_counter_ns()
            ms = sim.run()
            wall_ns += time.perf_counter_ns() - start
            gpu_ms += ms
            if sim.status.any():
                raise RuntimeError(f'step {step} failed with status codes {np.unique(sim.status)}')
        if sim.unconverged.any() or not np.isfinite(sim.state).all():
            raise RuntimeError(f'invalid state or unconverged solve in rollout {rep}')
        digest = hashlib.sha256(sim.state.tobytes()).hexdigest()
        if rep == -2:
            reference = digest
        elif digest != reference:
            raise RuntimeError(f'final state changed in rollout {rep}')
        if rep >= 0:
            trials.append(dict(wall_s=wall_ns * 1e-9, gpu_s=gpu_ms * 1e-3, load1=max(load, os.getloadavg()[0])))
    power.append(power_source())
    provisional = any('AC Power' not in sample for sample in power) or any(t['load1'] > 6 for t in trials)
    rate = WORLDS * STEPS / statistics.median(t['wall_s'] for t in trials)
    return dict(worlds=WORLDS, steps=STEPS, warmups=2, mujoco=mj.__version__, state_sha256=reference,
                scratch_bytes_per_env=sim.sc_stride * 4, scratch_bytes=sim.scratch.nbytes,
                steps_per_s=rate, power=power, provisional=provisional, trials=trials)


if __name__ == '__main__':
    if sys.argv[1:2] == ['--controls']:
        generate_controls(sys.argv[2])
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument('--venvs', type=Path, required=True)
        parser.add_argument('--out', type=Path, required=True)
        args = parser.parse_args()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'controls.npy'
            python = args.venvs / 'luc/.venv/bin/python'
            subprocess.run([python, '-I', __file__, '--controls', path], check=True)
            result = measure(np.load(path, mmap_mode='r'))
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
        print(f"{result['steps_per_s']/1e6:.3f} M env-steps/s  provisional={result['provisional']}")
