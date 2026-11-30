"""A closed control loop: every 20 ms a policy (here: joint targets around a standing pose plus
noise) writes ctrl for all envs, then Brazen runs the 5 physics steps of the control period in
one command buffer. Prints env-steps per second of wall time.

    python examples/policy_loop.py --envs 4096 --seconds 2
"""
import argparse
import time
from pathlib import Path

import mujoco
import numpy as np

from brazen.gpu_sim import RigidSim

SCENE = Path(__file__).resolve().parents[1] / "scenes" / "go2"

ap = argparse.ArgumentParser()
ap.add_argument("--envs", type=int, default=4096)
ap.add_argument("--seconds", type=float, default=2.0, help="simulated seconds")
a = ap.parse_args()

m = mujoco.MjModel.from_xml_path(str(SCENE / "model.xml"))
z = np.load(SCENE / "bench_stand.npz")
idx = np.arange(a.envs) % len(z["qpos"])
substeps = round(0.02 / m.opt.timestep)
rng = np.random.default_rng(0)

sim = RigidSim(m, n_env=a.envs, focus_body=m.body("base").id, max_con=48, max_rows=192)
sim.set_state(z["qpos"][idx], z["qvel"][idx], z["ctrl"][idx], warm=z["qacc_warmstart"][idx])
stand = z["ctrl"][idx].astype(np.float32)

control_steps = round(a.seconds / 0.02)
t0 = time.perf_counter()
for _ in range(control_steps):
    sim.set_ctrl(stand + 0.05 * rng.standard_normal(stand.shape, dtype=np.float32))   # the "policy"
    sim.run(substeps)                                                                  # failed envs keep a status
wall = time.perf_counter() - t0

failed = int(np.count_nonzero(sim.status))
print(f"{a.envs} envs, {control_steps} control steps of {substeps} physics steps: {wall:.2f} s wall")
print(f"{a.envs * control_steps * substeps / wall:,.0f} env-steps/s including the Python policy; failed envs: {failed}")
print(f"base height after {a.seconds:g} s: mean {sim.qpos[:, 2].mean():.3f} m")
