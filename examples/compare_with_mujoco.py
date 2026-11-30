"""Step recorded Go2 states one control step (5 physics steps) in Brazen and in MuJoCo C, and
compare every env's final qpos and the contacts both found.

    python examples/compare_with_mujoco.py --envs 256
"""
import argparse
from pathlib import Path

import mujoco
import numpy as np

from brazen.gpu_sim import RigidSim

SCENE = Path(__file__).resolve().parents[1] / "scenes" / "go2"

ap = argparse.ArgumentParser()
ap.add_argument("--envs", type=int, default=256)
ap.add_argument("--states", default="bench_trot.npz", choices=["bench_trot.npz", "bench_stand.npz"])
a = ap.parse_args()

m = mujoco.MjModel.from_xml_path(str(SCENE / "model.xml"))
z = np.load(SCENE / a.states)
idx = np.arange(a.envs) % len(z["qpos"])
substeps = round(0.02 / m.opt.timestep)

sim = RigidSim(m, n_env=a.envs, focus_body=m.body("base").id, max_con=48, max_rows=192)
sim.set_state(z["qpos"][idx], z["qvel"][idx], z["ctrl"][idx], warm=z["qacc_warmstart"][idx])
sim.step(substeps)
ncon_ours = sim.stats[:, 2].copy()   # contacts in the last physics step, per env

d = mujoco.MjData(m)
final, ncon_mj = np.zeros((a.envs, m.nq)), np.zeros(a.envs)
for e, i in enumerate(idx):
    mujoco.mj_resetData(m, d)
    d.qpos[:], d.qvel[:], d.ctrl[:] = z["qpos"][i], z["qvel"][i], z["ctrl"][i]
    d.qacc_warmstart[:] = z["qacc_warmstart"][i]
    mujoco.mj_step(m, d, nstep=substeps)
    final[e], ncon_mj[e] = d.qpos, d.ncon

diff = np.abs(sim.qpos - final).max(axis=1)
print(f"{a.envs} envs, {substeps} physics steps each")
print(f"qpos |Brazen - MuJoCo|: p50 {np.percentile(diff, 50):.2e}, p99 {np.percentile(diff, 99):.2e}, max {diff.max():.2e}")
print(f"contacts per env in the last step: MuJoCo {ncon_mj.mean():.3f}, Brazen {ncon_ours.mean():.3f}")
