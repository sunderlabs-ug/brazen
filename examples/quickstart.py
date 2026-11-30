"""Drop 4,096 boxes on a plane in one batch, then check one of them against MuJoCo C.

    python examples/quickstart.py
"""
import mujoco
import numpy as np

from brazen.gpu_sim import RigidSim

XML = """
<mujoco><option timestep="0.002" integrator="implicitfast" cone="elliptic"/>
  <worldbody><geom type="plane" size="1 1 0.1"/>
    <body name="box" pos="0 0 0.3" euler="20 10 0"><freejoint/><geom type="box" size="0.05 0.05 0.05"/></body>
  </worldbody></mujoco>"""

m = mujoco.MjModel.from_xml_string(XML)
n, steps = 4096, 500
sim = RigidSim(m, n_env=n, focus_body=m.body("box").id)
sim.set_state(np.tile(m.qpos0, (n, 1)), np.zeros((n, m.nv)), np.zeros((n, m.nu)))
gpu_ms = sim.step(steps)   # raises if any env fails (e.g. contact overflow)

d = mujoco.MjData(m)
mujoco.mj_step(m, d, nstep=steps)
print(f"{n} envs x {steps} steps in {gpu_ms:.1f} ms of GPU time")
print("box position, Brazen env 0:", np.round(sim.qpos[0, :3], 6))
print("box position, MuJoCo C:    ", np.round(d.qpos[:3], 6))
print("max |difference| over all envs:", float(np.abs(sim.qpos - d.qpos).max()))
