"""Batched contact-free stepping preserves state and joint constraints."""
import mujoco as mj
import numpy as np

from brazen.gpu_sim import RigidSim


def test_tiny_run_matches_individual_steps_with_runtime_constraints():
    model = mj.MjModel.from_xml_string("""
        <mujoco>
          <option timestep="0.002" integrator="Euler"><flag contact="disable"/></option>
          <worldbody>
            <geom type="plane" size="1 1 0.1"/>
            <body name="cart" pos="0 0 0.05">
              <joint name="slide" type="slide" axis="1 0 0" range="-0.2 0.2"/>
              <geom type="box" size="0.1 0.1 0.1" mass="1"/>
              <body>
                <joint type="hinge" axis="0 1 0"/>
                <geom type="capsule" fromto="0 0 0 0 0 0.3" size="0.03" mass="0.2"/>
              </body>
            </body>
          </worldbody>
          <actuator><motor joint="slide"/></actuator>
        </mujoco>
    """)
    q = np.array([[0.21, 0.1], [0.0, -0.3], [-0.3, 0.25], [0.1, 0.4]])
    qd = np.array([[0.05, 0.1], [0.0, -1.0], [-0.1, 0.2], [0.0, 0.1]])
    ctrl = np.array([[0.2], [0.0], [-0.3], [0.7]])
    fric = np.zeros_like(q)
    fric[1, 1] = 0.1  # runtime rows are possible even when there are no contacts
    sim = RigidSim(model, len(q), model.body('cart').id)
    assert sim._tiny is not None
    sim.set_state(q, qd, ctrl, frictionloss=fric)
    sim.run(257)  # exercise both a full dispatch and the remainder
    batched = sim.state.copy()
    assert not sim.views()['ncontacts'].any()
    assert not sim.status.any()

    sim.set_state(q, qd, ctrl, frictionloss=fric)
    sim.step(257)
    np.testing.assert_array_equal(sim.state, batched)

    for i in range(len(q)):
        model.dof_frictionloss[:] = fric[i]
        data = mj.MjData(model)
        data.qpos[:], data.qvel[:], data.ctrl[:] = q[i], qd[i], ctrl[i]
        mj.mj_step(model, data, nstep=257)
        np.testing.assert_allclose(sim.qpos[i], data.qpos, atol=1e-4, rtol=0)
        np.testing.assert_allclose(sim.qvel[i], data.qvel, atol=1e-4, rtol=0)
