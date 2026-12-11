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


def test_mixed_batch_matches_unbatched_state_and_scratch():
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    rng = np.random.default_rng(42)
    n = 67  # partial final SIMD group
    for name in ('cartpole', 'pendulum'):
        m = mj.MjModel.from_xml_path(str(root / 'bench/h2h/models' / f'{name}.xml'))
        m.opt.enableflags = 0
        sim = RigidSim(m, n, 1)
        assert sim._tiny is not None
        q = rng.normal(0, .1, (n, m.nq))
        v = rng.normal(0, .5, (n, m.nv))
        ctrl = rng.uniform(-1, 1, (n, m.nu))
        fric = np.zeros_like(v)
        fric[::8, 0] = .05
        xfrc = rng.normal(0, .001, (n, len(sim.tm.links.parent), 6))
        sim.set_state(q, v, ctrl, frictionloss=fric, xfrc=xfrc)
        start = sim.state.copy()
        sim.run(257)
        assert not sim.status.any()
        batched = sim.state.copy()
        views = {k: a.copy() for k, a in sim.views().items()}
        sim.state[:] = start
        sim.step(257)
        np.testing.assert_array_equal(sim.state, batched)
        for key in ('R', 'P', 'axis', 'S', 'V', 'ACC', 'origin', 'qacc', 'ncontacts', 'ncon_rows'):
            np.testing.assert_array_equal(sim.views()[key], views[key])


def test_serial_mass_failure_stays_local_until_reset():
    m = mj.MjModel.from_xml_string("""
        <mujoco><worldbody><body>
          <joint type="slide"/><geom type="sphere" size=".1" mass="1"/>
        </body></worldbody></mujoco>
    """)
    sim = RigidSim(m, 2, 1, link_dr=True)
    sim.set_state([[0], [0]], [[0], [0]], [], link_mass=[[0], [1]])
    sim.run(300)
    np.testing.assert_array_equal(sim.status, [4, 0])
    assert sim.qpos[0, 0] == 0 and sim.qpos[1, 0] < 0
    sim.set_state([[0]], [[0]], [], envs=[0])
    sim.run(3)
    assert not sim.status.any() and sim.qpos[0, 0] < 0
