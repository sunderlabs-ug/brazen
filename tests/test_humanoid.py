"""Cross-check the blocked solver and direct primitive collision dispatch."""
from pathlib import Path

import mujoco as mj
import numpy as np

from brazen.gpu_sim import RigidSim


def test_humanoid_contacts_and_rollout():
    path = Path(__file__).resolve().parents[1] / 'bench/h2h/models/humanoid.xml'
    m = mj.MjModel.from_xml_path(str(path))
    n = 33
    rng = np.random.default_rng(42)
    q = np.tile(m.qpos0, (n, 1))
    v = rng.normal(0, .1, (n, m.nv))
    ctrl = rng.uniform(-.05, .05, (n, m.nu))
    v[0] = ctrl[0] = 0
    q[1::2, 2] += .2  # both grounded and airborne
    sim = RigidSim(m, n, 1)
    sim.set_state(q, v, ctrl)
    sim.step()
    d = mj.MjData(m)
    for i in range(n):
        mj.mj_resetData(m, d)
        d.qpos[:], d.qvel[:], d.ctrl[:] = q[i], v[i], ctrl[i]
        mj.mj_step(m, d)
        assert sim.views()['ncontacts'][i] == d.ncon
        assert sim.stats[i, 1] == d.nefc
        np.testing.assert_allclose(sim.qpos[i], d.qpos, atol=1e-5, rtol=0)
        np.testing.assert_allclose(sim.qvel[i], d.qvel, atol=2e-4, rtol=0)

    sim.run(49)
    assert not sim.status.any()
    mj.mj_resetData(m, d)
    mj.mj_step(m, d, nstep=50)
    np.testing.assert_allclose(sim.qpos[0], d.qpos, atol=1e-5, rtol=0)


def test_humanoid_mixed_joint_rows_and_external_torque():
    path = Path(__file__).resolve().parents[1] / 'bench/h2h/models/humanoid.xml'
    m = mj.MjModel.from_xml_path(str(path))
    sim = RigidSim(m, 3, 1)
    q = np.tile(m.qpos0, (3, 1))
    joint = np.flatnonzero(m.jnt_limited)[-1]
    q[1:, m.jnt_qposadr[joint]] = m.jnt_range[joint, 1] + .003
    fric = np.zeros((3, m.nv))
    fric[1, [6, -1]] = .1
    torque = np.zeros((3, len(sim.tm.links.parent), 6))
    torque[2, sim.tm.body_link[1], 4] = 2.
    sim.set_state(q, np.zeros_like(fric), np.zeros((3, m.nu)), frictionloss=fric, xfrc=torque)
    sim.step()
    for i in range(3):
        m.dof_frictionloss[:] = fric[i]
        d = mj.MjData(m)
        d.qpos[:] = q[i]
        d.xfrc_applied[1, 4] = torque[i, sim.tm.body_link[1], 4]
        mj.mj_step(m, d)
        assert sim.stats[i, 1] == d.nefc
        np.testing.assert_allclose(sim.qvel[i], d.qvel, atol=2e-4, rtol=0)


def test_contact_layout_across_simd_groups_and_overflow():
    spheres = ''.join(f'<geom type="sphere" size=".01" pos="{x * .03} {y * .03} 0"/>'
                      for x in range(-3, 4) for y in range(-2, 3))
    model = mj.MjModel.from_xml_string(f"""
        <mujoco>
          <default><geom condim="1"/></default>
          <worldbody>
            <geom type="plane" size="1 1 .1"/>
            <body pos="0 0 .009"><freejoint/>{spheres}</body>
          </worldbody>
        </mujoco>
    """)
    d = mj.MjData(model)
    mj.mj_step(model, d)
    assert d.ncon == d.nefc == 35
    for capacity in (35, 34):
        sim = RigidSim(model, 1, 1, max_con=35, max_rows=capacity)
        sim.set_state(model.qpos0[None], np.zeros((1, model.nv)), np.zeros((1, 0)))
        sim.run()
        assert sim.views()['ncontacts'][0] == 35
        if capacity == 35:
            assert sim.status[0] == 0
            assert sim.stats[0, 1] == d.nefc
            np.testing.assert_array_equal(sim.views()['con'][0, :, 0], np.arange(35))
            np.testing.assert_allclose(sim.qvel[0], d.qvel, atol=2e-4, rtol=0)
        else:
            assert sim.status[0] == 1
            np.testing.assert_array_equal(sim.qpos[0], model.qpos0.astype(np.float32))


def test_fused_humanoid_matches_separate_dispatches():
    """Compare fused and staged solves across 32 active rows, including per-pair friction."""
    path = Path(__file__).resolve().parents[1] / 'bench/h2h/models/humanoid.xml'
    m = mj.MjModel.from_xml_path(str(path))
    n = 9
    fast = RigidSim(m, n, 1, pair_friction=True, link_dr=True)
    # Client kernels can inspect device scratch, so they retain separate stages.
    staged = RigidSim(m, n, 1, pair_friction=True, link_dr=True, env_source='// inspect scratch')
    assert fast.sc.full_dispatches[-1][0] == 'rs_solve_kernel'
    assert staged.sc.full_dispatches[-1][0] == 'rs_integrate_kernel'
    assert 'rs_noslip_kernel' not in [d[0] for d in staged.sc.full_dispatches]
    assert fast.sc_stride < staged.sc_stride
    assert fast.offsets['SC_HC'] == fast.offsets['SC_XA']
    assert fast.offsets['SC_MOM'] == fast.offsets['SC_DF']
    assert staged.offsets['SC_DF'] - staged.offsets['SC_MOM'] == m.nu * m.nv
    rng = np.random.default_rng(42)
    q = np.tile(m.qpos0, (n, 1))
    q[2::3, 2] += .2
    v = rng.normal(0, .1, (n, m.nv))
    ctrl = rng.uniform(-.05, .05, (n, m.nu))
    loss = np.zeros_like(v)
    loss[1::3, 6] = .05
    loss[2::3, 7:10] = .1
    mu = rng.uniform(.3, 1.1, (n, len(fast.pairs)))
    arm = rng.uniform(.01, .1, v.shape)
    for sim in (fast, staged):
        sim.set_state(q, v, ctrl, frictionloss=loss, pair_friction=mu, armature=arm)
    for step in range(10):
        fast.step()
        staged.step()
        if step == 0:
            np.testing.assert_array_equal(fast.stats[:3, 1], [32, 33, 3])
        np.testing.assert_array_equal(fast.state, staged.state)
        for key in ('R', 'P', 'V', 'ACC', 'qacc', 'ncontacts'):
            np.testing.assert_array_equal(fast.views()[key], staged.views()[key])
        for i, rows in enumerate(fast.stats[:, 1].astype(int)):
            np.testing.assert_array_equal(fast.views()['force'][i, :rows], staged.views()['force'][i, :rows])


def test_fused_jacobian_capacity_preserves_signed_joint_rows():
    """Compare local and device storage for contacts, friction and both limit signs."""
    path = Path(__file__).resolve().parents[1] / 'bench/h2h/models/humanoid.xml'
    m = mj.MjModel.from_xml_path(str(path))
    n = 3
    q = np.tile(m.qpos0, (n, 1))
    q[1:, 2] += .2
    joint = np.flatnonzero(m.jnt_limited)[-1]
    q[1:, m.jnt_qposadr[joint]] = m.jnt_range[joint] + [-.003, .003]
    v = np.zeros((n, m.nv))
    v[1:, m.jnt_dofadr[joint]] = [-.1, .1]
    loss = np.zeros_like(v)
    loss[1:, 6] = .05
    local = RigidSim(m, n, 1, max_rows=32)
    device = RigidSim(m, n, 1, max_rows=33)
    assert local.offsets['SC_AREF'] == local.offsets['SC_J']
    assert device.offsets['SC_AREF'] - device.offsets['SC_J'] == 33 * m.nv
    # 33 x 27 Jacobian entries are just short of 64 x 14 contact floats.
    for sim in (local, device):
        assert sim.offsets['SC_XA'] - sim.offsets['SC_HC'] == 64 * 14
        sim.set_state(q, v, np.zeros((n, m.nu)), frictionloss=loss)
        sim.step()
        np.testing.assert_array_equal(sim.stats[:, 1], [32, 2, 2])
    np.testing.assert_array_equal(local.state, device.state)
    for i, count in enumerate([32, 2, 2]):
        np.testing.assert_array_equal(local.views()['force'][i, :count], device.views()['force'][i, :count])
        m.dof_frictionloss[:] = loss[i]
        d = mj.MjData(m)
        d.qpos[:], d.qvel[:] = q[i], v[i]
        mj.mj_step(m, d)
        np.testing.assert_allclose(local.qvel[i], d.qvel, atol=2e-4, rtol=0)


def test_fused_row_overflow_stops_only_affected_environment():
    path = Path(__file__).resolve().parents[1] / 'bench/h2h/models/humanoid.xml'
    m = mj.MjModel.from_xml_path(str(path))
    sim = RigidSim(m, 2, 1, max_rows=32)
    q = np.tile(m.qpos0, (2, 1))
    loss = np.zeros((2, m.nv))
    loss[1, 6] = .1
    sim.set_state(q, np.zeros_like(loss), np.zeros((2, m.nu)), frictionloss=loss)
    sim.run(3)
    np.testing.assert_array_equal(sim.status, [0, 1])
    np.testing.assert_array_equal(sim.qpos[1], q[1].astype(np.float32))
    assert np.any(sim.qpos[0] != sim.qpos[1])


def test_mixed_contact_dimensions_across_partial_tiles():
    spheres = ''.join(f'<geom type="sphere" size=".03" pos="{x} {y} 0" condim="{dim}"/>'
                      for x, y, dim in [(-.1, -.1, 1), (-.1, .1, 3), (.1, -.1, 4), (.1, .1, 6)])
    m = mj.MjModel.from_xml_string(f"""
      <mujoco>
        <worldbody>
          <geom type="plane" size="1 1 .1" condim="1"/>
          <body pos="0 0 .029">
            <freejoint/>{spheres}
            <body pos="0 0 .1">
              <joint type="hinge" axis="1 0 0"/>
              <joint type="hinge" axis="0 1 0"/>
              <geom type="sphere" size=".02" contype="0" conaffinity="0"/>
            </body>
          </body>
        </worldbody>
      </mujoco>
    """)
    n = 259  # two full collision tiles followed by three environments
    rng = np.random.default_rng(42)
    q = np.tile(m.qpos0, (n, 1))
    q[1::3, 2] += .02
    v = rng.normal(0, .01, (n, m.nv))
    sim = RigidSim(m, n, 1)
    sim.set_state(q, v, np.zeros((n, 0)))
    sim.step()
    d = mj.MjData(m)
    for i in range(n):
        mj.mj_resetData(m, d)
        d.qpos[:], d.qvel[:] = q[i], v[i]
        mj.mj_step(m, d)
        assert sorted(d.contact.dim) == ([] if i % 3 == 1 else [1, 3, 4, 6])
        assert sim.views()['ncontacts'][i] == d.ncon
        assert sim.stats[i, 1] == d.nefc
        np.testing.assert_allclose(sim.qvel[i], d.qvel, atol=2e-4, rtol=0)


def test_parallel_joint_rows_preserve_mujoco_order_and_capacity():
    """Both limit sides can be active. Equalities come first, tendon limits last."""
    bodies = ''.join(f'<body pos="{i} 0 0"><joint name="j{i}" type="slide" range="-.1 .1" margin=".101"/>'
                     '<geom type="sphere" size=".1"/></body>' for i in range(12))
    m = mj.MjModel.from_xml_string(f"""
        <mujoco>
          <option jacobian="dense"/>
          <worldbody>{bodies}</worldbody>
          <equality><joint joint1="j1" joint2="j2"/></equality>
          <tendon><fixed range=".001 .1"><joint joint="j3" coef="1"/></fixed></tendon>
        </mujoco>
    """)
    loss = np.full((3, m.nv), .1)
    loss[1:, ::2] = 0
    active = np.array([[1], [1], [0]])
    full = RigidSim(m, 3, 1, max_rows=38)
    small = RigidSim(m, 3, 1, max_rows=32)
    for sim in (full, small):
        sim.set_state(np.tile(m.qpos0, (3, 1)), np.zeros_like(loss), np.zeros((3, 0)),
                      frictionloss=loss, eq_active=active)
        sim.run()
    np.testing.assert_array_equal(full.status, 0)
    np.testing.assert_array_equal(full.stats[:, 1], [38, 32, 31])
    np.testing.assert_array_equal(small.status, [1, 0, 0])
    np.testing.assert_array_equal(small.qpos[0], m.qpos0)
    np.testing.assert_array_equal(small.state[1:], full.state[1:])
    start = full.offsets['SC_J']
    for i in range(3):
        m.dof_frictionloss[:] = loss[i]
        d = mj.MjData(m)
        d.eq_active[:] = active[i]
        mj.mj_step(m, d)
        assert full.stats[i, 1] == d.nefc
        np.testing.assert_array_equal(full.scratch[i, start:start + d.efc_J.size], d.efc_J)
        np.testing.assert_allclose(full.qvel[i], d.qvel, atol=2e-6, rtol=0)
