"""Exercise the 64-bit boundary in Jacobians, external forces and noslip islands."""
import mujoco as mj
import numpy as np
import pytest

from brazen.gpu_cpu import CpuStep
from brazen.gpu_model import _arr
from brazen.gpu_sim import RigidSim
from brazen.inspection import inspect_model


def wide_model(nv):
    # Independent slides followed by a two-axis carriage straddling bit 63 at nv=65.
    slide = ('<body><joint type="slide" axis="0 0 1"/>'
             '<inertial mass="1" pos="0 0 0" diaginertia="1 1 1"/></body>')
    return mj.MjModel.from_xml_string(f"""
        <mujoco>
          <option integrator="implicitfast" cone="elliptic" noslip_iterations="2"/>
          <default><joint damping=".2" armature=".01"/></default>
          <worldbody>
            <geom type="plane" size="1 1 .1"/>
            {slide * (nv - 2)}
            <body pos="0 0 .049">
              <joint type="slide" axis="1 0 0"/>
              <inertial mass=".1" pos="0 0 0" diaginertia=".01 .01 .01"/>
              <body name="tip">
                <joint type="slide" axis=".1 0 1"/>
                <geom type="sphere" size=".05" mass=".2"/>
              </body>
            </body>
          </worldbody>
        </mujoco>
    """)


@pytest.mark.parametrize('nv', [65, 128])
def test_high_dof_contacts_and_wrench(nv, tmp_path):
    m = wide_model(nv)
    assert inspect_model(m)['ok']
    sim = RigidSim(m, 2, 0)
    q = np.tile(m.qpos0, (2, 1))
    q[1, -1] = .03
    v = np.zeros((2, m.nv))
    v[:, -2] = .03
    x = np.zeros((2, len(sim.tm.links.parent), 6))
    tip = m.body('tip').id
    x[:, sim.tm.body_link[tip], :3] = [.2, 0, .3]
    sim.set_state(q, v, np.zeros((2, 0)), xfrc=x)
    sim.step()
    np.testing.assert_array_equal(sim.views()['ncontacts'], [1, 0])
    assert sim.stats[0, 3] > 0
    cpu = CpuStep(sim.tm, sim.pairs, sim.pp, m.geom_bodyid, -1, m.opt.impratio, out_dir=tmp_path)
    for i in range(2):
        d = mj.MjData(m)
        d.qpos[:], d.qvel[:] = q[i], v[i]
        d.xfrc_applied[tip, :3] = [.2, 0, .3]
        mj.mj_step(m, d)
        state = cpu.state(q[i], v[i], d.ctrl, d.mocap_pos, d.mocap_quat, xfrc=x[i])
        scratch, _ = cpu.kinematics(state)
        assert cpu.step(state, scratch, sim.views()['contacts'][i, :d.ncon]) == 0
        np.testing.assert_allclose(state[m.nq:m.nq + nv], d.qvel, atol=2e-5, rtol=0)
        assert sim.stats[i, 1] == d.nefc
        np.testing.assert_allclose(sim.qvel[i], d.qvel, atol=2e-5, rtol=0)
        np.testing.assert_allclose(sim.qpos[i], d.qpos, atol=1e-6, rtol=0)


def test_generated_mask_preserves_both_ends_of_each_word():
    # Mixed integers otherwise promote to float64 and lose the low bits.
    both = (1 << 63) | 1
    table = _arr('ulong', 'L_DOFMASK', [(1, 0), (both, both)])
    assert table.endswith(f'{{1ul, 0ul, {both}ul, {both}ul}};')


def test_reject_oversize_model():
    m = wide_model(129)
    assert inspect_model(m)['diagnostics'][0]['code'] == 'unsupported_dofs'
    with pytest.raises(ValueError, match='1 to 128'):
        RigidSim(m, 1, 0)
