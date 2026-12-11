"""Planar projection agrees with full 3D steps on each coordinate plane."""
import mujoco as mj
import numpy as np
import pytest

from brazen.export import export
from brazen.gpu_sim import RigidSim
from brazen.gpu_tiny import planar_axis


def _model(normal, slide):
    return mj.MjModel.from_xml_string(f"""
      <mujoco>
        <option timestep=".001" gravity=".4 -1 -9.81"><flag contact="disable"/></option>
        <default>
          <joint armature=".02" stiffness=".15"/>
          <geom type="box" size=".02 .04 .07" pos=".03 -.05 .04" euler="10 15 30"/>
        </default>
        <worldbody>
          <body pos=".03 -.02 .04">
            <joint type="hinge" axis="{normal}" pos=".01 .02 -.03"/>
            <geom/>
            <body pos="-.1 .12 .17">
              <joint name="slide" type="slide" axis="{slide}"/>
              <geom/>
              <body pos=".1 .01 .01">
                <joint type="hinge" axis="{normal}"/>
                <geom/>
              </body>
            </body>
          </body>
        </worldbody>
        <actuator><motor joint="slide"/></actuator>
      </mujoco>
    """)


@pytest.mark.parametrize('axis,normal,slide', [(0, '-1 0 0', '0 1 1'), (1, '0 1 0', '1 0 -1'), (2, '0 0 -1', '1 1 0')])
def test_projected_and_spatial_rollouts_match(axis, normal, slide):
    m = _model(normal, slide)
    n = 35
    sim = RigidSim(m, n, 2)
    assert planar_axis(sim.tm) == axis
    rng = np.random.default_rng(42)
    sim.set_state(rng.normal(0, .1, (n, 3)), rng.normal(0, .2, (n, 3)), rng.normal(0, .1, (n, 1)),
                  xfrc=rng.normal(0, .01, (n, 3, 6)))
    start = sim.state.copy()
    sim.run(61)
    assert not sim.status.any()
    projected = sim.state.copy()
    sim.state[:] = start
    sim.step(61)
    np.testing.assert_array_equal(projected, sim.state)


def test_out_of_plane_motion_is_excluded():
    assert planar_axis(export(_model('1 0 0', '1 1 0'))) is None
    m = _model('0 0 1', '1 0 0')
    m.jnt_axis[2] = [1, 0, 0]
    assert planar_axis(export(m)) is None
    m = _model('0 0 1', '1 0 0')
    m.body_quat[2] = [.5, .5, .5, .5]
    assert planar_axis(export(m)) is None
