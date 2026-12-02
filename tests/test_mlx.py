"""Exercise the Metal DLPack handoff in both directions."""
import gc

import mujoco as mj
import numpy as np
import pytest

mx = pytest.importorskip('mlx.core', minversion='0.32.5')

from brazen import mlx  # noqa: E402
from brazen.gpu_sim import RigidSim  # noqa: E402


@pytest.mark.parametrize('n', [1, 129])
def test_mlx_state_and_controls(n):
    m = mj.MjModel.from_xml_string("""
        <mujoco>
          <worldbody>
            <body>
              <joint name="x" type="slide"/>
              <joint name="y" type="slide" axis="0 1 0"/>
              <geom type="sphere" size=".1"/>
            </body>
          </worldbody>
          <actuator><motor joint="x"/><motor joint="y"/></actuator>
        </mujoco>
    """)
    direct, reference = (RigidSim(m, n, 0) for _ in range(2))
    assert not direct.sc.pairs.size
    assert all(not d[0].startswith('rc_') for d in direct.sc.full_dispatches)
    q = np.arange(n * 2, dtype=np.float32).reshape(n, 2) / 1024
    qd = q * -0.5
    for sim in (direct, reference):
        sim.set_state(q, qd, np.zeros_like(q))
    pos, vel = mlx.state_view(direct)
    np.testing.assert_array_equal(np.array(pos), q)
    np.testing.assert_array_equal(np.array(vel), qd)

    for _ in range(3):
        packed = mx.stack([pos[:, 0] + vel[:, 1], pos[:, 1] + 1])
        controls = packed.T
        reference.set_ctrl(np.array(controls))
        reference.run(2)
        mlx.run(direct, controls, steps=2)
        np.testing.assert_array_equal(direct.status, np.zeros(n, dtype=np.int32))
        np.testing.assert_array_equal(direct.state, reference.state)
        np.testing.assert_array_equal(np.array(pos), reference.qpos)
        np.testing.assert_array_equal(np.array(vel), reference.qvel)

    # A row slice can share a contiguous Metal allocation with a nonzero offset.
    sliced = mx.full((n + 1, 2), 0.25, dtype=mx.float32)[1:]
    reference.set_ctrl(np.array(sliced))
    reference.run()
    mlx.run(direct, sliced)
    np.testing.assert_array_equal(direct.state, reference.state)

    with pytest.raises(ValueError, match='controls array'):
        mlx.run(direct, mx.zeros((n, 1)))
    with pytest.raises(ValueError, match='steps must be positive'):
        mlx.run(direct, controls, steps=0)

    del direct, sim
    gc.collect()
    # The consumer retains the Metal buffer even after the simulation is gone.
    np.testing.assert_array_equal(np.array(pos), reference.qpos)
    np.testing.assert_array_equal(np.array(vel), reference.qvel)
