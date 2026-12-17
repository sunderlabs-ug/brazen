"""Work-list exhaustion must never advance an incomplete step."""
import mujoco as mj
import numpy as np
import pytest

from brazen import _metal as rm
from brazen.diagnostics import BrazenError
from brazen.gpu_sim import RigidSim


def landing(work, budget=None):
    m = mj.MjModel.from_xml_string("""
    <mujoco>
      <option timestep=".01" gravity="0 0 0"/>
      <worldbody>
        <geom size=".1" pos=".09 0 0"/>
        <geom size=".1" pos="-.09 0 0"/>
        <geom size=".1" pos="0 .09 0"/>
        <body pos="0 0 .18">
          <joint type="slide" axis="0 0 1"/><geom size=".1"/>
        </body>
      </worldbody>
    </mujoco>""")
    sim = RigidSim(m, 35, 1, max_con=8, max_rows=32, work_per_env=work, memory_budget_bytes=budget)
    sim.set_state(np.zeros((35, 1)), -np.ones((35, 1)), np.empty((35, 0)))
    return sim


def test_late_overflow_replays_only_the_unadvanced_steps():
    ref, small = landing(3), landing(1)
    state, ctx = small.state, small.sc.ctx
    old = rm.view(ctx, 19, 'u')
    ref.step()
    assert not ref.sc.counts[:35].any()
    ref.step(2)
    small.run(3)
    assert small.sc.capacity == 3 * 35
    assert small.sc.ctx is ctx and small.state is state
    assert rm.view(ctx, 19, 'u').size == 3 * old.size
    assert not old.any()  # the previous allocation is still safe to read
    np.testing.assert_array_equal(state, ref.state)
    assert not small.status.any()


def test_budget_refuses_growth_before_advancing_the_overflowed_step():
    ref = landing(1)
    nbytes = sum(ref.sc.buffer_sizes)
    limited = landing(1, nbytes)
    ref.step()
    with pytest.raises(BrazenError) as failure:
        limited.run(3)
    assert failure.value.code == 'memory_budget_exceeded'
    assert failure.value.estimate['total_bytes'] == nbytes + 48 * 35
    assert limited.sc.capacity == 35
    np.testing.assert_array_equal(limited.state, ref.state)


def test_raw_submissions_do_not_hide_overflows():
    sim = landing(1)
    with pytest.raises(BrazenError, match='overflow'):
        sim.sc._checked(rm.run(sim.sc.ctx, sim._programs(3)))
