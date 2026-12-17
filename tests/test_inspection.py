"""Model inspection uses the simulator's buffer plan and never loads the Metal host."""
import json
import subprocess
import sys

import mujoco as mj
import pytest

from brazen import _metal as rm
from brazen.diagnostics import BrazenError, doctor
from brazen.gpu_sim import RigidSim
from brazen.hfield_gpu import HFieldGrid
from brazen.inspection import inspect_model
import scene_data


def test_doctor_checks_the_dispatched_value():
    result = doctor()
    assert json.loads(json.dumps(result)) == result
    assert result['ok'] and result['metal']['result'] == 41


def test_inspection_runs_without_importing_metal():
    subprocess.run([sys.executable, '-c', """
import sys, json, mujoco
from brazen.inspection import inspect_model
model = mujoco.MjModel.from_xml_string('<mujoco><worldbody><body><joint/><geom size=".1"/></body></worldbody></mujoco>')
assert json.loads(json.dumps(inspect_model(model)))['ok']
assert 'brazen._metal' not in sys.modules
"""], check=True)


@pytest.mark.parametrize('scene', ['go2', 'pickplace_panda', 'go2w_course'])
def test_estimate_matches_every_metal_buffer_and_budget(scene):
    terrain = scene == 'go2w_course'
    m = scene_data.data_model(scene) if terrain else scene_data.model(scene)[0]
    options = dict(n_env=3, focus_body=1, max_con=80, max_rows=400, work_per_env=31)
    info = inspect_model(m, **options)
    assert info['ok'] and json.loads(json.dumps(info)) == info
    pairs = info['pairs']
    assert pairs['total'] == pairs['supported'] + len(pairs['heightfield_handled'])
    assert bool(pairs['heightfield_handled']) == terrain
    assert bool(info['requirements']) == terrain
    size = info['estimate']['total_bytes']
    hf = HFieldGrid.of_model(m, 'c') if terrain else None
    sim = RigidSim(m, **options, hfield=hf, memory_budget_bytes=size)
    actual = [rm.view(sim.sc.ctx, i, 'u').nbytes for i in range(30)]
    assert info['estimate']['buffer_bytes'] == actual
    assert size == sum(actual)
    failed = inspect_model(m, **options, memory_budget_bytes=size - 1)
    assert not failed['ok']
    with pytest.raises(BrazenError) as exc:
        RigidSim(m, **options, hfield=hf, memory_budget_bytes=size - 1)
    assert failed['diagnostics'] == [exc.value.to_dict()]
    assert exc.value.code == 'memory_budget_exceeded'


def test_collects_multiple_validation_errors_and_unhandled_pairs():
    m = mj.MjModel.from_xml_string("""
        <mujoco>
          <option integrator="RK4" solver="CG"/>
          <worldbody>
            <geom type="plane" size="1 1 .1"/>
            <body><freejoint name="q"/><geom type="ellipsoid" size=".2 .3 .4"/></body>
          </worldbody>
          <actuator><motor joint="q"/></actuator>
        </mujoco>""")
    report = inspect_model(m)
    assert not report['ok'] and report['pairs']['unhandled'] == [[0, 1]]
    assert {d['path'] for d in report['diagnostics']} >= {
        'model.opt.solver', 'model.opt.integrator', 'model.actuator[0]', 'model.geom[0,1]'}
    for issue in report['diagnostics']:
        assert issue['message'] and issue['fix'] and not issue['ok']
        assert set(issue) == {'ok', 'code', 'path', 'message', 'fix', 'estimate'}


def test_heightfield_box_is_unhandled():
    m = mj.MjModel.from_xml_string("""
        <mujoco>
          <asset><hfield name="terrain" size="1 1 .1 .1" nrow="2" ncol="2"/></asset>
          <worldbody>
            <geom type="hfield" hfield="terrain"/>
            <body><freejoint/><geom type="box" size=".1 .1 .1"/></body>
          </worldbody>
        </mujoco>""")
    info = inspect_model(m)
    assert not info['ok']
    assert info['pairs']['unhandled'] == [[0, 1]]
    assert not info['pairs']['heightfield_handled']
