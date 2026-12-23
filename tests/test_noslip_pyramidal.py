"""Noslip under pyramidal cones and the failure code for non-finite input, against MuJoCo C."""
import mujoco as mj
import numpy as np
import pytest

from brazen.export import export
from brazen.gpu_cpu import CpuStep
from brazen.gpu_sim import RigidSim
from brazen.mjpair import mujoco_contacts
from brazen.step import step

CAPSULE = '<body pos=".3 0 {z}"><freejoint/><geom type="capsule" size=".03 .08" euler="0 90 0" condim="4"/></body>'
SLIDES = '<body pos="0 {y} 2"><joint type="slide" axis="0 0 1" frictionloss=".5"/><geom size=".05" contype="0" conaffinity="0"/></body>'


def model(cone='pyramidal', integrator='implicitfast', slides=1, noslip=20):
    """Boxes (condim 3 and 6) and a capsule (condim 4) pushed sideways by gravity, plus dry-friction slides."""
    return mj.MjModel.from_xml_string(f'''<mujoco>
      <option timestep=".002" cone="{cone}" integrator="{integrator}" noslip_iterations="{noslip}" gravity="3 1 -9.81"/>
      <default><geom friction=".8 .01 .001"/></default>
      <worldbody><geom type="plane" size="5 5 .1"/>
        <body pos="0 0 .0995"><freejoint/><geom type="box" size=".1 .1 .1"/></body>
        <body pos="0 .5 .0995"><freejoint/><geom type="box" size=".1 .08 .1" condim="6"/></body>
        {CAPSULE.format(z=.0295)}{''.join(SLIDES.format(y=1 + .2 * i) for i in range(slides))}
      </worldbody></mujoco>''')


@pytest.mark.parametrize('integrator', ['implicitfast', 'Euler'])
def test_golden_matches_mujoco(integrator):
    m = model(integrator=integrator)
    m.opt.tolerance = 1e-30
    m.opt.noslip_tolerance = 0
    d, tm = mj.MjData(m), export(m)
    d.qvel[:] = np.random.default_rng(1).normal(0, .05, m.nv)
    for i in range(40):
        mj.mj_forward(m, d)
        _, qd, f = step(tm, d.qpos.copy(), d.qvel.copy(), d.ctrl, d.mocap_pos, d.mocap_quat, mujoco_contacts(m, d), m.opt.impratio)
        assert np.abs(f['efc_force'] - d.efc_force[:d.nefc]).max() < 1e-7
        mj.mj_step(m, d)
        assert np.abs(qd - d.qvel).max() < 1e-9


@pytest.mark.parametrize('slides', [1, 20])   # 19 and 38 dofs: a lane per dof, and the wide layout
def test_metal_and_cpu_build_match_mujoco(slides, tmp_path):
    m = model(slides=slides)
    n = 9
    rng = np.random.default_rng(2)
    d = mj.MjData(m)
    q, v = np.tile(m.qpos0, (n, 1)), rng.normal(0, .05, (n, m.nv))
    q[::3, 2] += .5   # one box in the air
    sim = RigidSim(m, n, 0)
    sim.set_state(q, v, np.zeros((n, 0)))
    sim.step()
    cpu = CpuStep(sim.tm, sim.pairs, sim.pp, m.geom_bodyid, -1, m.opt.impratio, out_dir=tmp_path)
    for i in range(n):
        mj.mj_resetData(m, d)
        d.qpos[:], d.qvel[:] = q[i], v[i]
        mj.mj_step(m, d)
        assert sim.views()['ncontacts'][i] == d.ncon and sim.stats[i, 1] == d.nefc and sim.stats[i, 3] > 0
        np.testing.assert_allclose(sim.qvel[i], d.qvel, atol=1e-4, rtol=0)
        st = cpu.state(q[i], v[i], d.ctrl, d.mocap_pos, d.mocap_quat)
        sc, _ = cpu.kinematics(st)
        assert cpu.step(st, sc, sim.views()['contacts'][i, :d.ncon]) == 0
        np.testing.assert_allclose(st[m.nq:m.nq + m.nv], d.qvel, atol=1e-4, rtol=0)


def test_sliding_after_a_second_matches_mujoco():
    speeds = []
    for noslip in (0, 20):
        m = model(noslip=noslip)
        d = mj.MjData(m)
        mj.mj_step(m, d, nstep=500)
        sim = RigidSim(m, 1, 0)
        sim.set_state(m.qpos0[None], np.zeros((1, m.nv)), np.zeros((1, 0)))
        sim.run(500)
        assert not sim.status.any()
        np.testing.assert_allclose(sim.qpos[0], d.qpos, atol=1e-4, rtol=0)
        speeds.append(sim.qvel[0, 0])
    assert speeds[1] < .1 * speeds[0]   # the box creeps at 1.4e-3 m/s without noslip


@pytest.mark.parametrize('where', ['ctrl', 'xfrc'])
@pytest.mark.parametrize('kind', ['tiny', 'fused', 'staged', 'wide'])
def test_nonfinite_input_fails_only_its_env(kind, where):
    joints = {'tiny': 1, 'fused': 10, 'staged': 3, 'wide': 34}[kind]
    links = ''.join(f'<body pos="{i} 0 1"><joint name="j{i}" axis="0 1 0"/><geom type="capsule" size=".02 .1" pos="0 0 .1" '
                    'contype="0" conaffinity="0"/></body>' for i in range(joints))
    m = mj.MjModel.from_xml_string(f'''<mujoco><option cone="pyramidal"
      integrator="{'Euler' if kind in ('tiny', 'fused') else 'implicitfast'}"/><worldbody>{links}</worldbody>
      <actuator><motor joint="j0"/></actuator></mujoco>''')
    for steps in (1, 3):
        for bad in (np.nan, np.inf):
            sim = RigidSim(m, 3, 0)
            ctrl, x = np.zeros((3, 1)), np.zeros((3, len(sim.tm.links.parent), 6))
            (ctrl if where == 'ctrl' else x[:, 0])[1, 0] = bad
            q = np.full((3, m.nq), .1)
            sim.set_state(q, np.zeros((3, m.nv)), ctrl, xfrc=x)
            sim.run(steps)
            assert sim.status.tolist() == [0, 6, 0]
            np.testing.assert_array_equal(sim.qpos[1], q[1].astype(np.float32))   # stopped where it failed
            assert (sim.qpos[[0, 2]] != sim.qpos[1]).all()
    with pytest.raises(RuntimeError, match='non-finite'):
        sim.set_state(q, np.zeros((3, m.nv)), ctrl, xfrc=x)
        sim.step()
