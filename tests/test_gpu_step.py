"""The float32 step kernels (native/rs_*.metal): their CPU build against the float64
golden (brazen/step.py) with MuJoCo C's contacts, the Metal build against the CPU build, and
whole task episodes on the CPU build (our collision and step) against MuJoCo's outcome."""
import tempfile

import mujoco as mj
import numpy as np
import pytest

pytest.importorskip('mujoco')
from brazen import kinematics as kin  # noqa: E402
from brazen.collision.scene import Layout  # noqa: E402
from brazen.cpu_sim import CpuSim  # noqa: E402
from brazen.export import export  # noqa: E402
from brazen.gpu_cpu import CpuStep, layout, strides  # noqa: E402
from brazen.mjpair import mujoco_contacts  # noqa: E402
from brazen.step import step  # noqa: E402
import scene_data  # noqa: E402

def _load(name):
    return scene_data.episode(name)


def _states(m, d, z, every):
    for i in range(0, len(z['qpos']), every):
        d.qpos[:] = z['qpos'][i]
        d.qvel[:] = 0.0
        if 'mocap_pos' in z:
            d.mocap_pos[:], d.mocap_quat[:] = z['mocap_pos'][i], z['mocap_quat'][i]
        mj.mj_step(m, d)   # realistic velocities
        mj.mj_forward(m, d)
        yield d.qpos.copy(), d.qvel.copy(), d.ctrl.copy(), d.mocap_pos.copy(), d.mocap_quat.copy()


def _mujoco_rows(m, d, lay, origin):
    index = {tuple(sorted(p)): k for k, p in enumerate(lay.pairs)}
    rows = []
    for c in d.contact[:d.ncon]:
        r = np.zeros(14, np.float32)
        r[0], r[1:4], r[4:13] = c.dist, c.pos - origin, c.frame
        r[13:14] = np.array([index[tuple(sorted((int(c.geom1), int(c.geom2))))]], np.int32).view(np.float32)
        rows.append(r)
    return np.array(rows, np.float32).reshape(-1, 14)


@pytest.mark.parametrize('name', ['pickplace_panda', 'nist_round_8'])
def test_cpu_build_matches_golden_step(name, tmp_path):
    z, m, d, part = _load(name)
    lay = Layout(m)
    tm = export(m)
    focus = int(tm.body_link[part])
    cpu = CpuStep(tm, lay.pairs, lay.pp, m.geom_bodyid, focus, m.opt.impratio, out_dir=tmp_path)
    hdr = (tmp_path / 'rs_model.h').read_text()
    assert (cpu.st_stride, cpu.sc_stride) == strides(hdr)
    o = layout(hdr)
    names = dict(R='SC_R', P='SC_P', S='SC_S', origin='SC_ORIGIN', J='SC_J', aref='SC_AREF', D='SC_D', kind='SC_KIND',
                 force='SC_FORCE', count='SC_COUNT', qderiv='SC_QDER', M='TW_M', smooth='TW_SMOOTH', bias='TW_BIAS',
                 a0='TW_A0', qacc='TW_QACC', qfrc_constraint='TW_GRAD')
    assert {k: o[v] for k, v in names.items()} == cpu.offsets   # the Python mirror of rs_common.metal
    errs, unconverged = [], 0
    for q, qd, ctrl, mp, mq in _states(m, d, z, max(1, len(z['qpos']) // 20)):
        R, p, _, _ = kin.link_poses(tm, q, mp, mq)
        st = cpu.state(q, qd, ctrl, mp, mq)
        sc, _ = cpu.kinematics(st)
        assert cpu.step(st, sc, _mujoco_rows(m, d, lay, p[focus])) == 0
        q1, qd1, _ = step(tm, q, qd, ctrl, mp, mq, mujoco_contacts(m, d), m.opt.impratio)
        errs.append(np.abs(st[tm.nq:tm.nq + tm.nv] - qd1).max() / max(1.0, np.abs(qd1).max()))
        assert np.abs(st[:tm.nq] - q1).max() < 1e-5
        unconverged += int(st[o['ST_STATS'] + 4])
    assert np.median(errs) < 1e-4 and max(errs) < 2e-3
    assert unconverged == 0   # every Newton solve ends at the gradient test


def test_metal_matches_cpu_build():
    from brazen.gpu_sim import RigidSim
    z, m, d, part = _load('pickplace_panda')
    states = list(_states(m, d, z, 1))
    sim = RigidSim(m, len(states), part)
    assert [d[0] for d in sim.sc.full_dispatches[-2:]] == ['rs_noslip_kernel', 'rs_integrate_kernel']
    assert sim.offsets['SC_AREF'] - sim.offsets['SC_J'] == 256 * m.nv
    sim.set_state(*[np.array([s[j] for s in states]) for j in range(5)])
    sim.step()
    # Newton solves that stopped at float32 step resolution just short of the gradient test
    # (2 of 167 here, both within 10 % of its threshold)
    assert sim.unconverged.sum() <= 0.02 * len(states)
    cpu = CpuSim(m, part, tempfile.mkdtemp())
    errs = []
    for i, (q, qd, ctrl, mp, mq) in enumerate(states):
        d.qpos[:], d.qvel[:], d.ctrl[:] = q, qd, ctrl
        cpu.step(d)
        errs.append(np.abs(sim.qvel[i] - d.qvel).max() / max(1.0, np.abs(d.qvel).max()))
    assert np.median(errs) < 1e-4 and np.percentile(errs, 99) < 5e-3


def test_metal_step_repeats_exactly():
    """The collision pass appends contacts in thread order; the step must not depend on it."""
    from brazen.gpu_sim import RigidSim
    z, m, d, part = _load('pickplace_panda')
    states = list(_states(m, d, z, 1)) * 4   # each state in four env slots
    n = len(states) // 4
    args = [np.array([s[j] for s in states]) for j in range(5)]
    sim = RigidSim(m, len(states), part)
    runs = []
    for _ in range(2):
        sim.set_state(*args)
        sim.step(20)
        runs.append((sim.qpos.copy(), sim.qvel.copy()))
    assert np.array_equal(runs[0][0], runs[1][0]) and np.array_equal(runs[0][1], runs[1][1])
    assert np.array_equal(runs[0][0][:n], runs[0][0][3 * n:])


@pytest.mark.parametrize('nv', [8, 32])
def test_fused_mass_solve_at_simd_boundaries(nv):
    """Coupled hinge chains with tendon actuation or more actuators than lanes."""
    from brazen.gpu_sim import RigidSim
    chain = ''.join(f'<body pos=".05 0 0"><joint name="j{i}" axis="0 1 0" armature=".1"/>'
                    '<geom type="sphere" size=".02" contype="0" conaffinity="0"/>' for i in range(nv))
    tendon = '<tendon><fixed name="t"><joint joint="j1" coef=".5"/></fixed></tendon>' if nv == 8 else ''
    motors = '<motor tendon="t"/>' if tendon else ''.join(f'<motor joint="j{i % nv}"/>' for i in range(nv + 1))
    m = mj.MjModel.from_xml_string(f"""
        <mujoco>
          <worldbody>{chain}{'</body>' * nv}</worldbody>
          {tendon}
          <actuator>{motors}</actuator>
        </mujoco>
    """)
    rng = np.random.default_rng(128)
    q, v, u = [rng.normal(0, .1, (5, size)) for size in (nv, nv, m.nu)]
    fused = RigidSim(m, len(q), 1, max_rows=32)
    staged = RigidSim(m, len(q), 1, max_rows=32, env_source='// inspect scratch')
    assert fused.sc_stride < staged.sc_stride
    assert fused.offsets['SC_DF'] - fused.offsets['SC_MOM'] == m.nu * nv
    for sim in (fused, staged):
        sim.set_state(q, v, u)
        sim.step(3)
    np.testing.assert_array_equal(fused.state, staged.state)
    np.testing.assert_array_equal(fused.views()['qacc'], staged.views()['qacc'])
