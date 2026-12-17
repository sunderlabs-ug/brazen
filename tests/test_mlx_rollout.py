"""Real Metal rollouts, including NIST states and MuJoCo contact forces."""
import gc

import mujoco as mj
import numpy as np
import pytest

mx = pytest.importorskip('mlx.core', minversion='0.32.5')

from brazen import mlx  # noqa: E402
from brazen.gpu_sim import RigidSim  # noqa: E402
import scene_data  # noqa: E402


def test_nist_masked_reset_and_live_views():
    z, m, d, part = scene_data.episode('nist_round_8')
    n = 5
    sim = RigidSim(m, n, part, env_floats=2, env_global=11, link_dr=True, pair_friction=True)
    sim.set_state(z['qpos'][:n], np.zeros((n, m.nv)), np.zeros((n, m.nu)), z['mocap_pos'][:n], z['mocap_quat'][:n])
    state, status, v = mlx.state_matrix(sim), mlx.status_view(sim), mlx.views(sim)
    custom, shared = mlx.envbuf_view(sim), mlx.envglobal_view(sim)
    mx.eval(state, status, v, custom, shared)
    sim.envbuf[:] = np.arange(2*n).reshape(n, 2)
    sim.envglobal[:] = np.arange(11) + 32
    initial = sim.state.copy()
    sim.step(2)
    live = sim.state.copy()
    previous = {k: a.copy() for k, a in sim.views().items()}
    for k, a in previous.items():
        np.testing.assert_array_equal(np.asarray(v[k]), a)
    np.testing.assert_array_equal(np.asarray(state), live)
    # Exercise full state recovery, including per-row solver and DR fields.
    sim.status[:] = [3, 0, 5, 0, 2]
    mask = status != 0
    failed = sim.status != 0
    sim.state[failed] = np.nan
    sim.scratch[failed] = np.nan
    src = np.arange(n)[::-1]
    bank = mx.array(initial)
    selected = bank[mx.array(src.copy())]
    with pytest.raises(ValueError, match='mask'):
        mlx.masked_reset(sim, status, selected)
    with pytest.raises(ValueError, match='state bank'):
        mlx.masked_reset(sim, mask, selected[:, :-1])
    mlx.masked_reset(sim, mask, selected)
    np.testing.assert_array_equal(np.asarray(status), np.zeros(n))
    np.testing.assert_array_equal(np.asarray(state), np.where(failed[:, None], initial[src], live))
    np.testing.assert_array_equal(np.asarray(custom), np.arange(2*n).reshape(n, 2))
    np.testing.assert_array_equal(np.asarray(shared), np.arange(11) + 32)
    for k, a in sim.views().items():
        np.testing.assert_array_equal(np.asarray(v[k]), a)
        np.testing.assert_array_equal(a[~failed], previous[k][~failed])
    for k in ('ncontacts', 'ncon_rows', 'force', 'contacts'):
        np.testing.assert_array_equal(np.asarray(v[k])[failed], 0)
    site = m.site('arm/hand/tcp').id
    pos, rot = map(np.asarray, mlx.site_pose(sim, site))
    for i in np.flatnonzero(failed):
        d.qpos[:] = z['qpos'][src[i]]
        d.mocap_pos[:], d.mocap_quat[:] = z['mocap_pos'][src[i]], z['mocap_quat'][src[i]]
        mj.mj_fwdPosition(m, d)
        np.testing.assert_allclose(pos[i], d.site_xpos[site], atol=5e-7)
        np.testing.assert_allclose(rot[i], d.site_xmat[site].reshape(3, 3), atol=5e-7)
    # Apply per-episode friction variation entirely on the GPU.
    lanes = mx.arange(n, dtype=mx.uint32)
    u = mlx.philox(17, lanes, mx.zeros_like(lanes), stream=6)
    a, b = sim.offsets['ST_PFRIC'], sim.offsets['ST_PAYLOAD']
    friction = selected[:, a:b] * (0.9 + 0.2 * u[:, :1])
    varied = mx.concatenate([selected[:, :a], friction, selected[:, b:]], axis=1)
    mlx.masked_reset(sim, mx.array(failed), varied)
    np.testing.assert_array_equal(sim.state[failed, a:b], np.asarray(friction)[failed])
    np.testing.assert_array_equal(sim.state[~failed], live[~failed])
    sim.step()
    assert np.isfinite(sim.state).all()
    assert np.asarray(v['ncontacts']).sum() > 0
    final = sim.state.copy()
    del sim
    gc.collect()
    np.testing.assert_array_equal(np.asarray(state), final)


@pytest.mark.parametrize('cone', ['elliptic', 'pyramidal'])
def test_contact_wrench_matches_mujoco(cone):
    m = mj.MjModel.from_xml_string(f"""
        <mujoco>
          <option cone="{cone}"/>
          <default><geom condim="6" friction=".8 .02 .01"/></default>
          <worldbody>
            <geom type="plane" size="0 0 .1"/>
            <body pos="0 0 .098">
              <freejoint/>
              <site pos=".2 .1 .3"/>
              <body><geom type="sphere" size=".1"/></body>
            </body>
          </worldbody>
        </mujoco>
    """)
    sim = RigidSim(m, 3, 1)
    wrench = mlx.ContactWrench(sim, 0)
    d = mj.MjData(m)
    q = np.tile(m.qpos0, (3, 1))
    q[:, 2] = [.098, .11, .099]
    qd = np.array([[.1, .02, 0, .1, .2, .3], [0]*6, [-.03, 0, 0, 0, .3, 0]])
    sim.set_state(q, qd, np.empty((3, 0)))
    sim.step()
    actual = np.asarray(wrench())
    for i in range(3):
        mj.mj_resetData(m, d)
        d.qpos[:], d.qvel[:] = q[i], qd[i]
        mj.mj_forward(m, d)
        want = np.zeros(6)
        for j, ct in enumerate(d.contact):
            f = np.empty(6)
            mj.mj_contactForce(m, d, j, f)
            force, torque = f.reshape(2, 3) @ ct.frame.reshape(3, 3)
            want[:3] += force
            want[3:] += torque + np.cross(ct.pos - d.site_xpos[0], force)
        np.testing.assert_allclose(actual[i], want, atol=2e-4, rtol=1e-4)
    sim.status[0] = 5
    assert np.isnan(np.asarray(wrench())[0]).all()
    mlx.masked_reset(sim, mx.array([True, True, False]), mx.array(sim.state.copy()))
    np.testing.assert_array_equal(np.asarray(wrench())[:2], 0)
    np.testing.assert_array_equal(np.asarray(wrench())[2], actual[2])


def test_philox_vectors_and_batch_invariance():
    # Random123 published all-zero Philox4x32-10 block.
    vector = np.array([0x6627e8d5, 0xe169c58d, 0xbc57ac4c, 0x9b00dbd8], np.uint32)
    lanes = mx.arange(129, dtype=mx.uint32)
    episodes = lanes * 7
    out = np.asarray(mlx.philox(0, lanes, episodes))
    np.testing.assert_array_equal(out[0], (vector >> 8) * 2.0**-24)
    assert ((out >= 0) & (out < 1)).all()
    selected = mx.array([128, 5, 0, 1, 5])
    np.testing.assert_array_equal(out[np.asarray(selected)], np.asarray(mlx.philox(0, lanes[selected], episodes[selected])))
    assert (out != np.asarray(mlx.philox(0, lanes, episodes, 7))).any()
    with pytest.raises(ValueError, match='uint32'):
        mlx.philox(-1, lanes, episodes)
    with pytest.raises(ValueError, match='uint32'):
        mlx.philox(0, lanes, episodes[:-1])


def test_one_shot_mlx_readout_shutdown():
    # Releasing the last reference to a temporary MLX DLPack import inside
    # Metal's completion handler used to abort CPython during teardown.
    import subprocess
    import sys

    subprocess.run([sys.executable, '-c', """
import mujoco as mj
from brazen import mlx
from brazen.gpu_sim import RigidSim

m = mj.MjModel.from_xml_string('<mujoco><worldbody><body><joint/><geom size=".1"/><site/></body></worldbody></mujoco>')
sim = RigidSim(m, 3, 0)
sim.set_state([0], [0], [])
sim.step()
print(mlx.ContactWrench(sim, 0)())
"""], check=True)
