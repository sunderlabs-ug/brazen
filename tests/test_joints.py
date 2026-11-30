"""Bodies with several joints and ball joints (tests/data/joints/, scenes/humanoid/): the exported
link trees reproduce MuJoCo in float64 at random states, and the Metal step follows MuJoCo C on
short rollouts, tightly without contacts (ball cone limits, springs, tendon limits) and loosely
with them (float32 impacts). wide.xml has 42 dofs, past the one-dof-per-SIMD-lane fast path."""
from pathlib import Path

import mujoco as mj
import numpy as np
import pytest

pytest.importorskip('mujoco')
from brazen.gpu_sim import RigidSim  # noqa: E402
from test_export import check_scene, random_state  # noqa: E402

HERE = Path(__file__).resolve().parent
MODELS = {'multi_hinge': HERE / 'data/joints/multi_hinge.xml', 'ball_chain': HERE / 'data/joints/ball_chain.xml',
          'humanoid': HERE.parent / 'scenes/humanoid/model.xml', 'wide': HERE / 'data/joints/wide.xml'}


@pytest.mark.parametrize('name', MODELS)
def test_export_matches_mujoco(name):
    m = mj.MjModel.from_xml_path(str(MODELS[name]))
    check_scene(m, mj.MjData(m), name, states=5)


def _rollout_errors(m, n_env, steps, seed=1):
    d, rng = mj.MjData(m), np.random.default_rng(seed)
    starts = []
    for _ in range(n_env):
        random_state(m, d, rng)
        if m.jnt_type[0] == mj.mjtJoint.mjJNT_FREE:
            d.qpos[2] = abs(d.qpos[2]) + 0.6   # start above the floor
        d.qvel[:] *= 0.3
        starts.append((d.qpos.copy(), d.qvel.copy(), d.ctrl.copy()))
    Q, V, C = (np.array(x) for x in zip(*starts))
    sim = RigidSim(m, n_env, focus_body=1)
    sim.set_state(Q.astype(np.float32), V.astype(np.float32), C.astype(np.float32))
    sim.step(steps)
    gpu = np.asarray(sim.qpos, np.float64)
    errs = []
    for e in range(n_env):
        mj.mj_resetData(m, d)
        d.qpos[:], d.qvel[:], d.ctrl[:] = Q[e], V[e], C[e]
        mj.mj_step(m, d, steps)
        errs.append(np.abs(gpu[e] - d.qpos).max())
    return np.array(errs)


@pytest.mark.parametrize('name', MODELS)
def test_metal_step_without_contacts(name):
    m = mj.MjModel.from_xml_path(str(MODELS[name]))
    m.geom_contype[:], m.geom_conaffinity[:] = 0, 0
    errs = _rollout_errors(m, 16, 100)
    assert errs.max() < 1e-4, errs


@pytest.mark.parametrize('name', MODELS)
def test_metal_step_with_contacts(name):
    m = mj.MjModel.from_xml_path(str(MODELS[name]))
    errs = _rollout_errors(m, 16, 100)
    assert np.median(errs) < 1e-4 and errs.max() < 5e-2, errs


def test_metal_step_tendon_limit():
    m = mj.MjModel.from_xml_path(str(MODELS['multi_hinge']))
    m.geom_contype[:], m.geom_conaffinity[:] = 0, 0
    m.tendon_range[0] = 0.15, 0.6   # random states start below the lower limit
    d = mj.MjData(m)
    random_state(m, d, np.random.default_rng(1))
    assert (d.efc_type[:d.nefc] == mj.mjtConstraint.mjCNSTR_LIMIT_TENDON).any()
    errs = _rollout_errors(m, 16, 100)
    assert errs.max() < 1e-4, errs
