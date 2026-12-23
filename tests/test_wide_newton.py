"""Newton past 32 dofs (native/rs_wide.metal) against MuJoCo C on legged trees whose limbs touch the
floor and each other: contacts between branches add entries to the Hessian that the tree lacks."""
import mujoco as mj
import numpy as np
import pytest

from brazen.gpu_sim import RigidSim


def creature(cone, limbs, joints, condim=3):
    """A floating torso with limbs of hinges, alternating axes, capsule links that can all collide."""
    def limb(k):
        a = .55 * k   # a fan, so that neighbours touch
        xml = ''
        for j in reversed(range(joints)):
            pos = f'{.12 * np.cos(a):.4f} {.12 * np.sin(a):.4f} {.03 * (k % 2)}' if j == 0 else '.09 0 0'
            turn = f'euler="0 0 {np.degrees(a):.2f}"' if j == 0 else ''
            xml = (f'<body pos="{pos}" {turn}><joint axis="{"0 1 0" if j % 2 else "0 0 1"}" damping=".2" armature=".01" '
                   f'range="-70 70" frictionloss="{.05 * (j == 1)}"/><geom type="capsule" size=".025" fromto="0 0 0 .09 0 0"/>{xml}</body>')
        return xml
    return mj.MjModel.from_xml_string(f'''<mujoco><option cone="{cone}" integrator="implicitfast" timestep=".002" impratio="2"/>
      <default><geom condim="{condim}" friction=".7 .02 .002" density="600"/></default>
      <worldbody><geom type="plane" size="5 5 .1"/>
        <body pos="0 0 .2"><freejoint/><geom type="sphere" size=".08"/>{''.join(limb(k) for k in range(limbs))}</body>
      </worldbody></mujoco>''')


@pytest.mark.parametrize('cone,condim,limbs,joints', [('pyramidal', 3, 4, 8), ('elliptic', 3, 4, 8), ('elliptic', 6, 4, 8),
                                                      ('elliptic', 4, 5, 13), ('pyramidal', 3, 5, 13)])
def test_step_with_limb_contacts_matches_mujoco(cone, condim, limbs, joints):
    m = creature(cone, limbs, joints, condim)
    assert m.nv == 6 + limbs * joints > 32
    m.opt.tolerance = 1e-12
    d, rng = mj.MjData(m), np.random.default_rng(3)
    states, crossed = [], 0
    while len(states) < 48:
        mj.mj_resetData(m, d)
        d.qpos[2] = .12
        d.qpos[7:] = rng.uniform(-1.1, 1.1, m.nq - 7)
        d.qvel[:] = rng.normal(0, .5, m.nv)
        mj.mj_step(m, d, nstep=60)
        if any(c.dist < -.04 for c in d.contact[:d.ncon]):   # nearly crossing axes: the normal is rounding noise
            continue
        states.append((d.qpos.copy(), d.qvel.copy(), d.qacc_warmstart.copy()))
        crossed += any(m.geom_bodyid[c.geom1] and m.geom_bodyid[c.geom2] for c in d.contact[:d.ncon])
    assert crossed >= 12   # states with a contact between two links
    sim = RigidSim(m, len(states), 1, max_con=96, max_rows=384)
    q, v, warm = (np.array(x) for x in zip(*states))
    sim.set_state(q, v, np.zeros((len(states), 0)), warm=warm)
    sim.step()
    assert sim.stats[:, 0].max() >= 3 and not sim.unconverged.any()
    errs = []
    for i, (qi, vi, wi) in enumerate(states):
        mj.mj_resetData(m, d)
        d.qpos[:], d.qvel[:], d.qacc_warmstart[:] = qi, vi, wi
        mj.mj_step(m, d)
        if sim.views()['ncontacts'][i] != d.ncon:   # a contact at the edge of detection in float32
            continue
        errs.append(np.abs(sim.qvel[i] - d.qvel).max() / max(1.0, np.abs(d.qvel).max()))
    assert len(errs) >= 40
    assert np.median(errs) < 2e-5 and max(errs) < 2e-3
