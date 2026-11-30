"""Workloads shared by every engine of the head-to-head: MJCF, step count, start states, sizes.

Imports only mujoco and numpy, so it loads in each engine's venv (MuJoCo 3.10.0 for
mujoco-mac-metal, 4.0.1 elsewhere). Every engine gets the same MJCF; the only per-engine
change is how "no contacts" is expressed (`contact_off`), which leaves the dynamics identical,
and every such rewrite is recorded in the result."""
from pathlib import Path

import mujoco as mj
import numpy as np

H2H = Path(__file__).resolve().parent
SCENES = H2H.parents[1] / 'scenes'
MODELS = H2H / 'models'

SMALL = (1024, 4096, 16384)
LARGE = (131072, 524288)

# name: model, physics steps per timed run, sizes, start states, focus body (Brazen), RigidSim limits
WORKLOADS = {
    # Brazen limits sized to the model (3 sibling candidate pairs, no contact occurs; overflow raises)
    'pendulum': dict(xml=MODELS / 'pendulum.xml', steps=200, sizes=SMALL + LARGE, init='pendulum',
                     sim_kw=dict(max_con=4, max_rows=16, work_per_env=16)),
    'cartpole': dict(xml=MODELS / 'cartpole.xml', steps=200, sizes=SMALL + LARGE, init='cartpole'),
    'humanoid': dict(xml=MODELS / 'humanoid.xml', steps=50, sizes=SMALL + (65536,), init='qpos0'),
    'go2_stand': dict(xml=SCENES / 'go2/model.xml', states=SCENES / 'go2/bench_stand.npz', steps=5, sizes=SMALL,
                      focus='base', sim_kw=dict(max_con=48, max_rows=192)),
    'go2_trot': dict(xml=SCENES / 'go2/model.xml', states=SCENES / 'go2/bench_trot.npz', steps=5, sizes=SMALL,
                     focus='base', sim_kw=dict(max_con=48, max_rows=192)),
    'pickplace_panda': dict(xml=SCENES / 'pickplace_panda/model.xml', states=SCENES / 'pickplace_panda/bench.npz',
                            steps=20, sizes=SMALL, focus='part', sim_kw=dict(max_con=64, max_rows=256)),
    # Go2 trotting with the integrator and cone the MLX and mujoco-mac-metal engines implement
    # (Euler, pyramidal): the same recorded states, no warmstart, 20 steps with ctrl held.
    'go2_trot_euler_pyr': dict(xml=SCENES / 'go2/model.xml', states=SCENES / 'go2/bench_trot.npz', steps=20,
                               sizes=SMALL, focus='base', sim_kw=dict(max_con=48, max_rows=192),
                               variant=dict(integrator='mjINT_EULER', cone='mjCONE_PYRAMIDAL'), warm=False),
}
N_REF = 64   # envs compared against MuJoCo C


def load(name):
    """(model, start states as dict of (S, ...) arrays) of workload `name`; the model carries the
    recorded run-time parameters (one parameter set per shipped scene, checked)."""
    w = WORKLOADS[name]
    m = mj.MjModel.from_xml_path(str(w['xml']))
    for k, v in w.get('variant', {}).items():
        setattr(m.opt, k, getattr(getattr(mj, 'mjtIntegrator' if k == 'integrator' else 'mjtCone'), v))
    if 'states' in w:
        z = np.load(w['states'])
        st = {k: z[k] for k in z.files}
        for k in ('frictionloss', 'jnt_limited', 'gain', 'bias'):
            if not np.all(st[k] == st[k][:1]):
                raise ValueError(f'{name}: run-time parameter {k} varies across states')
        m.dof_frictionloss[:] = st['frictionloss'][0]
        m.jnt_limited[:] = st['jnt_limited'][0]
        m.actuator_gainprm[:, 0] = st['gain'][0]
        m.actuator_biasprm[:, :3] = st['bias'][0]
        s = dict(qpos=st['qpos'], qvel=st['qvel'], ctrl=st['ctrl'], mocap_pos=st['mocap_pos'],
                 mocap_quat=st['mocap_quat'], eq_active=st['eq_active'],
                 warm=st['qacc_warmstart'] if w.get('warm', True) else np.zeros_like(st['qacc_warmstart']))
        return m, s
    qpos, qvel = m.qpos0.copy()[None], np.zeros((1, m.nv))
    if w['init'] == 'pendulum':     # mujoco-mac-metal's benchmark start
        qvel[0, 0] = 10
    elif w['init'] == 'cartpole':
        qpos[0, 1] = 0.2
    return m, dict(qpos=qpos, qvel=qvel, ctrl=np.zeros((1, m.nu)), mocap_pos=np.zeros((1, 0, 3)),
                   mocap_quat=np.zeros((1, 0, 4)), eq_active=np.zeros((1, m.neq), np.uint8), warm=np.zeros((1, m.nv)))


def tile(states, n):
    """The start states repeated to n envs."""
    idx = np.arange(n) % len(states['qpos'])
    return {k: v[idx] for k, v in states.items()}


def contact_off(m, how):
    """Express "no contacts" the way an engine accepts it; returns the rewrites made. None
    changes the dynamics (checked against MuJoCo C by the agreement column).
    how='enable' (Brazen, which rejects non-default physics flags and cannot build a model with
    no candidate geom pair): clear the contact-disable flag and keep the geoms collidable; valid
    only where no contact occurs (pendulum: none in 200 steps, MuJoCo qpos bit-identical), and
    costs Brazen a collision pass the others skip. Also clears the energy flag (diagnostics only).
    how='contype' (MLX fork, which rejects the contact-disable flag): zero every geom's
    contype/conaffinity instead. how='flag' (mujoco-mac-metal, whose contact-free profiles require
    the flag): set it when no geom can collide."""
    done = []
    contact = int(mj.mjtDisableBit.mjDSBL_CONTACT)
    energy = int(mj.mjtEnableBit.mjENBL_ENERGY)
    if how in ('enable', 'contype') and m.opt.disableflags & contact:
        if how == 'contype':
            m.geom_contype[:] = 0
            m.geom_conaffinity[:] = 0
        m.opt.disableflags &= ~contact
        done.append('contact-disable flag cleared' + (', geoms contype/conaffinity 0' if how == 'contype'
                                                      else ', geoms left collidable (no contact occurs)'))
    if how == 'enable' and m.opt.enableflags & energy:
        m.opt.enableflags &= ~energy
        done.append('energy flag cleared (diagnostic only)')
    if how == 'flag' and not m.opt.disableflags & contact and not np.any(m.geom_contype | m.geom_conaffinity):
        m.opt.disableflags |= contact
        done.append('geom contype/conaffinity 0 -> contact-disable flag')
    return done


def options(m):
    """The options that decide what work a step is."""
    o = m.opt
    return dict(timestep=float(o.timestep), integrator=mj.mjtIntegrator(o.integrator).name,
                cone=mj.mjtCone(o.cone).name, solver=mj.mjtSolver(o.solver).name, iterations=int(o.iterations),
                ls_iterations=int(o.ls_iterations), tolerance=float(o.tolerance), nq=int(m.nq), nv=int(m.nv),
                nu=int(m.nu), ngeom=int(m.ngeom), disableflags=int(o.disableflags), enableflags=int(o.enableflags))
