"""Scenes of the benchmark against MuJoCo and their recorded MuJoCo states (scenes/ at the repo root).

Every scene is a self-contained MJCF model, and every state is a full MuJoCo state recorded at a
control-step boundary of a real episode (peg insertion from the board, a pick-and-place episode,
a standing and a trotting quadruped): qpos, qvel, ctrl, mocap, qacc_warmstart, eq_active, and the
model parameters the episode changed at run time (actuator gain and bias, dof frictionloss,
jnt_limited). One control step of physics (`substeps`) from these states is the unit of work both
simulators run."""
from dataclasses import dataclass, field
from pathlib import Path

import mujoco as mj
import numpy as np

ROOT = Path(__file__).resolve().parents[1] / 'scenes'
PARAMS = ('frictionloss', 'jnt_limited', 'gain', 'bias')

# name: (model dir, states file, focus body, control period s, RigidSim limits)
SCENES = {
    'nist_round_8_board': ('nist_round_8', 'bench_board.npz', 'part_round_8', 1 / 25, dict(max_con=64, max_rows=256, work_per_env=384)),
    'pickplace_panda': ('pickplace_panda', 'bench.npz', 'part', 0.02, dict(max_con=64, max_rows=256)),
    'go2_stand': ('go2', 'bench_stand.npz', 'base', 0.02, dict(max_con=48, max_rows=192)),
    'go2_trot': ('go2', 'bench_trot.npz', 'base', 0.02, dict(max_con=48, max_rows=192)),
}


@dataclass
class Scene:
    name: str
    model: object        # MjModel
    focus: int           # body at the env-local origin of our step (the manipulated part, the robot base)
    substeps: int        # physics steps per control step
    sim_kwargs: dict     # RigidSim limits
    states: dict = field(default_factory=dict)   # state fields + PARAMS, one row per state


def build_scene(name):
    """Model, focus body, substeps, RigidSim limits and recorded states of scene `name`."""
    if name not in SCENES:
        raise ValueError(f'unknown scene {name}; known: {", ".join(SCENES)}')
    folder, states, focus, period, kw = SCENES[name]
    m = mj.MjModel.from_xml_path(str(ROOT / folder / 'model.xml'))
    z = np.load(ROOT / folder / states)
    return Scene(name, m, m.body(focus).id, round(period / m.opt.timestep), kw, {k: z[k] for k in z.files})


def model_for(m, states, i):
    """The model with state i's run-time parameters (copies; shared by equal parameter sets)."""
    mm = mj.MjModel.__copy__(m)
    mm.dof_frictionloss[:] = states['frictionloss'][i]
    mm.jnt_limited[:] = states['jnt_limited'][i]
    mm.actuator_gainprm[:, 0] = states['gain'][i]
    mm.actuator_biasprm[:, :3] = states['bias'][i]
    return mm


def param_groups(states):
    """Index of each state's run-time parameter set, and one representative state per set."""
    keys = [b''.join(np.ascontiguousarray(states[k][i]).tobytes() for k in PARAMS) for i in range(len(states['qpos']))]
    first, group = {}, []
    for i, key in enumerate(keys):
        group.append(first.setdefault(key, len(first)))
    group = np.array(group)
    return group, np.array([int(np.flatnonzero(group == g)[0]) for g in range(len(first))])
