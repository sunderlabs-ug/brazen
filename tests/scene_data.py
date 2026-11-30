"""Self-contained scenes for the tests: MJCF models and recorded MuJoCo states in scenes/ and
tests/data/ (see scenes/README.md for their provenance)."""
from pathlib import Path

import mujoco as mj
import numpy as np

SCENES = Path(__file__).resolve().parents[1] / 'scenes'
DATA = Path(__file__).resolve().parent / 'data'
FOCUS = {'nist_round_8': 'part_round_8', 'pickplace_panda': 'part', 'go2': 'base'}


def model(name):
    """(MjModel, MjData, focus body id) of scenes/<name>."""
    m = mj.MjModel.from_xml_path(str(SCENES / name / 'model.xml'))
    return m, mj.MjData(m), m.body(FOCUS[name]).id


def states(name, file):
    return np.load(SCENES / name / file)


def data_model(*parts):
    return mj.MjModel.from_xml_path(str(DATA.joinpath(*parts) / 'model.xml'))


def compile_with_memory(name, megabytes):
    """scenes/<name> compiled with a larger arena (e.g. for all candidate pairs touching at once)."""
    spec = mj.MjSpec.from_file(str(SCENES / name / 'model.xml'))
    spec.memory = megabytes << 20
    return spec.compile()


EPISODES = {'pickplace_panda': 'episode_7001.npz', 'nist_round_8': 'episode_in_hand.npz'}


def episode(name):
    """(states, MjModel, MjData, focus body) of the scene's recorded episode (qpos, mocap)."""
    m, d, focus = model(name)
    return states(name, EPISODES[name]), m, d, focus
