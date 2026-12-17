"""Exercise trial resets and contact traces with recorded states and the Metal solver."""
import sys
from pathlib import Path

import mujoco as mj
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'bench'))
from bench_vs_mujoco import agreement  # noqa: E402
from metal_side import MetalBatch  # noqa: E402
from scenes import build_scene  # noqa: E402


@pytest.mark.parametrize('failed_trial', [0, 1])
def test_overflow_before_last_trial_is_rejected(failed_trial):
    scene = build_scene('go2_stand')
    scene.sim_kwargs = dict(scene.sim_kwargs, max_con=1)
    scene.substeps = 1

    class Landing(MetalBatch):
        resets = 0

        def reset(self):
            super().reset()
            if self.resets != failed_trial:
                self.sim.qpos[:, 2] += 1  # clear of the floor except on the trial under test
            self.resets += 1

    batch = Landing(scene, 2)
    with pytest.raises(RuntimeError, match=r'failed .*status \[5\]'):
        batch.time(2)
    assert batch.resets == failed_trial + 1
    batch.reset()
    batch.sim.step()
    assert not batch.sim.status.any()


def test_trial_counts_survive_reset():
    scene = build_scene('go2_trot')
    scene.model.opt.iterations = 1
    scene.sim_kwargs = dict(scene.sim_kwargs, model_iterations=True)
    batch = MetalBatch(scene, 8)
    wall, gpu, counts, _ = batch.time(2)
    batch.reset()
    assert len(wall) == len(gpu) == len(counts['trials']) == 2
    assert counts['warmup']['solves'] == 8 * scene.substeps
    assert counts['solves'] == 16 * scene.substeps
    assert counts['unconverged_solves'] == sum(t['unconverged_solves'] for t in counts['trials']) > 0
    assert counts['failed_envs'] == 0


def test_pyramidal_trace_uses_collision_counts_and_aligns_steps():
    scene = build_scene('go2_trot')
    scene.model.opt.cone = mj.mjtCone.mjCONE_PYRAMIDAL
    batch = MetalBatch(scene, 12)
    ours = batch.reference()
    assert not batch.sim.stats[:, 2].any()
    assert ours['ncon'].any()
    ref = dict(ours, nefc=ours['nrows'].T.ravel(), ncon=ours['ncon'].T.flatten())
    assert not np.array_equal(ref['ncon'], ours['ncon'].ravel())
    qvel = scene.states['qvel'][batch.idx]
    assert agreement(ref, ours, qvel)['contact_count_disagreements'] == 0
    ref['ncon'][3] += 1
    result = agreement(ref, ours, qvel)
    assert result['contact_count_disagreements'] == 1
    assert result['contact_count_comparisons'] == result['work']['ours']['solves'] == 12 * scene.substeps
