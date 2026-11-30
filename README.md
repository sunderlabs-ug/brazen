# Brazen

**MuJoCo-compatible contact dynamics on Apple Metal.** Brazen steps thousands of copies of one
MuJoCo model at once on an Apple-silicon GPU: same MJCF, same solver, same contacts. Debug and
train on a Mac at the batch sizes you would otherwise rent a GPU for. Physics, collision and
the solver all run on the GPU, and a control step is one command buffer. Your model stays plain
MJCF, so it also runs unchanged in MuJoCo and MuJoCo Warp.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/throughput-dark.png">
  <img alt="Brazen at 16,384 environments against MuJoCo 4.0.1 on 14 CPU threads: 4.0x on NIST peg insertion, 2.6x pick and place, 1.7x Go2 standing, 2.9x Go2 trotting" src="docs/figures/throughput-light.png">
</picture>

Brazen is not affiliated with or endorsed by Google DeepMind. MuJoCo is a trademark of Google LLC.

- **Ported, not approximated.** Collision, constraint assembly, the Newton solver and the
  integrator follow MuJoCo 4.0.1 (and MuJoCo Warp for heightfields). Every Metal kernel has a
  float64 Python reference that is tested against MuJoCo C, and the float32 kernels are tested
  against that reference.
- **Same work as MuJoCo.** On every shipped scene Brazen finds the same contacts and builds
  the same constraint rows as MuJoCo 4.0.1 (table below).
- **Fast on a laptop.** 1.86 M env-steps/s on a peg-in-hole insertion scene on one
  M4 Max, 4.0× MuJoCo C on all 14 CPU cores of the same machine (`mujoco.rollout`
  or `mujoco.batch`, whichever is faster).
- **Deterministic.** Contacts are sorted per environment, so a step repeats bit for bit.

## Install

macOS on Apple silicon, Xcode command-line tools (`clang++`), Python 3.11 or newer.

```sh
git clone https://github.com/sunderlabs-ug/brazen && cd brazen
uv venv && uv pip install -e '.[test]'
```

Brazen pins `mujoco-core==4.0.1`, the release it was ported from and is tested against.

## Quickstart

```python
import mujoco
import numpy as np
from brazen.gpu_sim import RigidSim

m = mujoco.MjModel.from_xml_string("""
<mujoco><option timestep="0.002" integrator="implicitfast" cone="elliptic"/>
  <worldbody><geom type="plane" size="1 1 0.1"/>
    <body name="box" pos="0 0 0.3" euler="20 10 0"><freejoint/><geom type="box" size="0.05 0.05 0.05"/></body>
  </worldbody></mujoco>""")
n = 4096
sim = RigidSim(m, n_env=n, focus_body=m.body("box").id)
sim.set_state(np.tile(m.qpos0, (n, 1)), np.zeros((n, m.nv)), np.zeros((n, m.nu)))
sim.step(500)                      # raises if any env fails (e.g. contact overflow)
print(sim.qpos[:4, :3])            # zero-copy view of every env's qpos
```

`focus_body` sets the env-local origin of collision and constraint geometry, so float32 keeps
sub-micron resolution where contacts happen. Pick the manipulated part or the robot base.

More in [`examples/`](examples):

| Script | What it shows |
|---|---|
| `quickstart.py` | the snippet above, checked against MuJoCo C |
| `compare_with_mujoco.py` | recorded Go2 states, one control step in Brazen and MuJoCo: qpos and contact agreement |
| `policy_loop.py` | a closed control loop: ctrl from Python every 20 ms, physics substeps in one command buffer |

## What is supported

54 of the 72 models in [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) run
within 1e-4 of MuJoCo C over 50 steps from their keyframe; 16 use a feature listed under What is
not supported, and Stretch 3's mesh-mesh contacts pick other points than MuJoCo's
(`bench/menagerie_coverage.py`, 30 November 2026).

- Joints: free, ball, hinge, slide, several joints per body, mocap bodies, joint springs and
  damping, armature, dof friction loss, joint limits (cone limits on ball joints), gravity
  compensation on bodies. At most 64 dofs per model. Up to 32 dofs each dof has a SIMD lane and
  Newton's Hessian stays in registers; past 32 it is built in device memory, which runs
  several times slower per step (Unitree G1, 35 dofs: 0.36 M env-steps/s at 4,096 envs, against
  1.1 M for the 29-dof Booster T1).
- Constraints: CONNECT and JOINT equalities, fixed tendons (actuated, with limits; no springs or
  friction), joint limits, friction loss, contacts.
- Actuators: fixed gain with affine or no bias, on joints or fixed tendons; `forcerange`; per-env
  gain and bias; optional joint-angle force envelopes and differential-pair limits
  (`force_limits.py`).
- Solver: MuJoCo's Newton solver and its line search, elliptic or pyramidal friction cones,
  condim as in MuJoCo, `impratio`, solref/solimp/solmix, margin and gap, MuJoCo's noslip
  post-pass. Integrators: implicitfast (with MuJoCo 4's gyroscopic solve for standalone free
  bodies) and Euler.
- Collision (narrowphase ported from MuJoCo C):
  - closed form: plane with sphere, capsule, box, cylinder and mesh; sphere-sphere,
    sphere-capsule, sphere-cylinder, sphere-box, capsule-capsule, capsule-box, box-box;
  - native CCD (GJK + EPA with MuJoCo 4's multi-contact: up to 4 contacts between flat faces of
    boxes, meshes and cylinder caps, 2 along a capsule or cylinder side): sphere-mesh,
    capsule-cylinder, capsule-mesh, cylinder-cylinder, cylinder-box, cylinder-mesh, box-mesh,
    mesh-mesh;
  - a world heightfield against spheres and capsules on the GPU (`hfield_gpu.py`, MuJoCo C or
    MuJoCo Warp semantics);
  - an optional swept test for one fast box pair (`swept_pair`).
- Per-env options: applied wrenches (`xfrc`), warmstart, equality activation, friction loss,
  joint-limit switches, pair friction, a point-mass payload, per-link mass and centre of mass.
- Screw-chain engagement for threaded parts (`screw_params.py`).

## What is not supported

Model features outside the list above raise `ValueError` at export, naming the feature; Brazen
does not approximate them. Not supported: models over 64 dofs, actuators on free or ball joints,
spatial tendons, tendon springs/friction, actuator dynamics or activation, non-fixed gain, the CG and PGS
solvers, RK4 and implicit integrators, fluid forces, flex, plugins, explicit `<pair>` contacts,
sensors (not computed), and non-default physics flags (MuJoCo 4 defaults: native CCD and multiccd
on, speculative contacts off). Tendon `actuatorfrcrange` is not supported. Candidate pairs of geom types without a
ported narrowphase (for example ellipsoids) are never scheduled; `SceneCollision.unported`
lists them. Results are float32: expect agreement with MuJoCo to float32 resolution, not bit
equality. Where MuJoCo prunes a regular polygon (a cylinder cap, a 24-gon mesh face) to its
largest quadrilateral, equal-area choices follow rounding, so the kept subset can differ. macOS with Metal is required; there is no CPU fallback for `RigidSim` (the CPU builds
in `gpu_cpu.py` and `cpu_sim.py` exist to test the kernels).

## Agreement with MuJoCo

`bench/bench_vs_mujoco.py` steps recorded MuJoCo states (full state at a control-step
boundary of a real episode, including warmstart and run-time model parameters) one control
step in Brazen and in MuJoCo C, and compares velocity change after one physics step, qpos
after the control step, and the work each side did. Contacts and constraint rows per physics
step, MuJoCo 4.0.1 against Brazen, 256 recorded states per scene:

| Scene | Contacts MuJoCo / Brazen | Rows MuJoCo / Brazen |
|---|---|---|
| NIST board, round peg insertion (Panda) | 5.813 / 5.815 | 22.48 / 22.49 |
| Pick and place (Panda, Robotiq 2F-85) | 5.588 / 5.588 | 33.49 / 33.49 |
| Go2 standing | 5.000 / 5.000 | 42.0 / 42.0 |
| Go2 trotting | 3.984 / 3.984 | 35.60 / 35.60 |

qpos after one control step agrees to about 4e-5 or better on the Go2 and pick-and-place
scenes. On the insertion scene the p99 is 2e-4: the peg's impact with the hole is sensitive,
and MuJoCo started from qpos shifted by 1e-8 moves as far from itself (the benchmark reports
both numbers side by side).

## Benchmarks

One Apple M4 Max (14 CPU cores, 32 GPU cores, 36 GB), AC power, 30 November 2026, no other compute jobs (the result file records the load average around every measurement). Unit of work:
one control step of physics from the recorded states, tiled to N environments. Throughput is
env-steps/s = envs × physics steps / median wall time of 5 runs after a warm-up.
MuJoCo 4.0.1 C runs through both `mujoco.rollout` and `mujoco.batch` with a sweep of 1–14
threads; the table uses the faster path and thread count. Brazen runs every substep of the
control step in one command buffer; wall time includes submit and wait.

| Scene | Physics steps | MuJoCo C, 1 thread | MuJoCo C, best | Brazen, 16,384 envs | Speedup |
|---|---|---|---|---|---|
| NIST board, round peg insertion | 80 × 0.5 ms | 49 k | 467 k (batch, 14 threads) | 1.86 M | 4.0× |
| Pick and place | 20 × 1 ms | 37 k | 410 k (batch, 14) | 1.05 M | 2.6× |
| Go2 standing | 5 × 4 ms | 103 k | 1.09 M (batch, 14) | 1.88 M | 1.7× |
| Go2 trotting | 5 × 4 ms | 31 k | 338 k (batch, 14) | 984 k | 2.9× |

Reproduce:

```sh
python bench/bench_vs_mujoco.py --out result.json --envs 1024 4096 16384
python bench/table.py result.json
python bench/versions.py result.json bench/results/history-20261016-mujoco310.json
python bench/profile_stages.py nist_round_8_board pickplace_panda go2_stand go2_trot --out profile.json
python bench/figures.py result.json profile.json docs/figures   # needs matplotlib
```

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/scaling-dark.png">
  <img alt="Throughput against batch size: Brazen rises from 1k to 16k environments, MuJoCo stays flat" src="docs/figures/scaling-light.png">
</picture>

The GPU needs a few thousand environments to fill. At 1,024 envs Brazen is 1.1–1.9× MuJoCo
on all cores; below that, MuJoCo on the CPU can be the faster choice.

### CPU against GPU

The comparison is against the fastest way to run MuJoCo on the same Mac. MuJoCo's GPU paths,
MJX (JAX) and MuJoCo Warp, target NVIDIA GPUs and TPUs and have no supported Apple GPU
backend, so on a Mac MuJoCo runs on the CPU. These numbers do not compare Brazen with
MuJoCo Warp or MJX on an NVIDIA GPU; we have not run that comparison.

### Speedup by version

Brazen 0.1.0 at 16,384 envs against each MuJoCo version and path, and against our own first
port (October 2026, MuJoCo 3.10 contact semantics, same Mac). MuJoCo 3.10 built about three
times as many contacts on the NIST board as 4.0.1 does, so the 3.10 column compares different
work. Produced by `bench/versions.py` from `bench/results/`.

| Scene | MuJoCo 4.0.1, 1 thread | MuJoCo 4.0.1 rollout, 14 threads | MuJoCo 4.0.1 batch, 14 threads | MuJoCo 3.10 rollout, 14 threads | Our October port | Contacts 4.0.1 / 3.10 |
|---|---|---|---|---|---|---|
| NIST board | 38× | 4.3× | 4.0× | 7.6× | 1.69× | 5.8 / 16.8 |
| Pick and place | 28× | 2.8× | 2.6× | 5.2× | 1.42× | 5.6 / 9.4 |
| Go2 standing | 18× | 1.8× | 1.7× | 2.3× | 1.59× | 5.0 / 5.0 |
| Go2 trotting | 32× | 3.0× | 2.9× | 4.0× | 1.33× | 4.0 / 4.0 |

### Where a step goes

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/stages-dark.png">
  <img alt="GPU time per physics step by stage: the constraint setup and Newton solve stages dominate" src="docs/figures/stages-light.png">
</picture>

Where each stage of a step spends its time, and how close it runs to
this Mac's measured memory and FP32 roofs, is in [`bench/PERFORMANCE.md`](bench/PERFORMANCE.md).

## Related projects

Other community efforts run MuJoCo-style physics on Apple GPUs. Each takes a different route:

- [mujoco-mac-metal](https://github.com/keeeeenw/mujoco-mac-metal): Metal shaders through
  PyTorch MPS against MuJoCo 3.10, with broad feature coverage (RK4 and implicit integrators,
  fluid forces, flex, sensors, muscles) as validated model subsets.
- [lucidrains/mujoco_warp](https://github.com/lucidrains/mujoco_warp): a MuJoCo Warp fork with
  an MLX engine (`mujoco_warp.mps`) and Nim CPU fast paths; Euler integration, pyramidal cones.
- [RobotFlow-Labs/Mujoco-mlx](https://github.com/RobotFlow-Labs/Mujoco-mlx): MJX with JAX
  replaced by MLX.
- [MuJoCo-MLX-Cpp](https://github.com/arghyasur1991/MuJoCo-MLX-Cpp): the pipeline in MLX C++.

Brazen's focus is MuJoCo 4.0.1 contact semantics on contact-rich robot scenes (mesh
collision, Newton with elliptic cones) and measured agreement with, and speed against,
MuJoCo C on the same machine.

## Roadmap

- **One environment per SIMD lane** for the small dense algebra (mass matrix, Cholesky,
  Newton direction) in structure-of-arrays layout. Today each environment is one 32-lane SIMD
  group running serial chains, and the solver kernels reach 1–2 % of FP32 peak; this is the
  largest remaining lever (`bench/PERFORMANCE.md`).
- Speculative contacts (MuJoCo 4's `speculative` flag).
- Ellipsoid collisions.
- The remaining MuJoCo physics flags and tendon features.
- Sensors.

## Tests

```sh
.venv/bin/python -m pytest
```

The tests compare against MuJoCo C on the scenes in `scenes/` and `tests/data/`.

## Commercial support

Brazen is built by [Sunderlabs](https://sunderlabs.com). We build custom environments for your
robot on this stack, port simulators and solvers to the hardware you run, and audit simulation
and training loops end to end.

## License

Apache License 2.0 (`LICENSE`). Parts are derived from MuJoCo and MuJoCo Warp; see `NOTICE`.
Robot models in `scenes/` and `tests/data/` carry their own licenses (see `scenes/README.md`).
