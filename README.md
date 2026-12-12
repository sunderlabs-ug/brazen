# Brazen

**Batched rigid-body and contact dynamics on Apple Metal.** Brazen steps thousands of copies of one
MuJoCo model at once on an Apple silicon GPU. Kinematics, collision, constraint solving and
integration run on the GPU. `RigidSim.run(n)` submits multiple physics steps in one command buffer.
Brazen reads standard MJCF through MuJoCo and implements the model features listed below.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/sunderlabs-ug/brazen/refs/heads/main/docs/figures/throughput-dark.png">
  <img alt="Brazen at 16,384 environments against MuJoCo 4.0.1 on 14 CPU threads: 4.0x on NIST peg insertion, 2.6x pick and place, 1.7x Go2 standing, 2.9x Go2 trotting" src="https://raw.githubusercontent.com/sunderlabs-ug/brazen/refs/heads/main/docs/figures/throughput-light.png">
</picture>

Brazen is not affiliated with or endorsed by Google DeepMind. MuJoCo is a trademark of Google LLC.

- **MuJoCo 4.0.1 reference.** Collision, constraint assembly, Newton and integration follow
  selected MuJoCo 4.0.1 paths. Tests compare Metal, CPU references and MuJoCo C.
- **Measured agreement.** Mean contact and constraint row counts closely match MuJoCo 4.0.1
  on the four release benchmarks. The agreement section reports position error and limits.
- **Fast on a laptop.** 1.86 M env-steps/s on a peg-in-hole insertion scene on one
  M4 Max, 4.0× MuJoCo C on all 14 CPU cores of the same machine (`mujoco.rollout`
  or `mujoco.batch`, whichever is faster).
- **[Apple GPU comparison](#apple-gpu-comparison).** On the M4 Max, Brazen led MPS
  and batched MLX at all five tested batch sizes on pendulum and cartpole.
  Brazen also won all 40 paired humanoid trials against cooperative MLX.
- **Stable contact order.** Brazen sorts contact candidates per environment before constraint
  assembly. Repeated steps from identical state are tested on the same hardware.

## Install

On macOS 15 or later with Apple silicon, Python 3.11–3.13, and the Xcode command-line tools
(`clang++`). Install from the public source checkout:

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

For throughput with fixed controls, use `sim.run(n)` and check `sim.status` afterwards.
`sim.step(n)` synchronizes after each step so it can raise on the first failure.
On small contact-free Euler models, `run` and `brazen.mlx.run` can advance multiple
steps per GPU thread. Each environment still has its own state and controls.

More in [`examples/`](examples):

| Script | What it shows |
|---|---|
| `quickstart.py` | the snippet above, checked against MuJoCo C |
| `compare_with_mujoco.py` | recorded Go2 states, one control step in Brazen and MuJoCo: qpos and contact agreement |
| `policy_loop.py` | a closed control loop: ctrl from Python every 20 ms, physics substeps in one command buffer |

### Running an MLX policy with Brazen

Install the optional MLX dependency with `uv pip install -e '.[mlx]'`. For an initialized
`RigidSim` with actuators:

```python
from brazen import mlx as brazen_mlx

qpos, qvel = brazen_mlx.state_view(sim)
ctrl = policy(qpos, qvel)           # MLX float32 array shaped (n_env, nu)
brazen_mlx.run(sim, ctrl, steps=4)   # holds ctrl fixed for four physics steps
```

The position and velocity views share Brazen's Metal allocation through
[Metal DLPack](https://ml-explore.github.io/mlx/build/html/usage/numpy.html). Keep the views
across control steps. They reflect subsequent writes to the simulator. Finish any MLX work
that reads them before changing the simulator state. Evaluate a copy if you need a snapshot.
The policy output is evaluated before Brazen reads it. One GPU dispatch writes controls into
the strided simulator state and the physics dispatches follow in the same command buffer.
Check `sim.status` for failed environments, as with `RigidSim.run`.

## What is supported

In a 30 November 2026 scan of 72 [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie)
model directories, 54 passed the export and 50-step state checks, with final maximum absolute
qpos error at or below 1e-4. Sixteen were blocked by model features, Stretch 3 diverged,
and one model had zero degrees of freedom. This was a short test from one initial state per
model (`bench/menagerie_coverage.py`).

- Joints: free, ball, hinge, slide, several joints per body, mocap bodies, joint springs and
  damping, armature, dof friction loss, joint limits (cone limits on ball joints), gravity
  compensation on bodies. At most 64 dofs per model. Up to 32 dofs each dof has a SIMD lane and
  Newton builds the Hessian in registers and can factor it in four-column blocks.
  Past 32 it is built in device memory, which runs several times slower per step (Unitree G1, 35 dofs: 0.36 M env-steps/s at 4,096 envs, against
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

The exporter rejects many unsupported model features with `ValueError`. Not supported:
models over 64 dofs, actuators on free or ball joints,
spatial tendons, tendon springs/friction, actuator dynamics or activation, non-fixed gain, the CG and PGS
solvers, RK4 and implicit integrators, fluid forces, flex, plugins, explicit `<pair>` contacts,
sensors (not computed), and non-default physics flags except for disabling contacts or disabling implicit
damping in Euler. Tendon `actuatorfrcrange` is not supported. Candidate pairs of geom types without a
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

On Go2 and pick and place, the 99th percentile of the maximum absolute qpos difference per
state is below 4e-5 after one control step. On insertion it is about 2e-4. The insertion
scene is sensitive to small changes around impact. The harness also reports first-step velocity
error, the maximum across the timed batch, and a MuJoCo-only perturbation control.

## Benchmarks

### Apple GPU comparison

Brazen beat both ports on pendulum and cartpole at all five tested sizes
from 1,024 to 524,288 environments. On humanoid, Brazen led batched MLX at
every size both engines completed. MPS rejected the model.

The [12 December 2026 sweep](bench/results/apple-gpu-20261212-scaling.md) used Brazen
`7f769ff` on an M4 Max. Rates are **million environment steps/s** at 16,384 environments.

| Model | Brazen | mujoco-mac-metal (MPS) | MuJoCo Warp fork (batched MLX) | Brazen max absolute qpos error |
|---|---:|---:|---:|---:|
| Pendulum | **1,062.44** | 44.26 | 131.25 | 1.44e-6 |
| Cartpole | **2,651.85** | 63.99 | 182.18 | 1.14e-5 |
| Humanoid | **8.24** | Unsupported | 7.38 | 4.77e-7 |

Each engine ran [seven timed trials](bench/results/apple-gpu-20261212-scaling.json) after two warmups.
Rates use median wall time including synchronization. Each batch repeated one initial
state with fixed controls. Pendulum and cartpole ran 200 steps without contacts. Humanoid
ran 50 with contacts. We checked final positions against MuJoCo C 4.0.1 for the first 64
environments. All timings in the table passed the load check.

Brazen won [40 of 40 alternating humanoid pairs](bench/results/apple-gpu-20261212-cooperative.json).
At 65,536 environments, Brazen led cooperative MLX by 8.7%. The default MLX solver failed
to compile at that size. MLX’s separate contact diagnostic also failed to compile.

### Humanoid kernel improvements

On the same M4 Max, Brazen `99a98dd` improved [paired throughput](bench/results/apple-gpu-20261212-kernels.md)
over `b4a341f` by **6.7%** on the [synchronized squat](bench/PERFORMANCE.md#synchronized-humanoid)
and **2.9%** on standing. The squat changes controls and waits for the GPU at each of
1,000 steps. Standing waits once per 50 steps. Both builds produced identical final
states. At 8,192 squat environments, simulation scratch fell from 238.84 to **133.88 MiB** (44% less).

### Contact workloads against MuJoCo C

One Apple M4 Max (14 CPU cores, 32 GPU cores, 36 GB), AC power, 30 November 2026.
The [raw results](bench/results/bench-20261130.json) record the load around each measurement. Unit of work:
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
python bench/profile_stages.py nist_round_8_board pickplace_panda go2_stand go2_trot --out profile.json
python bench/figures.py result.json profile.json docs/figures   # needs matplotlib
```

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/sunderlabs-ug/brazen/refs/heads/main/docs/figures/scaling-dark.png">
  <img alt="Throughput against batch size: Brazen rises from 1k to 16k environments, MuJoCo stays flat" src="https://raw.githubusercontent.com/sunderlabs-ug/brazen/refs/heads/main/docs/figures/scaling-light.png">
</picture>

The GPU needs a few thousand environments to fill. At 1,024 envs Brazen is 1.1–1.9× MuJoCo
on all cores; below that, MuJoCo on the CPU can be the faster choice.

### CPU against GPU

The comparison is against the fastest way to run MuJoCo on the same Mac. MuJoCo's GPU paths,
MJX (JAX) and MuJoCo Warp, target NVIDIA GPUs and TPUs and have no supported Apple GPU
backend, so on a Mac MuJoCo runs on the CPU. These numbers do not compare Brazen with
MuJoCo Warp or MJX on an NVIDIA GPU; we have not run that comparison.

### Where a step goes

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/sunderlabs-ug/brazen/refs/heads/main/docs/figures/stages-dark.png">
  <img alt="GPU time per physics step by stage: the constraint setup and Newton solve stages dominate" src="https://raw.githubusercontent.com/sunderlabs-ug/brazen/refs/heads/main/docs/figures/stages-light.png">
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

See the [Apple GPU benchmarks](#apple-gpu-comparison) for the comparison with MPS
and batched MLX. The [technical report](docs/technical-report.tex) describes the earlier build. To cite
Brazen, see [`CITATION.cff`](https://github.com/sunderlabs-ug/brazen/blob/main/CITATION.cff).

## Roadmap

- Extend **one environment per SIMD lane** beyond small contact-free models. Contact
  workloads still use a SIMD group per environment for the solver.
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
