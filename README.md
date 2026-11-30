# Brazen

**MuJoCo-compatible contact dynamics on Apple Metal.** Brazen steps thousands of copies of one
MuJoCo model at once on an Apple-silicon GPU: same MJCF, same solver, same contacts. Debug and
iterate on your MuJoCo workload on a Mac at the batch sizes you train with, then take the same
model to MuJoCo or MuJoCo Warp on your cluster.

Brazen is not affiliated with or endorsed by Google DeepMind. MuJoCo is a trademark of Google LLC.

- **Ported, not approximated.** Collision, constraint assembly, the Newton solver and the
  integrator follow MuJoCo 4.0.1 (and MuJoCo Warp for heightfields). Every Metal kernel has a
  float64 Python reference that is tested against MuJoCo C, and the float32 kernels are tested
  against that reference.
- **Same work as MuJoCo.** On every shipped scene Brazen finds the same contacts and builds
  the same constraint rows as MuJoCo 4.0.1 (table below).
- **Fast on a laptop.** {{ROUND8_RATE}} env-steps/s on a peg-in-hole insertion scene on one
  M4 Max, {{ROUND8_SPEEDUP}}× MuJoCo C on all 14 CPU cores of the same machine (`mujoco.rollout`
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

- Joints: free, hinge, slide (one joint per body), mocap bodies, joint springs and damping,
  armature, dof friction loss, joint limits, gravity compensation on bodies.
- Constraints: CONNECT and JOINT equalities, fixed tendons (actuated; no tendon limits, springs
  or friction), joint limits, friction loss, contacts.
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
does not approximate them. Not supported: ball joints, several joints per body, spatial tendons,
tendon limits/springs/friction, actuator dynamics or activation, non-fixed gain, the CG and PGS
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

One Apple M4 Max (14 CPU cores, 40 GPU cores, 36 GB), AC power, idle machine. Unit of work:
one control step of physics from the recorded states, tiled to N environments. Throughput is
env-steps/s = envs × physics steps / median wall time of 5 runs after a warm-up.
MuJoCo 4.0.1 C runs through both `mujoco.rollout` and `mujoco.batch` with a sweep of 1–14
threads; the table uses the faster path and thread count. Brazen runs every substep of the
control step in one command buffer; wall time includes submit and wait.

| Scene | Physics steps | MuJoCo C, 1 thread | MuJoCo C, best | Brazen, 16,384 envs | Speedup |
|---|---|---|---|---|---|
| NIST board, round peg insertion | 80 × 0.5 ms | {{R8_MJ1}} | {{R8_MJBEST}} | {{R8_OURS}} | {{R8_X}} |
| Pick and place | 20 × 1 ms | {{PP_MJ1}} | {{PP_MJBEST}} | {{PP_OURS}} | {{PP_X}} |
| Go2 standing | 5 × 4 ms | {{GS_MJ1}} | {{GS_MJBEST}} | {{GS_OURS}} | {{GS_X}} |
| Go2 trotting | 5 × 4 ms | {{GT_MJ1}} | {{GT_MJBEST}} | {{GT_OURS}} | {{GT_X}} |

Reproduce:

```sh
python bench/bench_vs_mujoco.py --out result.json --envs 1024 4096 16384
python bench/table.py result.json
```

The GPU needs a few thousand environments to fill; below about 1,000 MuJoCo on all CPU cores
is the faster choice. Where each stage of a step spends its time, and how close it runs to
this Mac's measured memory and FP32 roofs, is in [`bench/PERFORMANCE.md`](bench/PERFORMANCE.md).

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
