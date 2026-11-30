# Brazen

MuJoCo-compatible contact dynamics on Apple Metal; not affiliated with or endorsed by Google
DeepMind. MuJoCo is a trademark of Google LLC.

Brazen steps thousands of copies of one MuJoCo model in parallel on an Apple-silicon GPU. You
load a scene with MuJoCo's own MJCF parser; Brazen exports the compiled `MjModel` and runs
kinematics, collision, constraint assembly, the Newton solver and integration in float32 Metal
kernels, one SIMD group per environment, many steps per command buffer.

Collision and solver code are ports of MuJoCo 4.0.1 (and, for heightfields and one GJK
variant, MuJoCo Warp). Every kernel has a float64 Python reference that is tested against
MuJoCo C, and the float32 kernels are tested against that reference.

## Install

Needs macOS on Apple silicon, Xcode command-line tools (`clang++`), and Python 3.11 or newer.

```sh
git clone <this repo> brazen && cd brazen
uv venv && uv pip install -e '.[test]'
```

Brazen pins `mujoco-core==4.0.1`, the version it was ported from and validated against.

## Example

```python
import mujoco
import numpy as np
from brazen.gpu_sim import RigidSim

m = mujoco.MjModel.from_xml_string("""
<mujoco><option timestep="0.002" integrator="implicitfast" cone="elliptic"/>
  <worldbody><geom type="plane" size="1 1 0.1"/>
    <body name="box" pos="0 0 0.3"><freejoint/><geom type="box" size="0.05 0.05 0.05"/></body>
  </worldbody></mujoco>""")
n = 4096
sim = RigidSim(m, n_env=n, focus_body=m.body("box").id)
sim.set_state(np.tile(m.qpos0, (n, 1)), np.zeros((n, m.nv)), np.zeros((n, m.nu)))
sim.step(500)                      # raises if any env fails (e.g. contact overflow)
print(sim.qpos[:4, :3])            # zero-copy view of every env's qpos
```

`focus_body` sets the env-local origin used for collision and constraint geometry, so float32
keeps sub-micron resolution near the interaction. Pick the body where contacts happen (the
manipulated part, a robot base).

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

## Tests

```sh
.venv/bin/python -m pytest
```

The tests compare against MuJoCo C on the scenes in `scenes/` and `tests/data/`.

## Benchmarks

TODO: numbers follow after clean re-runs. The harness is in `bench/`:

```sh
python bench/bench_vs_mujoco.py --out result.json --envs 1024 4096 16384
python bench/table.py result.json
```

It times one control step of physics from recorded MuJoCo states (`scenes/`) in Brazen and in
MuJoCo's threaded C rollout on the same Mac, and records per-step agreement between the two.

## License

Apache License 2.0 (`LICENSE`). Parts are derived from MuJoCo and MuJoCo Warp; see `NOTICE`.
Robot models in `scenes/` and `tests/data/` carry their own licenses (see `scenes/README.md`).
