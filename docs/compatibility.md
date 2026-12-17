# Using your own MuJoCo model

Start with a short rollout. Load the MJCF file with MuJoCo and pass the compiled
`MjModel` to [`RigidSim`](../src/brazen/gpu_sim.py) as in the
[quickstart](../README.md#quickstart). The simulator compiles Metal kernels for
that model. It has no CPU fallback.

The [exporter](../src/brazen/export.py) raises `ValueError` for many unsupported
features. **A successful export alone doesn't establish collision coverage.**
The general collision pass skips geometry pairs it can't handle. For an ordinary
scene, check the candidate pairs before you step the model.

```python
for a, b in sim.sc.unported:
    print(a, model.geom(a).name, b, model.geom(b).name)
```

These are MuJoCo geometry IDs. If a pair matters to the task, verify that a
separate pass handles it. For example, a configured heightfield uses its own
kernel. Otherwise Brazen will miss that contact.

## Model limits

| Feature | Supported |
|---|---|
| Size | 1 to 128 degrees of freedom (`model.nv`). Above 32, the mass and implicit solves use tree elimination. The contact Hessian remains dense in device memory. |
| Joints | Free, ball, hinge and slide joints, multiple joints per body, mocap bodies, joint limits, linear springs and damping, armature, friction loss and body gravity compensation. |
| Constraints | Body-to-body connect equalities, joint equalities, joint limits, contacts and fixed tendons with limits. |
| Actuators | Hinge joints, slide joints and fixed tendons with fixed gain and affine or zero bias. Includes force ranges and optional [force limits](../src/brazen/force_limits.py). |
| Solver | Newton with line search, elliptic or pyramidal friction cones, contact impedance, margin, gap and the noslip pass. |
| Integration | Euler and implicitfast. |

The exporter rejects RK4, implicit, CG, PGS, fluid forces, flex, plugins, spatial
tendons, tendon springs or friction, actuator dynamics and non-fixed gains. It also
rejects free-joint stiffness, nonlinear springs and dampers, and tendon
`actuatorfrcrange`. Use the default physics flags. You can disable contacts or
disable implicit damping with Euler. Brazen doesn't compute sensors or support
explicit MJCF `<pair>` entries.

## Collision coverage

The [collision pass](../src/brazen/collision/scene.py) tests the following pairs.
The order of the two shapes doesn't matter.

| Shape | Partners, excluding pairs already listed |
|---|---|
| Plane | Sphere, capsule, cylinder, box, mesh |
| Sphere | Sphere, capsule, cylinder, box, mesh |
| Capsule | Capsule, cylinder, box, mesh |
| Cylinder | Cylinder, box, mesh |
| Box | Box, mesh |
| Convex mesh | Convex mesh |
| World heightfield | Sphere and capsule, with an [HFieldGrid](../tests/test_hfield.py) |

Ellipsoid contacts are unsupported. For convex mesh contacts, the kernel requires
polygon data and allows up to 48 polygons at a vertex and 150 vertices per polygon.
Rounding can change which points survive when several sets of contacts cover the
same area on a flat face.

For an aligned pair of boxes moving by translation, `swept_pair` enables a swept
test with elliptic contacts and zero margin and gap. The first box must be fixed
or attached to a mocap body and the second must be free. Threaded parts can use
[screw chains](../src/brazen/screw_params.py).

## State and controls

For a batch of `n` environments, `set_state` takes positions of shape
`(n, model.nq)`, velocities of shape `(n, model.nv)` and controls of shape
`(n, model.nu)`. Supply mocap positions and quaternions if the model has mocap
bodies. To reset only selected environments, pass their indices as `envs` and
supply rows in that order.

Each environment can have its own warm start, actuator gain and bias, applied forces
and torques, active equalities, friction loss and joint limit switches. You can also
configure pair friction, a payload, link masses and centres of mass, and armature.
The [recorded scene runner](../bench/metal_side.py) shows how to restore a batch.

## Diagnosing a rollout

Both `sim.run(n)` and `sim.step(n)` return elapsed GPU milliseconds. With `run`,
check `sim.status` before using the results. A failed environment stops advancing
until `set_state` resets it. Other environments continue.

| Status | Meaning |
|---|---|
| 0 | No step failure recorded |
| 1 | Constraint rows exceeded `max_rows` |
| 2 | Newton Hessian was not positive definite |
| 3 | Implicit matrix was not positive definite |
| 4 | Mass matrix was not positive definite |
| 5 | Contacts exceeded `max_con` |

Both methods can raise if a shared collision work list overflows. The exception
reports the capacity and the number of entries. For a work list overflow, increase
`work_per_env` when you construct the simulator.

Check `sim.unconverged` separately. It counts Newton solves in each environment
that stopped before passing the gradient test since the last reset. A zero status
alone doesn't guarantee convergence.

For a new task, compare positions and contact counts against MuJoCo C from the
same states. The [Go2 example](../examples/compare_with_mujoco.py) checks one
control interval. Repeat the check over the time horizon your controller uses.
The [Menagerie scan](../bench/results/menagerie-20261130.json) covers only 50 steps
from one initial state per model. The November 2026 scan didn't record the
Menagerie revision.
