# Brazen

Brazen runs thousands of independent copies of one MuJoCo model on an Apple silicon Mac.
Each copy gets its own state and controls, so you can test different actions from the same
robot pose or replay a batch of recorded states. Python sets up the batch; Metal steps the physics.

**Alpha.** Brazen uses float32 and implements a [subset of MuJoCo 4.0.1](docs/compatibility.md).
Before using your own model, check `sim.sc.unported` for collision pairs Brazen skips.

[Run an example](#install) · [Benchmarks](#benchmarks) · [Reproduce](#reproduce-a-benchmark) · [Contributing](#contributing)

## Measured on an M4 Max

With 8,192 simulated humanoids and new controls at every step, Brazen reached
**4.28 million physics steps/s** at `99a98dd`: a **6.7% median paired gain**
over `b4a341f`, with identical final states. Both builds waited for the GPU at every
step. This is physics throughput, excluding policy inference and training.
[Paired benchmark and raw timings](bench/results/apple-gpu-20261212-kernels.md)

The contact-task comparison below uses recorded robot states and MuJoCo C as the
reference. **These timings are provisional:** other processes were using the CPU.
[Method, agreement checks and raw data](bench/results/contact-20261212.md)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/throughput-dark.png">
  <img src="docs/figures/throughput-light.png" alt="Provisional Brazen vs MuJoCo C rates in millions of environment steps per second. Peg insertion 2.39 vs 0.38, pick and place 1.08 vs 0.31, Go2 standing 3.02 vs 0.64 and trotting 1.60 vs 0.25.">
</picture>

## Install

Use an Apple silicon Mac with macOS 15 or later and the Xcode Command Line Tools.
Brazen supports Python 3.11–3.13. These commands use [uv](https://github.com/astral-sh/uv)
to build the Metal extension and install `mujoco-core==4.0.1`.

```sh
git clone https://github.com/sunderlabs-ug/brazen.git
cd brazen
uv venv --python 3.13
source .venv/bin/activate
uv pip install -e .
python examples/quickstart.py
```

The script drops a box onto a plane in 4,096 independent simulations. It prints
the final position of the first box and the largest difference from MuJoCo C
across the batch.

## Quickstart

Run this example from the repository root. It loads a [cartpole MJCF file](bench/h2h/models/cartpole.xml)
and tries 4,096 motor commands for 0.2 seconds each. Each row of the input arrays
belongs to one simulation.

```python
import mujoco
import numpy as np
from brazen.gpu_sim import RigidSim

model = mujoco.MjModel.from_xml_path("bench/h2h/models/cartpole.xml")
n = 4096
sim = RigidSim(model, n_env=n, focus_body=model.body("cart").id)

qpos = np.tile(model.qpos0, (n, 1))
qvel = np.zeros((n, model.nv))
ctrl = np.linspace(-1, 1, n).reshape(n, 1)
sim.set_state(qpos, qvel, ctrl)
sim.run(20)

if sim.status.any():
    raise RuntimeError(f"Failed environments: {np.flatnonzero(sim.status)}")
print(sim.qpos[[0, -1], 0])
```

You should see about `[-0.205, 0.205]` metres. The first cart moves left and the last
moves right. To change the commands, pass a new `(n, model.nu)` array to
`sim.set_ctrl(ctrl)` before the next call to `sim.run`.

| Task | Method |
|---|---|
| Hold controls fixed for several steps | `sim.run(steps)` submits one Metal command buffer and waits once. Check `sim.status` afterwards. |
| Find the first failing step | `sim.step(steps)` waits after each step and raises on failure. |
| Save a snapshot | `sim.qpos.copy()` and `sim.qvel.copy()` preserve the current values. The original arrays are live views. |
| Reset selected environments | `sim.set_state(qpos, qvel, ctrl, envs=ids)` takes one row per selected environment and clears its status. |

For a robot, set `focus_body` to the body ID of the base or the part being manipulated.
Brazen uses it as the local origin for contact calculations to keep float32 coordinates
small. See the [model guide](docs/compatibility.md) for collision checks, solver limits
and failure codes.

### MLX policies

Install the optional binding with `uv pip install -e '.[mlx]'`. For example, continue
the cartpole simulation with a braking command proportional to cart velocity.

```python
import mlx.core as mx
from brazen import mlx as brazen_mlx

positions, velocities = brazen_mlx.state_view(sim)
brake = mx.clip(-0.2 * velocities[:, :1], -1.0, 1.0)
brazen_mlx.run(sim, brake, steps=4)
if sim.status.any():
    raise RuntimeError(f"Failed environments: {np.flatnonzero(sim.status)}")
```

The MLX views share Metal memory with the simulator. Finish any reads before changing
the state. `brazen_mlx.run` evaluates the float32 controls before starting the physics
steps. You can reuse the views on the next policy call.

For batched training, `brazen_mlx.views(sim)` exposes the same last-substep
buffers as `sim.views()`. `status_view(sim)` exposes fatal error codes separately.
`site_pose(sim, site_id)` computes world poses on device. Instantiate
`ContactWrench(sim, site_id)` once, then call it after each step for the net
external contact force and torque on that subtree. The result excludes inertia
and gravity. Poses and contacts correspond to the start of the last substep.

Save an independent reset bank after `sim.set_state`. Keep a stable logical lane
ID and increment the episode counter only for rows that ended.

```python
bank = mx.array(sim.state.copy())
lanes = mx.arange(sim.n_env, dtype=mx.uint32)
episodes = mx.zeros_like(lanes)
# After a rollout, record any failures and evaluate terminal observations first.
done = brazen_mlx.status_view(sim) != 0
episodes = episodes + done.astype(mx.uint32)
draws = brazen_mlx.philox(17, lanes, episodes, stream=1)
indices = (draws[:, 0] * sim.n_env).astype(mx.uint32)
brazen_mlx.masked_reset(sim, done, bank[indices])
```

The reset restores full rigid state, clears status, solver counters, contacts and
dynamic scratch, and refreshes kinematics. Custom environment storage and the
policy's recurrent state need their own reset. Both `run` and `masked_reset`
wait for Metal completion. Their GPU timings exclude MLX preparation.

## How it works

A MuJoCo model defines the bodies, joints and collisions. Fill one row of state and
controls per environment. Metal then runs kinematics, collision detection, constraint
solving and integration. You can hold controls fixed for several steps or update
them between steps. The [MLX interface](#mlx-policies) can read the state from shared
Metal memory to choose the next controls.
[Metal implementation notes](bench/PERFORMANCE.md)

## Benchmarks

One **environment step** advances one copy of a model by one physics timestep.
For example, the Go2 controller acts every 20 ms while physics advances every 4 ms.
That gives five environment steps per action. The benchmarks exclude policy inference
and training.

### Robot contact tasks

We replayed [recorded states](scenes/README.md) for one control interval on an M4 Max
with 32 GPU cores, 14 CPU cores and 36 GB of memory. We compared Brazen with the
faster of `mujoco.rollout` and `mujoco.batch` at each batch size. Rates use median
wall time over five trials, including the wait for the GPU.

**The 12 December 2026 timings are provisional.** Other processes were using the CPU.
The one-minute load average ranged from 8.9 to 38.4, which can exaggerate the gap
between Brazen and MuJoCo C.

No environment reported a step failure. Peg insertion showed the largest differences
from MuJoCo C. After 80 physics steps, 58 of 16,384 environments differed by more
than 0.001 in at least one `qpos` entry.

[Results and accuracy checks](bench/results/contact-20261212.md) · [Raw timings](bench/results/contact-20261212.json) · [Reproduce the figures](bench/results/contact-20261212.md#reproduction)

<details>
<summary>How does batch size affect throughput?</summary>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/scaling-dark.png">
  <img src="docs/figures/scaling-light.png" alt="Provisional rates at 1,024, 4,096 and 16,384 environments. Brazen throughput rose with batch size on three tasks. Pick and place levelled off at 4,096.">
</picture>

</details>

<details>
<summary>Where does the GPU spend time?</summary>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/stages-dark.png">
  <img src="docs/figures/stages-light.png" alt="GPU time by stage. The Newton solve takes the most time in Go2 trotting. Integration and noslip take the most in pick and place.">
</picture>

We [timed each dispatch separately](bench/results/profile-20261212.json) on the first
physics step. The sum can differ from the time for a complete step.

</details>

### Apple GPU comparison

We ran Brazen `9cc48a4`, [mujoco-mac-metal](https://github.com/keeeeenw/mujoco-mac-metal)
and [the MLX port of MuJoCo Warp](https://github.com/lucidrains/mujoco_warp) on the same
M4 Max. Each supported model ran for seven trials with fixed controls. Rates are
**millions of environment steps per second** at 16,384 environments. These results
are provisional because system load exceeded the benchmark's threshold.

| Model | Brazen | mujoco-mac-metal (MPS) | MuJoCo Warp fork (MLX) |
|---|---:|---:|---:|
| Pendulum | 1,179.20 | 39.83 | 122.44 |
| Cartpole | 2,389.28 | 59.50 | 179.33 |
| Humanoid | 5.98 | Unsupported | 7.23 |

Humanoid was sensitive to timing. MLX led when we ran each engine separately.
When we alternated engines, Brazen led in all ten pairs at 16,384 environments
and 36 of 40 pairs across four sizes. See the [two runs and their limitations](bench/results/apple-gpu-20261212-refresh.md)
and the [earlier sweep under lower load](bench/results/apple-gpu-20261212-scaling.md).

### Changing controls every step

In a [separate test that passed the load check](bench/results/apple-gpu-20261212-kernels.md),
Brazen advanced 8,192 humanoids for 1,000 steps, changing controls and waiting for
the GPU at every step. Revision `99a98dd` ran **4.28 million environment steps/s**.
The median gain over `b4a341f` was 6.7% across seven pairs. Both revisions produced
identical final states.

[Metal implementation notes](bench/PERFORMANCE.md) · [Benchmark archive](bench/results/README.md)

## Reproduce a benchmark

After [installing Brazen](#install), replay the recorded contact states on an idle
Apple silicon Mac on AC power. The runner checks system load before measuring.

```sh
uv pip install -e '.[bench]'
mkdir -p output
bench/run_when_quiet.sh output/contact.json
```

[Full commands and figure regeneration](bench/results/contact-20261212.md#reproduction) ·
[Benchmark archive](bench/results/README.md)

## Contributing

[Open an issue](https://github.com/sunderlabs-ug/brazen/issues) with a small model that
reproduces the problem, your Mac chip, macOS version and what you expected MuJoCo to do.
For a code change, read [CONTRIBUTING.md](CONTRIBUTING.md) and run the tests on your Mac.

```sh
uv pip install -e '.[test,mlx]'
python -m pytest
```

## License and citation

[Sunderlabs](https://sunderlabs.com) maintains Brazen under the [Apache License 2.0](LICENSE).
See [NOTICE](NOTICE) for code derived from MuJoCo and MuJoCo Warp. The [robot models](scenes/README.md)
have their own licenses. If you use Brazen in research, cite [Brazen](CITATION.cff) and
the MuJoCo paper.

Brazen is independent of Google DeepMind. MuJoCo is a trademark of Google LLC.
