# Brazen solver update, 12 December 2026

For later measurements, see the [fused Euler comparison](apple-gpu-20261212-fused.md).

## Recheck below the load threshold

Brazen `f3c6e70` led on pendulum and cartpole. Batched MLX led on humanoid.
All eight timed runs passed the one-minute load threshold of 6. The maximum
observed load was 5.97. MPS rejected the humanoid model.

| Model | Brazen | MPS | Batched MLX | Brazen max absolute qpos error |
|---|---:|---:|---:|---:|
| Pendulum | 241.82 | 41.58 | 120.83 | 1.44e-6 |
| Cartpole | 1,138.34 | 60.20 | 167.78 | 1.14e-5 |
| Humanoid | 4.54 | Unsupported | 6.81 | 4.77e-7 |

Rates are millions of environment physics steps per second. The
[recheck data](apple-gpu-20261212-recheck.json) contain the seven trials per
engine, after two warmups. The [first build](apple-gpu-20261212.md) was
`9f2e2ed`. We used the same models, pinned engines and fixed controls.
Each batch repeated a single starting state. Timings include synchronization
and exclude resets. The free-memory check required 25% free before each run.

```sh
python bench/h2h/run_all.py --venvs output/h2h/engines --engines brazen mmm luc:fused \
  --workloads humanoid pendulum cartpole --sizes 16384 --repeats 7 \
  --cooldown 15 --min-free-pct 25 --out output/recheck/results.json
```

## Earlier measurements under contention

**All timings below are provisional.** Other jobs kept the M4 Max above the
load threshold during this earlier session. Compare results within each
experiment. The recheck above supersedes the earlier three-engine comparison.

### Same inputs, alternating builds

Each pair ran the [earlier build](apple-gpu-20261212.md) and the solver
update in alternating order. We warmed up each build twice and recorded ten
pairs. Rates are millions of environment physics steps per second, calculated
from median wall time including synchronization. The last column counts pairs
in which the solver update finished first.

| Workload | Environments | Earlier build | Solver update | Change | Faster pairs |
|---|---:|---:|---:|---:|---:|
| Humanoid | 16,384 | 1.804 | 2.638 | +46.2% | 10/10 |
| Humanoid | 4,096 | 1.498 | 2.096 | +39.9% | 10/10 |
| Cartpole | 16,384 | 589.56 | 661.68 | +12.2% | 9/10 |
| Pendulum | 16,384 | 137.43 | 134.96 | −1.8% | 5/10 |

Both builds produced identical final state arrays and contact counts across
the full batches checked. Pendulum showed no consistent advantage. Humanoid
scratch fell from 95,436 to 61,132 bytes per environment. At 16,384 environments
the smaller scratch and collision work buffers saved 703.25 MiB.

### Same Mac, three engines

The standard comparison ran seven timed trials per engine in separate processes
at 16,384 environments. The one-minute load reached 72.8–82.2 across timed
runs. Rates are millions of environment physics steps per second. The two
smaller models ran 200 fixed-control steps each. Humanoid ran 50. Each
benchmark repeats one starting state across the batch.

| Workload | Brazen | MPS | Batched MLX | Brazen max absolute qpos error |
|---|---:|---:|---:|---:|
| Pendulum | 161.35 | 14.22 | 32.75 | 1.44e-6 |
| Cartpole | 704.18 | 16.40 | 12.65 | 1.14e-5 |
| Humanoid | 2.65 | Unsupported | 3.96 | 4.77e-7 |

A second humanoid comparison kept both engines resident in separate processes.
The workers ran one at a time, alternating the order for ten pairs after two
warmups each. Batched MLX led all ten pairs, **3.89 versus 2.87 million steps
per second**. Brazen needs 35.7% higher throughput to tie that median. The
load was 132–139 in this comparison.

The reference is MuJoCo C 4.0.1. All measured final positions were finite.
The table reports errors over the first 64 environments. Brazen matched
reference contact counts at each step for 64 of 1,024 environments traced
separately. The randomized humanoid comparison matched the original Brazen
state, contact count and acceleration at every step. Four recorded robot
and manipulation scenes also matched the original final state after one
control interval. Solver tolerances and iteration limits are unchanged.

### Where the time goes

In a separate profile, the median paired difference between elapsed time and
GPU timestamps was 0.59 ms for a full 50-step rollout. GPU times varied from
313 to 1,083 ms. The two slowest isolated kernels were dynamics and row
preparation (2.93 ms) and Newton (1.87 ms) per physics step. The simulated
humanoid averaged 8 contacts, 32 rows and 1.02 Newton iterations.

The same session measured 205 GB/s for streaming copies and 6.50 TFLOP/s for
independent FP32 multiply-adds. The counting build estimated 140,442 scalar
operations per environment step outside collision. At that multiply-add rate
the arithmetic alone would take about 17.7 ms per rollout. This calculation
omits data movement, dependencies, branches and the different costs of
operations. GPU timestamps include stalls and contention. These results
identify where to optimize next and leave hardware saturation unverified.

See the [trial data](apple-gpu-20261212-solver.json) for all wall times,
the [engineering notes](../PERFORMANCE.md) for profiling and the
[earlier comparison](apple-gpu-20261212.md) for engine versions and setup.
The standard comparison used the command below. The shorter cooldown and
lower free-memory threshold allowed measurements under load. The harness
still marked every timed result provisional.

```sh
python bench/h2h/run_all.py --venvs output/h2h/engines --engines brazen mmm luc:fused \
  --workloads pendulum cartpole humanoid --sizes 16384 --repeats 7 \
  --cooldown 1 --min-free-pct 25 --out output/solver/results.json
```
