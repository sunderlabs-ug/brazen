# Fused Euler results, 12 December 2026

For the next build and larger batches, see the [scaling sweep](apple-gpu-20261212-scaling.md).

Brazen `ca615da` led all three models at 16,384 environments on one M4 Max.
Humanoid was the closest comparison. The [standard run](apple-gpu-20261212-fused.json)
gave Brazen an 8.3% lead over batched MLX. A separate alternating run measured
a 7.2% lead. MPS rejected the humanoid model.

## Standard comparison

Rates are millions of environment physics steps per second. Each engine ran
in a separate process. The rate divides total steps by median wall time over
seven trials after two warmups. Timing includes submission and synchronization.
It excludes model setup, shader compilation, resets and reference checks.

| Model | Brazen | MPS | Batched MLX | Brazen / MLX | Brazen max absolute qpos error |
|---|---:|---:|---:|---:|---:|
| Pendulum | 255.02 | 45.34 | 130.12 | 1.96× | 1.44e-6 |
| Cartpole | 1,065.58 | 66.13 | 176.60 | 6.03× | 1.14e-5 |
| Humanoid | 7.86 | Unsupported | 7.26 | 1.08× | 4.77e-7 |

The machine ran macOS 27.2.1 on AC power with 36 GB of memory. Each batch
repeated a single starting state with fixed controls. Pendulum and cartpole
ran 200 steps without contacts. Humanoid ran 50 with contacts. See the
[engine versions and model adjustments](apple-gpu-20261212.md#protocol).
The initial run crossed the one-minute load threshold of 6, so we repeated
the whole comparison. All timed repeats passed. Both runs are in the data.

The reference is MuJoCo C 4.0.1. The table covers the first 64 environments.
All final positions were finite. Brazen matched reference contact counts at
every step for 64 of 1,024 environments in separate traces. The separate MLX
humanoid diagnostic failed to compile on Metal when reading contact counts
or overflow. Its timed rollout and qpos checks succeeded. Its row overflow
and contact counts remain unverified.

## Alternating humanoid rollouts

The [paired trials](apple-gpu-20261212-paired.json) kept each engine resident
in its own process. Only one ran at a time. We reversed the order each pair,
warmed up for two pairs and measured ten. Each rollout checked final positions
across the entire batch. Maximum absolute error was 4.77e-7 for Brazen and
1.20e-7 for batched MLX. All three repeat measurements passed the load check.

| Environments | Brazen | Batched MLX | Brazen lead | Faster pairs |
|---|---:|---:|---:|---:|
| 1,024 | 6.168 | 4.897 | 25.9% | 10/10 |
| 4,096 | 7.305 | 6.203 | 17.8% | 10/10 |
| 16,384 | 7.865 | 7.334 | 7.2% | 10/10 |

System activity can change the ranking, even below the CPU load threshold.
On an [intermediate build](apple-gpu-20261212-intermediate.json) (`47c1f3d`),
two alternating sessions at 16,384 measured 4.29 vs 4.47 and 7.58 vs 7.34.
An earlier sequential probe measured 4.80 vs 7.23. The final build also
combined smooth dynamics with kinematics and removed a counter dispatch.
These measurements do not establish a lead under contention, on other chips
or during policy training.

## Where the time went

The [profile and within-session comparison](apple-gpu-20261212-profile.json)
are provisional because load reached 10.05. Alternating the
[previous build](apple-gpu-20261212-solver.md) and this one at 16,384
environments gave 5.54 and 7.86 million steps/s. The updated build was
faster in 10/10 pairs and produced identical final states and contact counts.

The three isolated dispatches took 0.928 ms for kinematics and smooth dynamics,
0.123 ms for primitive collision and 0.974 ms for constraint assembly, Newton
and integration. The 50-step rollout spent a median 0.74 ms outside the GPU
timestamps. The profile measures elapsed time and cannot establish chip
saturation. See the [implementation notes](../PERFORMANCE.md#fused-euler-contact-step-12-december-2026).

A separate 65-environment humanoid rollout with randomized controls and
initial velocities matched the original Brazen build exactly on state,
contact counts and acceleration at every step. Four recorded scenes also
matched after one control interval. Solver limits and tolerances are unchanged.

## Reproduction

Use benchmark revision `858e41a` for the original three paired sizes.
The [newer harness](apple-gpu-20261212-scaling.md) adds a fourth size.
From an active Brazen environment on Apple silicon, run the following.

```sh
bench/h2h/setup_engines.sh output/h2h/engines
python bench/h2h/paired_humanoid.py --venvs output/h2h/engines --out output/fused/paired.json
python bench/h2h/run_all.py --venvs output/h2h/engines --engines brazen mmm luc:fused \
  --workloads humanoid pendulum cartpole --sizes 16384 --repeats 7 \
  --cooldown 15 --min-free-pct 25 --out output/fused/results.json
python bench/h2h/profile_brazen.py > output/fused/profile.json
```
