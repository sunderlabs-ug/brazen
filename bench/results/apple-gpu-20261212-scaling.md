# Apple GPU scaling, 12 December 2026

Brazen led all ten three-engine comparisons on pendulum and cartpole.
On humanoid, Brazen led batched MLX at all three sizes that completed
with default engine settings. At 65,536 environments, a separate comparison
with cooperative MLX measured an 8.7% lead for Brazen.

We tested Brazen `7f769ff` with harness `4016891` on one Apple M4 Max
(14 CPU cores, 32 GPU cores, 36 GB, AC power, macOS 27.2.1). All rates
below are **million environment physics steps per second**. Higher is faster.

## Standard sweep

The [raw results](apple-gpu-20261212-scaling.json) include individual wall
times, peak load, model settings, engine adjustments and failures. MPS is
mujoco-mac-metal 0.4.0. Batched MLX is the lucidrains MuJoCo Warp fork
0.0.7 with MLX 0.32.5. We used the [pinned environments](../h2h/setup_engines.sh).

| Model | Environments | Brazen | MPS | Batched MLX | Brazen / MLX |
|---|---:|---:|---:|---:|---:|
| Pendulum | 1,024 | 84.24 | 5.37 | 42.88 | 1.96× |
| Pendulum | 4,096 | 564.24 | 18.78 | 93.21 | 6.05× |
| Pendulum | 16,384 | 1,062.44 | 44.26 | 131.25 | 8.09× |
| Pendulum | 131,072 | 1,287.52 | 41.29 | 311.56 | 4.13× |
| Pendulum | 524,288 | 1,358.56 | 40.94 | 365.24 | 3.72× |
| Cartpole | 1,024 | 501.91 | 5.47 | 50.11 | 10.02× |
| Cartpole | 4,096 | 806.04 | 21.58 | 128.97 | 6.25× |
| Cartpole | 16,384 | 2,651.85 | 63.99 | 182.18 | 14.56× |
| Cartpole | 131,072 | 4,944.99 | 87.23 | 950.53 | 5.20× |
| Cartpole | 524,288 | 5,423.45 | 89.53 | 1,145.83 | 4.73× |
| Humanoid | 1,024 | 6.53 | Unsupported | 4.97 | 1.31× |
| Humanoid | 4,096 | 7.58 | Unsupported | 6.18 | 1.23× |
| Humanoid | 16,384 | 8.24 | Unsupported | 7.38 | 1.12× |
| Humanoid | 65,536 | 8.29 | Unsupported | Compile error | — |

Each row uses the same model, fixed controls and one initial state repeated
across the batch. Pendulum and cartpole run 200 contact-free Euler steps.
Humanoid runs 50 Euler steps with pyramidal friction. Each engine runs in a
separate process. We divide total environment steps by the median wall time
of seven trials after two warmups. Submission and synchronization count.
Initialization, compilation, resets and reference checks are outside the timer.
All 37 sets of timings passed the one-minute load threshold of 6.
Short trials varied. For example, at 16,384 environments Brazen's cartpole
trials ranged from 0.82 to 4.11 ms with a median of 1.24 ms.

The two GPU solvers use their own float32 stopping rules. On humanoid,
Brazen allows up to 50 Newton updates and 20 line search iterations.
MLX uses the model's caps of 10 and 20. The Brazen profile measured
1.02 Newton updates per step on average. These limits stayed fixed
throughout the optimization passes.

The first 64 environments were checked against MuJoCo C 4.0.1. Brazen's
maximum absolute final position errors were 1.44e-6 for pendulum, 1.14e-5
for cartpole and 4.77e-7 for humanoid. All measured final positions were
finite. At 1,024 environments Brazen matched reference contact counts at
every traced step. The MLX humanoid contact diagnostic failed during Metal
compilation, so its contact counts and overflow status remain unverified.

MPS rejected humanoid at 1,024 environments and the harness skipped its
larger sizes. MLX switches away from the cooperative solver above 16,384
by default. At 65,536 its Metal compiler reported
`XPC_ERROR_CONNECTION_INTERRUPTED`. We exclude that failure from comparisons.

## Alternating humanoid rollouts

The [paired trials](apple-gpu-20261212-cooperative.json) use a separate
process for each engine. Both stay resident. They run one at a time and
swap order every pair. After two warmup pairs we measure ten pairs per
size. We check every environment's final positions after every rollout.
MLX uses `coop_max_worlds=nworld` and the harness verifies that its
cooperative solver is active. Only the largest batch crosses the default
cutoff. All four comparisons passed the load check.

| Environments | Brazen | Cooperative MLX | Brazen lead | Faster pairs |
|---|---:|---:|---:|---:|
| 1,024 | 6.139 | 4.792 | 28.1% | 10/10 |
| 4,096 | 7.425 | 6.038 | 23.0% | 10/10 |
| 16,384 | 7.963 | 7.181 | 10.9% | 10/10 |
| 65,536 | 8.196 | 7.541 | 8.7% | 10/10 |

## What changed

The [intermediate data](apple-gpu-20261212-planar.json) retain the earlier
five-trial sweep in `previous_large_batches`. At 131,072 environments,
[the previous solver](apple-gpu-20261212-fused.md) ran pendulum at 184.55
against 314.54 for MLX. At 524,288 it ran at 184.53 against 372.45.
Projecting planar dynamics onto the three components that contribute to
joint motion raised those rates to 1,303.02 and 1,374.79 in `7046d12`.

On that intermediate build, separate runs at 65,536 humanoids were nearly
tied at 7.671 for Brazen and 7.673 for cooperative MLX. The final build
tiles collision work, specializes contact frames by dimension and skips
identity rotations. See the [implementation notes](../PERFORMANCE.md#planar-dynamics-for-small-contact-free-models).

At 16,384 humanoids the median isolated dispatch times were 0.911 ms for
kinematics and smooth dynamics, 0.093 ms for collision and 0.941 ms for the
constraint solve and integration. In the batched profile, median wall time
was 99.314 ms for 50 steps. The median difference between wall time and GPU
timestamps was 0.706 ms. This includes submission, waiting and status checks.
GPU timestamps cannot establish hardware saturation. Single-step control,
diverse starting states, policy training and other chips can give different
results.

## Regression checks

A separate run with 65 humanoids, including randomized velocities and
controls, matched Brazen `fa14815` at each of 50 steps on state, contact
counts and acceleration. The final state also matched after one control
interval on all four recorded scenes at 4,096 environments. Both builds
recorded solves that stopped before passing the gradient test on insertion
(274 of 327,680) and pick and place (12 of 81,920). Neither Go2 scene
recorded any. These checks cover agreement with the earlier build.

## Reproduction

Activate the Brazen environment on Apple silicon and run from the repository root.

```sh
bench/h2h/setup_engines.sh output/h2h/engines
python bench/h2h/paired_humanoid.py --venvs output/h2h/engines --out output/scaling/paired.json
python bench/h2h/run_all.py --venvs output/h2h/engines --engines brazen mmm luc:fused \
  --workloads pendulum cartpole humanoid --repeats 7 --cooldown 20 --min-free-pct 35 \
  --out output/scaling/standard/results.json
python bench/h2h/report.py output/scaling/standard/results.json
python bench/h2h/profile_brazen.py > output/scaling/profile.json
```
