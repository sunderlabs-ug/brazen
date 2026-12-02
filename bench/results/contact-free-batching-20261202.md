## Contact-free batch experiment

This branch batches several physics steps in one Metal dispatch for undamped Euler models
with at most four degrees of freedom and no candidate contacts. When a step has no active
constraint rows, it uses the unconstrained acceleration directly and skips the second
factorization for the velocity update. Joint limits and friction rows use the full solver.

M4 Max, 2 December 2026. Each run used 200 physics steps, two warm-ups and seven timed
trials. The rates below are million environment physics steps/s. The Brazen column is
the median of two separate run medians bracketing the comparison engines. One-minute
load ranged from 4.8 to 5.7 during the runs. All engines used float32 and the same MJCF dynamics.
Brazen and MLX batched the physics steps. The MLX step-wise column evaluated after each step.

| Workload | Envs | Brazen branch ↑ | MPS ↑ | MLX step-wise ↑ | MLX batched ↑ |
|---|---:|---:|---:|---:|---:|
| pendulum | 1,024 | 31.39 | 5.69 | 7.38 | **41.69** |
| pendulum | 4,096 | 41.11 | 19.86 | 25.94 | **96.99** |
| pendulum | 16,384 | 44.81 | 45.21 | 64.64 | **130.10** |
| cartpole | 1,024 | **59.62** | 5.82 | 7.67 | 54.16 |
| cartpole | 4,096 | 72.93 | 22.66 | 28.70 | **117.92** |
| cartpole | 16,384 | 76.32 | 66.70 | 77.08 | **177.19** |

Brazen's maximum final qpos error against MuJoCo C remained 1.44e-6 for pendulum
and 1.14e-5 for cartpole. At 1,024 environments Brazen led the batched MLX path on
cartpole. At 16,384 environments Brazen led MPS on cartpole, while the two were within
1% on pendulum. The fastest MLX path led both large batches.

[Raw trial records](contact-free-batching-20261202.json). The engine versions are pinned
in `bench/h2h/setup_engines.sh`. Use `bench/h2h/run_all.py` with
`--workloads pendulum cartpole --sizes 1024 4096 16384 --repeats 7 --engines brazen mmm luc luc:fused`
to repeat the workloads. The recorded experiment interleaved entry points across each size.
