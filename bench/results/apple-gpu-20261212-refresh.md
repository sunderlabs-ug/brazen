# Apple GPU comparison on Brazen `9cc48a4`

On 12 December 2026 we repeated the three-model comparison at 16,384
environments and the alternating humanoid trials at four batch sizes.
**All timings are provisional.** The one-minute load average exceeded the
harness limit of 6 in both runs. The [earlier sweep](apple-gpu-20261212-scaling.md)
passed the load check on Brazen `7f769ff`.

We used an Apple M4 Max on AC power with 14 CPU cores, 32 GPU cores, 36 GB
of memory and macOS 27.2.1. The [pinned environments](../h2h/setup_engines.sh)
use mujoco-mac-metal 0.4.0 with PyTorch MPS and MuJoCo 3.10.0, and the
lucidrains MuJoCo Warp fork 0.0.7 with MLX 0.32.5 and MuJoCo 4.0.1.
Brazen and the CPU reference use MuJoCo 4.0.1.

## Separate runs at 16,384 environments

Rates are millions of environment physics steps per second. Each engine
ran seven trials after two warmups in its own process. We repeated one
initial state across the batch and held controls fixed. Pendulum and
cartpole ran 200 contact-free Euler steps. Humanoid ran 50 Euler steps
with contacts and pyramidal friction. The timer includes submission and
synchronization. It excludes compilation, resets and reference checks.

| Model | Brazen | MPS | Batched MLX | Max absolute Brazen qpos error |
|---|---:|---:|---:|---:|
| Pendulum | 1,179.20 | 39.83 | 122.44 | 1.44e-6 |
| Cartpole | 2,389.28 | 59.50 | 179.33 | 1.14e-5 |
| Humanoid | 5.98 | Unsupported | 7.23 | 4.77e-7 |

The [raw results](apple-gpu-20261212-refresh.json) include engine settings,
model adjustments, the MPS rejection and all wall times. Load ranged from
12.2 to 14.4 during timing. All measured final positions were finite.
We compared the first 64 environments with MuJoCo C. This run didn't trace
contact counts. Each engine uses its own solver stopping rules.

Humanoid was sensitive to when we measured it. Brazen's seven trials went
from 113.46 to 189.88 ms, slowing on every trial. MLX ran later and took
112.47 to 114.17 ms. We repeated the comparison with the engines taking
turns to reduce the effect of changes in system activity.

## Alternating humanoid trials

Both processes stayed resident. After two warmup pairs we ran ten timed
pairs per size, switching which engine started each pair. The table uses
each engine's median wall time. Load ranged from 10.9 to 12.0. We selected
the cooperative MLX solver for every batch, raising its default limit for
65,536 environments. At 16,384 the separate run also used this solver.

| Environments | Brazen (million steps/s) | MLX (million steps/s) | Pairs won by Brazen |
|---|---:|---:|---:|
| 1,024 | 7.014 | 4.825 | 10/10 |
| 4,096 | 7.156 | 5.932 | 10/10 |
| 16,384 | 6.858 | 5.859 | 10/10 |
| 65,536 | 6.402 | 5.774 | 6/10 |

We checked every environment after each rollout. Maximum absolute `qpos`
errors were 4.77e-7 for Brazen and 1.20e-7 for MLX. The [individual pairs](apple-gpu-20261212-refresh-paired.json)
show the variation, especially at the largest batch. The two runs give
different rankings at 16,384 humanoids. Neither establishes a consistent
lead under other loads.

## Reproduction

Run from the repository root with the [environment active](../../README.md#install).
The setup script installs each comparison engine in a separate Python environment.

```sh
bench/h2h/setup_engines.sh output/h2h/engines
python bench/h2h/run_all.py --venvs output/h2h/engines --engines brazen mmm luc:fused \
  --workloads pendulum cartpole humanoid --sizes 16384 --repeats 7 --cooldown 5 \
  --min-free-pct 35 --out output/h2h/refresh/results.json
python bench/h2h/report.py output/h2h/refresh/results.json
python bench/h2h/paired_humanoid.py --venvs output/h2h/engines --out output/h2h/refresh/paired.json
```
