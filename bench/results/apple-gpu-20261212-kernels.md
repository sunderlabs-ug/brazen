# Humanoid kernel results, 12 December 2026

Brazen `99a98dd` beat `b4a341f` in all seven synchronized pairs and all ten
standing blocks in the repeat on an M4 Max. Final simulation states matched
exactly. These runs compare two Brazen revisions. The [Apple GPU sweep](apple-gpu-20261212-scaling.md)
compares Brazen with other engines in a separate session.

## Paired results

Rates are millions of environment physics steps per second. We measured the
gain within each pair or block to account for changes in system activity.

| Workload | Environments | Baseline | Updated | Median gain | Faster pairs or blocks |
|---|---:|---:|---:|---:|---:|
| Synchronized squat | 8,192 | 4.019 | 4.276 | 6.7% | 7/7 |
| Batched standing | 16,384 | 5.390 | 5.538 | 2.9% | 10/10 |

The one-minute load ranged from 4.32 to 5.44 across the repeat, below the
cutoff of six. Median paired GPU time fell 6.9% for squat and 2.8% for standing.
The first AC session exceeded the cutoff, with load from 26.75 to 50.53.
Its provisional gains were 6.2% and 3.0%. The raw data include both sessions.
Absolute rates varied between sessions even with the same machine and inputs.

## What changed

Brazen now computes hinge rotations in parallel and keeps the Cholesky
factor in registers during the fused mass solve. Parallel prefix sums put
friction and joint limit rows in MuJoCo order. The contact sorter borrows
the Jacobian buffer when it can hold all contact records.

At 8,192 environments with space for 24 contacts and 64 constraint rows
per environment, simulation scratch fell from 30,572 to 17,136 bytes per
environment. The batch saves 104.97 MiB. This count excludes state and
collision buffers. See the [fused Euler implementation](../PERFORMANCE.md#fused-euler-contact-step-12-december-2026).

## How we measured

Both versions ran in one process on the same M4 Max with 32 GPU cores,
36 GB of memory and AC power. Each used the same host wrapper, controls
and model settings with MuJoCo 4.0.1. The baseline used the shaders and
generated layout from `b4a341f`. The updated kernels came from `99a98dd`.

- **Squat.** We replayed the [synchronized Humanoid workload](../PERFORMANCE.md#synchronized-humanoid)
  for 1,000 steps across 8,192 environments. Each step used changing controls
  and waited for the GPU. We alternated versions every 25 steps and reversed
  the starting version in each pair. Two warmup pairs preceded seven timed
  pairs. All states matched every 25 steps, and every solve converged.
- **Standing.** We used the [shared Humanoid model](../h2h/models/humanoid.xml)
  at its default pose across 16,384 environments. Each rollout ran 50 steps
  with fixed controls and one wait. We timed ten blocks after one warmup
  block. Each block contained eight rollouts per version. We swapped
  versions in each slot in the second half and alternated the starting
  version across blocks. Final states matched across versions, with maximum
  absolute position error of 4.77e−7 against MuJoCo C.

We measured wall time including submission and synchronization. Compilation,
reset and control preparation took place outside the timer. The standing
timer included the status check. The squat timer excluded it.

The [raw timings](apple-gpu-20261212-kernels.json) list the baseline first.
For standing, entries in `order` identify each timed rollout by version
(0 for baseline, 1 for updated). Sum wall times by version within a block.
For each block or pair, divide baseline time by updated time. Report the
median ratio minus one as the throughput gain. The two rate columns show
independent medians, so their ratio can differ from the paired gain.
