# Performance notes

Measured 30 November 2026 on one Apple M4 Max (32-core GPU, 36 GB, macOS 27.2.1, AC power),
16,384 environments, MuJoCo 4.0.1 contact semantics. Internal engineering notes: these figures
compare Brazen with itself. The comparison against MuJoCo runs separately
(`bench_vs_mujoco.py`) on a quiet machine.

Tools: `roofline.py` (machine roofs), `profile_stages.py` (GPU time of every dispatch of one
physics step, each in its own command buffer, plus a whole control step in one command buffer).
Raw results: `results/roofline.json`, `results/profile-baseline.json`, `results/profile-round1.json`.

## Roofs (roofline.py)

| Roof | Measured |
|---|---|
| Device memory, streaming copy | 323–328 GB/s |
| FP32 FMA | 11.0–11.1 TFLOP/s |
| One dispatch + buffer barrier (empty, 1 threadgroup) | 0.5 µs |
| One empty dispatch of 16,384 SIMD groups | 18 µs |

A physics step has 11 dispatches, so dispatch overhead is under 0.2 ms of an 8–17 ms step.

## Results by round

ms per physics step (the control step's GPU time / substeps). Load average 3–4 from desktop
apps during all of these runs.

| Round | Change | round_8 | pickplace | go2_stand | go2_trot | Kept |
|---|---|---|---|---|---|---|
| — | baseline (4.0.1 port, `624ddad`) | 9.32 | 18.68 | 13.08 | 21.76 | |
| 1 | work area in device scratch instead of threadgroup memory (`105b6d0`) | 8.95 | 15.81 | 8.87 | 17.02 | yes |
| 2 | Newton: cone weight blocks read where used, not held in registers (`36afbbf`) | 8.82 | 15.59 | 8.61 | 16.53 | yes |
| a | fuse prepare, Newton and finish into one kernel | 9.54 | 19.35 | 10.42 | 18.55 | no |
| b | multi-threadgroup broadphase scan | — | | | | not needed: `rc_scan` is 0.02–0.03 ms |
| c | collision work grid 64 k–1 M threads instead of the fixed 262 k | ±1 % | ±1 % | | | no: idle threads are free |
| — | noslip `inverse_mass` forward pass right-looking (shorter dependency chain) | | 15.93 | 8.65 | | no |
| — | device fences dropped from `SYNC()` | ±0.5 % | | ±0.5 % | ±0.5 % | no: no effect |

Kept changes leave the final state after a control step bit-identical on all four scenes and
deterministic run to run; all 197 tests pass. Net: 1.06× (round_8), 1.20× (pickplace),
1.52× (go2_stand), 1.32× (go2_trot). round_8 is 1.86 M env-steps/s at 80 substeps.

**Round 1 finding.** Padding `rs_prepare_kernel`'s threadgroup memory from 6 KB to 12 KB
doubled its time, and the time of the solver kernels was proportional to their threadgroup
footprint (3.4 KB round_8, 6.1 KB Go2). With one 32-thread SIMD group per env and threadgroup,
that footprint capped how many SIMD groups a GPU core held. In device scratch the work area
costs L1/L2 traffic but no occupancy.

**Fusion is slower** because a fused kernel gets the register allocation of its largest part
(Newton's register-resident Hessian column and Cholesky), which then caps the occupancy of
prepare and finish as well.

## Where a step goes (after round 1, ms)

| Scene (nv, rows, contacts) | kin | collision | prepare | Newton | finish |
|---|---|---|---|---|---|
| nist_round_8 (17, 22, 5.7) | 0.21 | 2.84 | 2.34 | 4.14 (3.94 after round 2) | 0.92 |
| pickplace_panda (21, 34, 5.7) | 0.22 | 1.70 | 3.87 | 4.20 | 6.48 |
| go2_stand (24, 42, 5.0) | 0.17 | 0.61 | 3.31 | 3.20 | 1.45 |
| go2_trot (24, 36, 4.0) | 0.16 | 0.62 | 3.18 | 12.34 | 1.44 |

Profiled from the first physics step after the recorded states, which needs more Newton
iterations than the control-step average (round_8: 2.83 against 1.52; go2_trot 4.08 against 3.78).
Newton's time follows its iterations: capped at 1 iteration it is 1.37 ms on round_8.

pickplace's finish is noslip (3 iterations): the base implicit integration 1.8 ms, island labels
0.2, explicit M⁻¹ 1.2, M⁻¹ J' columns 0.3, Gauss-Seidel sweeps 3.1.

## Achieved against the roofs (nist_round_8, analytic estimates)

Operation counts and bytes are estimated from the code paths per env and step, not read from
hardware counters. Bytes assume every device read misses the caches, so bandwidth figures
are upper bounds.

| Stage | FLOP / env | Bytes / env | ms | % FP32 roof | % DRAM roof (upper bound) |
|---|---|---|---|---|---|
| prepare (CRBA, RNE, Cholesky of M, contact Jacobians) | ~18 k | ~10 KB | 2.34 | ~1 % | ~21 % |
| Newton (2.83 iterations × ~19 k + ~5 k setup) | ~59 k | ~26 KB | 3.94 | ~2 % | ~34 % |
| GJK (575 k pair tests / step, ~1.5 k FLOP each) | ~53 k | — | 0.68 | ~12 % | — |
| narrow phase (75 k EPA + multicontact / step, ~20 k each) | ~90 k | — | 1.15 | ~12 % | — |

## What bounds it now

The solver kernels run at 1–2 % of FP32 throughput and at most about a third of DRAM bandwidth,
so neither hardware roof binds them. They are latency-bound: each env is one SIMD group that
walks serial dependency chains (tree recursions over links, column-by-column Cholesky with
barriers, Newton's line search), with only NV of 32 lanes active in the dof loops (53 % on
round_8, 75 % on Go2), and the GPU holds too few SIMD groups per core to hide those
latencies. In the founder's terms the limit is still in how the code is structured, not
in the hardware. The two rounds above removed the occupancy losses that did not need a
restructure.

## Next steps that would move the limit toward the hardware

1. **Env-per-lane for the small dense algebra.** Batched Cholesky, M⁻¹ and the Newton
   direction with one env per lane and the matrices in a structure-of-arrays layout (entry k of
   every env contiguous) turn the serial chains into 32 independent ones per SIMD group, with
   coalesced loads. It is the largest change and the most likely to approach the roofs.
2. **Split Newton by register need**: the Hessian/Cholesky pass and the line search in separate
   kernels, so the line search runs at higher occupancy (go2_trot: 3.8 iterations per step).
3. **Noslip**: the Gauss-Seidel sweeps (3.1 ms on pickplace) reduce 25 SIMD sums per 5-row block;
   computing a block's matrix once per sweep from cached M⁻¹ J' columns would cut most of them.
4. **Collision**: GJK and EPA run one pair per thread at about 12 % of FP32 with divergent loops;
   sorting work items by pair type before dispatch would reduce divergence.

**Tested 30 November 2026: one GPU thread per env, layout unchanged.** The step kernels compiled
with one lane (the CPU build's code: no shuffles or barriers) and one thread per env, the
per-env state and scratch still contiguous per env. Same results to the last digit; pendulum
(131 k envs) 35.3 against 31.4 M env-steps/s, cartpole 51.3 against 52.2, but humanoid, Go2 and
pickplace about 10× slower (0.10–0.18 against 0.98–1.87 M). So idle lanes and barrier latency
alone did not close the pendulum gap in this experiment. A layout that keeps the same fields
adjacent across environments is a separate hypothesis: with the tested layout neighbouring
threads read addresses a scratch stride apart (3.5 KB pendulum, 93 KB humanoid).
Scaling the step time by the copy roof gives roughly 10 KB per Brazen environment-step and
1 KB for the fastest comparison. This calculation assumes both saturate copy bandwidth and
does not measure actual memory traffic. Shrinking the humanoid's scratch from 93 to 33 KB per env (rows and contacts
sized to the model) left its step time unchanged (9.17 against 9.13 ms at 16 k envs): untouched
scratch costs nothing. Not kept.

None of these change physics semantics; each needs the same bit-identity and test gates as the
rounds above.
