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

## 12 December 2026 update

The results above describe the November implementation. The
[December comparison](results/apple-gpu-20261212.md) times the following changes.

**Small models.** For contact-free Euler models with one to four hinge or slide
degrees of freedom, the GPU can now keep an environment in a single lane for
up to 255 intermediate steps. The Metal library specializes the existing
kinematics, dynamics and Cholesky code for thread-local memory. The local
scratch layout omits the entire constraint region. Each lane loads its own
state, including controls and applied forces. No work is shared across replicas.

The final step of each batch writes the usual frames, state, warmstart and
scratch views. Environments with joint limits or friction loss use the full
solver throughout the batch. The implementation also excludes implicit
damping, tendons, equalities, mocap and custom kernels from this optimization.
Use `RigidSim.run(n)` or `brazen.mlx.run(..., steps=n)` to batch steps.
`RigidSim.step(n)` still checks for failure after each individual step.

**Contact workloads.** Each GPU lane can accumulate one component of subtree
inertia or force in reverse link order. The velocity recursion still follows
tree depth. Its force calculation now runs across all links together. Primitive
pairs can bypass the work lists when every possible pair fits the capacity.
The contact sorter still orders contacts before row construction.

Cholesky processes four columns at a time for 8–32 degrees of freedom on Metal.
Newton borrows the factor storage when noslip is off. With pyramidal cones the
solver can check the gradient before building another Hessian. Euler skips the
second solve when neither implicit damping nor noslip contributes a correction.
The solver tolerances and iteration limits are unchanged.

**Checks.** In local comparisons against `fa14815`, all state entries matched
after one control interval at 4,096 environments on each of the four recorded
contact workloads. A separate 50-step humanoid run compared state, acceleration
and contact count after every step on the default start plus 64 starts with
randomized velocities and controls. These matched exactly. The test suite also
compares mixed batches and individual steps, including per-environment
constraints and partial SIMD groups.

## Second pass on 12 December 2026

The [solver measurements](results/apple-gpu-20261212-solver.md) compare the
first December 12 build with the next round of kernel changes.

**Matrix solves.** For 8–32 degrees of freedom, each SIMD lane holds a row
of the matrix. After each Cholesky pivot the remaining entries shift by one
register. The compiler sees fixed indices in the inner loop. Forward
substitution consumes each column immediately. Newton keeps the factor in
registers through back substitution. The mass and integration solves pack
the lower triangle by column, except when noslip needs the dense factor.
The solves retain their original reduction and division order.

**Contacts and dynamics.** A parallel prefix sum assigns row offsets to
active contacts in sorted order. Bit masks identify friction and limit
rows on small trees. For pyramidal contacts with a single warmstart choice,
one pass over the Jacobian evaluates both candidate accelerations. Euler
joint actuators can project directly to the driven degrees of freedom.
A zero applied wrench across the whole environment needs no projection.

**Storage.** A second Jacobian and a force snapshot are only needed for
noslip. The pyramidal solver without noslip only needs the space for a
14-float contact record during sorting. The collision work lists are capped
at the number of candidate pairs. This leaves contact and constraint row
capacities unchanged. On humanoid at 16,384 environments these changes save
536 MiB of simulation scratch and 167.25 MiB across the two work buffers.

**Measuring remaining costs.** Run the following in the Brazen environment.

```sh
python bench/roofline.py --out output/hardware.json
python bench/h2h/profile_brazen.py > output/humanoid-profile.json
```

The profile checks that dispatch-by-dispatch replay and batched execution
finish with identical state. It records wall time and GPU time for each
50-step batch. Their difference includes submission, waiting and status
checks. Each isolated dispatch runs in its own command buffer, so those
timings do not add up to the batched rollout time.

The counting build evaluates the first environment from the GPU's input
state and contacts on each step. It estimates the equivalent scalar work,
including operations the GPU can eliminate. It excludes collision, extra
work on idle lanes and the costs of synchronization and addressing.
Dividing by the measured multiply-add rate gives a reference for arithmetic
cost. It cannot establish GPU utilization or actual DRAM traffic.

### Fused Euler contact step, 12 December 2026

[Measurements and reproduction](results/apple-gpu-20261212-fused.md) cover
the shared humanoid. The six-dispatch step now uses three dispatches on
this model. Each environment still advances independently.

1. Kinematics computes local hinge rotations in parallel before walking
   the tree. Rotations, poses, inertias and forces reuse one threadgroup
   allocation. Each pivot lane retains its column of the mass factor from
   the shuffles used to update the matrix. Back substitution reads that
   column in reverse order. Direct joint actuators exchange forces through
   SIMD shuffles when they fit and have no differential force limits.
2. Kinematics caches bounding spheres for the direct collision grid.
   Scenes with only plane, sphere and capsule pairs omit box, cylinder
   and mesh code. Standalone collision keeps its work lists.
3. Before building rows, the solver sorts contacts in the device Jacobian
   if it can hold every contact record. Up to 32 rows, the Jacobian lives
   in threadgroup memory and the sorter has its own buffer. On trees
   without ball joints, parallel prefix sums assign friction and limit
   rows in MuJoCo order, including both sides when margins overlap.
   The solver computes pyramid impedance once per contact and builds
   edge Jacobians directly from the contact frame. Newton reuses the mass
   residual in the line search. Integration runs in the same dispatch.

The fused solver requires 8–32 degrees of freedom, at most 32 links, Euler
without implicit damping, pyramidal friction, zero noslip iterations and no
custom Metal source. The direct collision grid has its own eligibility check.
Public views and limits stay unchanged. Custom kernels retain staged storage.

At 8,192 synchronized Humanoids with capacity for 24 contacts and 64 rows
each, `sim.scratch.nbytes` drops from 238.84 MiB at `b4a341f` to 133.88 MiB.
This excludes state and collision buffers. Per environment, the fused path
omits 3,023 unused floats and reuses space for 336 contact sorting floats.

### Planar dynamics for small contact-free models

When every hinge turns about the same coordinate axis, only one angular
component contributes to joint power. If the slides move within the normal
plane, only two linear components contribute. Brazen projects each spatial
motion and force onto these three components. Its projected spatial inertia
has four entries per link. The inertia around the normal stays constant under
the joint rotations. The parallel-axis term still depends on the link pose.

The serial pass now accumulates subtree inertia and bias force together.
It emits only the lower mass triangle read by Cholesky. It retains 3D
kinematics, the order of the scalar products, the original actuator and
external force calculations, and the final full step for scratch views.

Selection uses model geometry. It requires the small-model conditions above,
one joint per link, identity link rotations at reference, at least one hinge,
coordinate-aligned parallel hinge axes and perpendicular slide axes. The
checks are exact. Gravity compensation, per-environment inertia and payload
models retain the spatial calculation. Tests compare all three coordinate
planes with full 3D stepping, including mixed hinges and slides, off-centre
masses, rotated inertia tensors and external wrenches.

### Tiled collision and contact frames

The [scaling sweep](results/apple-gpu-20261212-scaling.md) covers the planar
changes and the following optimizations for larger batches.

The direct primitive grid visits all candidate pairs for 128 environments
before moving on. Consecutive lanes still read the same geometry pair from
neighboring environments. The shorter interval between uses of a frame or
bounding sphere improves cache locality. The last tile contains only the
remaining environments. Contact sorting keeps the original pair order.

For each active contact, the Jacobian builder selects a projection with
one, three, four or six axes. The compiler can unroll the frame and friction
loops for each dimension in the model. For example, humanoid uses one axis
for self-collision and three for the floor. Separately, models whose link
rotations are all identity at reference can use the parent rotation directly.

A regression test covers all four contact dimensions in the same scene,
including airborne environments and a three-environment tail. It checks
contact and constraint counts and post-step velocity against MuJoCo C.

### Synchronized Humanoid

After [setting up the other engines](h2h/setup_engines.sh), run

```sh
python bench/h2h/synchronized_humanoid.py --venvs output/h2h/engines --out output/sync.json
```

This replays the [MuJoCo Warp workload](https://github.com/google-deepmind/mujoco_warp/blob/1105bb643558dbec069656f9ca4ca68f7831d69c/benchmarks/humanoid/__init__.py)
on Brazen. It uses 8,192 worlds, the squat keyframe and 1,000 individual
steps with changing controls. The pinned Warp fork generates controls on CPU
before timing and needs 688 MB of temporary space. Each step includes Metal
submission and synchronization. The JSON records scratch bytes per environment
and in total, plus seven trials after two warmups. It flags battery power or
load above six. The separate 50-step standing benchmark waits once per rollout.

## Models past 32 degrees of freedom, 23 December 2026

A lane no longer holds a whole matrix row per degree of freedom here, so these models used a dense
Hessian and Cholesky in device memory with about three barriers per column. `rs_wide.metal`
replaces both. Each lane owns two or more rows in its own memory with their nonzero pattern as bits.
Leaves are eliminated first, which adds no fill on a tree. Contacts between branches add theirs.
Pivot rows travel by SIMD shuffles, without barriers. The converged iterate no longer builds a
Hessian. Actuators run across lanes, and without tendons qDeriv is taken as diagonal.

Unitree G1 from MuJoCo Menagerie standing on a plane with perturbed velocities and controls,
4,096 environments, 20 steps per command buffer, median of five, two alternating pairs of runs
(load average 6 to 7 from desktop apps):

| Model | nv | Rows | Before, ms per step | After | Speedup | Newton stage |
|---|---|---|---|---|---|---|
| G1 | 35 | 38 | 14.39 | 7.34 | 1.96x | 10.5 to 2.9 ms |
| G1 with hands | 49 | 67 | 40.6 | 15.3 | 2.65x | 31.6 to 7.5 ms |

MuJoCo C 4.0.1 from the same states with `mujoco.rollout` on 14 threads ran 0.304 and 0.155 M
env-steps/s on the same loaded machine, against 0.56 and 0.27 M here (1.8x and 1.7x).

Error against MuJoCo C did not change: median 3e-6 in qvel after one step on both models. The
bench scenes with up to 32 degrees of freedom end bit-identical at the same speed.

Tried without a gain: the same elimination for the mass matrix (under 2 %), and on pick and place
one combined M^-1 product per repeated noslip block instead of its separate columns (1 % slower).
