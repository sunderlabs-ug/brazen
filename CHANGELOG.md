# Changelog

## Unreleased

- Fixed: an environment with a NaN or infinite control, applied wrench or velocity could stop
  moving and still report success. It now fails with status 6 and `step()` raises.
- Fixed: `noslip_iterations` had no effect on contacts with pyramidal friction cones. MuJoCo's pass over
  opposing pyramid edges now runs.
- Faster steps for models with more than 32 degrees of freedom: 1.96x on a Unitree G1 and 2.65x on
  the G1 with hands (4,096 environments, M4 Max). See `bench/PERFORMANCE.md`.

## 0.1.0 (December 2026)

First public release.

- Batched float32 rigid-body and contact dynamics on Apple Metal, one MuJoCo model, thousands
  of environments per batch: kinematics, broadphase, ported MuJoCo 4.0.1 narrowphase (closed
  form, native CCD with multi-contact), constraint assembly, Newton solver with line search,
  noslip, implicitfast and Euler integration.
- CPU references and test cases checked against MuJoCo 4.0.1 C.
- Close mean contact and constraint row counts against MuJoCo 4.0.1 on four release workloads.
- Ball joints, several joints per body, fixed tendon limits, and up to 64 degrees of freedom.
- Benchmark harness against `mujoco.rollout` and `mujoco.batch`, roofline microbenchmarks and
  a per-dispatch stage profiler (`bench/`).
- Scenes: NIST assembly board round-peg insertion and pick and place on a Franka Panda, Unitree
  Go2 standing and trotting, with recorded MuJoCo states.
