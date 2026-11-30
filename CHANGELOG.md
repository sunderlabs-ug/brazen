# Changelog

## 0.1.0 (December 2026)

First public release.

- Batched float32 rigid-body and contact dynamics on Apple Metal, one MuJoCo model, thousands
  of environments per batch: kinematics, broadphase, ported MuJoCo 4.0.1 narrowphase (closed
  form, native CCD with multi-contact), constraint assembly, Newton solver with line search,
  noslip, implicitfast and Euler integration.
- Float64 Python references for every kernel, tested against MuJoCo 4.0.1 C.
- Contact and constraint-row parity with MuJoCo 4.0.1 on the shipped scenes.
- Benchmark harness against `mujoco.rollout` and `mujoco.batch`, roofline microbenchmarks and
  a per-dispatch stage profiler (`bench/`).
- Scenes: NIST assembly board round-peg insertion and pick and place on a Franka Panda, Unitree
  Go2 standing and trotting, with recorded MuJoCo states.
