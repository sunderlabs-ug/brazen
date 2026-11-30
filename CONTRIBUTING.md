# Contributing

- Every float32 kernel change needs a float64 reference (or an existing one) and a test that
  compares the kernel against it, and the reference against MuJoCo C where one exists.
- Code ported from MuJoCo or MuJoCo Warp keeps its header: the source file and version, the
  copyright line, the Apache-2.0 notice, and what was modified.
- Unsupported model features raise at export; do not approximate them silently.
- Keep modules small (about 300 lines) where practical.
- Run `python -m pytest` before sending a change. Benchmarks belong in `bench/`; report the
  machine, load and MuJoCo version with any number.

By contributing you agree that your contribution is licensed under the Apache License 2.0.
